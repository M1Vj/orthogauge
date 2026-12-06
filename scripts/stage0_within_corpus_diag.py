"""Stage-0 Within-Corpus & Mean-Cone Anisotropy Diagnostic (Qwen2.5-3B <-> SmolLM2-1.7B).

Disentangles two confounders discovered in the 600-doc `q3b_smol` Kill-Gate run:
  1. Cross-corpus genre shift (ESL essay corpora vs DetectRL-X/RAID AI corpora) ->
     evaluates on a strictly `group_id`-disjoint 400-doc within-corpus matched set
     (200 DetectRL-X news pairs + 200 MAGE exact 1-to-1 domain-matched docs).
  2. Mean-cone anisotropy of span pullbacks (causing `s_c1_rshuf` AUROC ~0.73) ->
     computes both document-centered (`g_perp - g_perp.mean(dim=0, keepdim=True)`)
     and dev-corpus-centered (orthogonal projection removing global unit direction
     `mu_A`, `mu_B` estimated strictly on `dev` pooled human+AI spans) ablations,
     plus scalar cone-alignment magnitudes `cone_align_a`, `cone_align_b`.

Disk-chunked (`chunk_size=100`, peak CPU RAM < 1.8 GB), `HF_HUB_DISABLE_XET=1`,
native fp16 (T4) / bf16 (CC >= 8). Runtime: ~8-14 min on T4 / ~2-4 min on L4/A100.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

REMOTE_ROOT = Path(os.environ.get("ORTHOGAUGE_ROOT", "/content/orthogauge"))
for _cand_src in (REMOTE_ROOT / "src", Path(__file__).resolve().parent.parent / "src"):
    if _cand_src.is_dir() and str(_cand_src) not in sys.path:
        sys.path.insert(0, str(_cand_src))

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from orthogauge.attention_hook import ORTHOGAUGE_ATTN_NAME, register_orthogauge_attention
from orthogauge.baselines import (
    estimate_phd_intrinsic_dim,
    extract_token_stats_from_logits,
    score_dual_base_instruct_baselines,
    score_single_model_baselines,
)
from orthogauge.data import assert_group_disjoint_splits, write_sha256_manifest
from orthogauge.jacobian import compute_span_pullbacks_single_pass, strip_static_span_subspace_batch
from orthogauge.kernels import debiased_cka, score_doc_ks_suite
from orthogauge.models import (
    MODEL_REGISTRY,
    compute_effective_readout_vectors,
    get_decoder_layers,
    get_final_norm,
    get_lm_head_weight,
    load_observer_model,
)
from orthogauge.procrustes import (
    ProcrustesMap,
    evaluate_procrustes_transfer_cosine,
    fit_procrustes_map,
    score_local_gram_cka,
    score_procrustes_delta_j,
)
from orthogauge.spans import build_synchronized_spans, tokenize_with_offsets
from orthogauge.stats import (
    compute_auroc,
    compute_tpr_at_fpr,
    cubic_spline_residualize,
    evaluate_stage0_kill_gate,
    nested_logistic_lrt,
)

T0 = time.monotonic()
DIR_A = REMOTE_ROOT / "stage0_a"
DIR_J = REMOTE_ROOT / "atomic_j"
OUT_DIR = REMOTE_ROOT / "outputs" / "within_corpus_diag"
CACHE_DIR = Path(os.environ.get("HF_CACHE_DIR", "/content/hf_cache"))
MAX_LEN = 512
SEED = 20261204
CHUNK_SIZE = 100

TARGET_FAMILIES = (
    ("qwen25_3b", "qwen25_3b_inst", "q3b", "j_qwen25_3b_l87"),
    ("smollm2_1p7b", "smollm2_1p7b_inst", "smol", "j_smollm2_1p7b_l87"),
)


def log(msg: str) -> None:
    print(f"[og_within_diag +{time.monotonic() - T0:6.1f}s] {msg}", flush=True)


def _cosine_kernel_rows(mat: torch.Tensor) -> np.ndarray:
    m = mat.to(torch.float64)
    m = m - m.mean(dim=0, keepdim=True)
    m = m / torch.clamp(m.norm(dim=-1, keepdim=True), min=1e-12)
    return (m @ m.T).cpu().numpy()


# ---------------------------------------------------------------------------
# Mean-Cone Anisotropy Ablation Primitives (unit-tested on synthetic CPU data)
# ---------------------------------------------------------------------------


def doc_center_spans(g: torch.Tensor, *, unit_norm_first: bool = True, eps: float = 1e-12) -> torch.Tensor:
    """Center per-document span directions: `u_doc_c = u - u.mean(dim=0, keepdim=True)`.

    By default (`unit_norm_first=True`), each valid span is L2-normalized onto the unit sphere
    before subtracting the document mean. This prevents correlated span-norm fluctuations across
    models A and B (e.g., high-surprisal tokens having larger Jacobian norms in both models)
    from leaking `(s_m - s_bar) * mu` back into the centered cosine under shuffled maps.
    Requires >= 2 valid spans; returns empty tensor otherwise.
    """
    if g.ndim != 2:
        raise ValueError(f"Expected 2D tensor [M, d], got shape {tuple(g.shape)}")
    if g.shape[0] < 2:
        return torch.empty((0, g.shape[1]), dtype=torch.float32, device=g.device)
    gf = g.to(torch.float32)
    if unit_norm_first:
        norms = gf.norm(dim=-1)
        valid = norms > eps
        if int(valid.sum().item()) < 2:
            return torch.empty((0, g.shape[1]), dtype=torch.float32, device=g.device)
        gf = gf / torch.clamp(norms.unsqueeze(-1), min=eps)
        mean_v = gf[valid].mean(dim=0, keepdim=True)
        out = gf - mean_v
        out[~valid] = 0.0
        return out
    return gf - gf.mean(dim=0, keepdim=True)


def accumulate_unit_span_sum(
    tensors: Sequence[torch.Tensor],
    *,
    acc: Optional[torch.Tensor] = None,
    count: int = 0,
    eps: float = 1e-12,
) -> Tuple[Optional[torch.Tensor], int]:
    """Stream-accumulate float64 sum of unit-normalized valid spans (for disk-chunked estimation)."""
    for t in tensors:
        if t.ndim != 2 or t.shape[0] == 0:
            continue
        tf = t.to(dtype=torch.float64, device="cpu")
        norms = tf.norm(dim=-1)
        valid = norms > eps
        if not bool(valid.any().item()):
            continue
        unit = tf[valid] / norms[valid].unsqueeze(-1)
        s = unit.sum(dim=0)
        acc = s if acc is None else (acc + s)
        count += int(valid.sum().item())
    return acc, count


def finalize_unit_cone_direction(
    acc: Optional[torch.Tensor],
    count: int,
    *,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, float]:
    """Finalize unit mean cone axis `mu` and mean resultant length R = ||mean(u)|| in [0, 1]."""
    if acc is None or count <= 0:
        raise RuntimeError("No valid dev spans found to estimate global cone direction mu.")
    mean_vec = acc / float(count)
    resultant_len = float(mean_vec.norm().item())
    if resultant_len <= eps:
        raise RuntimeError("Degenerate zero mean direction on dev spans.")
    mu = (mean_vec / resultant_len).to(torch.float32)
    return mu, resultant_len


def estimate_dev_cone_direction(
    tensors: Sequence[torch.Tensor],
    *,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, float, int]:
    """Estimate global mean unit direction `mu` strictly from pooled dev human+AI spans."""
    acc, count = accumulate_unit_span_sum(tensors, eps=eps)
    mu, resultant_len = finalize_unit_cone_direction(acc, count, eps=eps)
    return mu, resultant_len, count


def dev_center_spans(g: torch.Tensor, mu: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """Remove global mean-cone component by orthogonal projection onto `mu^perp`.

    `g_dev_c = g - (g . mu) * mu` where `mu` is a unit vector estimated strictly on `dev`.
    Scale-invariant for cosine similarity: kills `alpha_m * mu` even when span norms vary.
    """
    if g.ndim != 2:
        raise ValueError(f"Expected 2D tensor [M, d], got shape {tuple(g.shape)}")
    if g.shape[0] == 0:
        return torch.empty((0, g.shape[1]), dtype=torch.float32, device=g.device)
    gf = g.to(torch.float32)
    mu_d = mu.to(device=gf.device, dtype=torch.float32).reshape(-1)
    mu_d = mu_d / torch.clamp(mu_d.norm(), min=eps)
    proj = (gf @ mu_d).unsqueeze(-1) * mu_d.unsqueeze(0)
    return gf - proj


def compute_cone_alignment(g: torch.Tensor, mu: torch.Tensor, *, eps: float = 1e-12) -> float:
    """Scalar cone-alignment magnitude `mean_m cos(g_m, mu)` over valid non-zero spans."""
    if g.ndim != 2 or g.shape[0] == 0:
        return float("nan")
    gf = g.to(torch.float32)
    norms = gf.norm(dim=-1)
    valid = norms > eps
    if not bool(valid.any().item()):
        return float("nan")
    gv = gf[valid]
    mu_d = mu.to(device=gv.device, dtype=torch.float32).reshape(1, -1)
    cos = torch.nn.functional.cosine_similarity(gv, mu_d.expand_as(gv), dim=-1, eps=eps)
    return float(cos.mean().item())


def score_centered_ablations(
    *,
    gpa: torch.Tensor,
    gpb: torch.Tensor,
    hba: torch.Tensor,
    hbb: torch.Tensor,
    pm_orth: ProcrustesMap,
    pm_w: ProcrustesMap,
    pm_shuf: ProcrustesMap,
    pm_h: ProcrustesMap,
    mu_a: torch.Tensor,
    mu_b: torch.Tensor,
    mu_ha: torch.Tensor,
    mu_hb: torch.Tensor,
) -> Dict[str, float]:
    """Compute raw, document-centered, and dev-centered Procrustes cosines + cone alignments."""
    c1 = score_procrustes_delta_j(gpa, gpb, pm_orth)
    c1_w = score_procrustes_delta_j(gpa, gpb, pm_w)
    c1_s = score_procrustes_delta_j(gpa, gpb, pm_shuf)
    hs = score_procrustes_delta_j(hba, hbb, pm_h)

    gpa_dc, gpb_dc = doc_center_spans(gpa, unit_norm_first=True), doc_center_spans(gpb, unit_norm_first=True)
    hba_dc, hbb_dc = doc_center_spans(hba, unit_norm_first=True), doc_center_spans(hbb, unit_norm_first=True)
    c1_dc = score_procrustes_delta_j(gpa_dc, gpb_dc, pm_orth)
    c1_w_dc = score_procrustes_delta_j(gpa_dc, gpb_dc, pm_w)
    c1_s_dc = score_procrustes_delta_j(gpa_dc, gpb_dc, pm_shuf)
    hs_dc = score_procrustes_delta_j(hba_dc, hbb_dc, pm_h)

    gpa_dcu, gpb_dcu = doc_center_spans(gpa, unit_norm_first=False), doc_center_spans(gpb, unit_norm_first=False)
    c1_dcu = score_procrustes_delta_j(gpa_dcu, gpb_dcu, pm_orth)
    c1_s_dcu = score_procrustes_delta_j(gpa_dcu, gpb_dcu, pm_shuf)

    gpa_vc, gpb_vc = dev_center_spans(gpa, mu_a), dev_center_spans(gpb, mu_b)
    hba_vc, hbb_vc = dev_center_spans(hba, mu_ha), dev_center_spans(hbb, mu_hb)
    c1_vc = score_procrustes_delta_j(gpa_vc, gpb_vc, pm_orth)
    c1_w_vc = score_procrustes_delta_j(gpa_vc, gpb_vc, pm_w)
    c1_s_vc = score_procrustes_delta_j(gpa_vc, gpb_vc, pm_shuf)
    hs_vc = score_procrustes_delta_j(hba_vc, hbb_vc, pm_h)

    return {
        "s_c1": c1["s_c1"],
        "s_c1_whitened": c1_w["s_c1"],
        "s_c1_rshuf": c1_s["s_c1"],
        "h_space_cos": hs["s_c1"],
        "n_valid_spans": c1["n_valid_spans"],
        "s_c1_doc_centered": c1_dc["s_c1"],
        "s_c1_whitened_doc_centered": c1_w_dc["s_c1"],
        "s_c1_rshuf_doc_centered": c1_s_dc["s_c1"],
        "h_space_doc_centered": hs_dc["s_c1"],
        "s_c1_doc_centered_unnorm": c1_dcu["s_c1"],
        "s_c1_rshuf_doc_centered_unnorm": c1_s_dcu["s_c1"],
        "s_c1_dev_centered": c1_vc["s_c1"],
        "s_c1_whitened_dev_centered": c1_w_vc["s_c1"],
        "s_c1_rshuf_dev_centered": c1_s_vc["s_c1"],
        "h_space_dev_centered": hs_vc["s_c1"],
        "cone_align_a": compute_cone_alignment(gpa, mu_a),
        "cone_align_b": compute_cone_alignment(gpb, mu_b),
        "h_cone_align_a": compute_cone_alignment(hba, mu_ha),
        "h_cone_align_b": compute_cone_alignment(hbb, mu_hb),
    }


# ---------------------------------------------------------------------------
# Within-Corpus Iso-PPL Matching & Statistical Evaluation
# ---------------------------------------------------------------------------


def build_within_corpus_iso_ppl_mask(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    *,
    split: str = "test",
    corpus: Optional[str] = None,
    max_pairs: int = 40,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Greedy 1-to-1 within-corpus Iso-PPL matching between human (0) and AI (1) on `split`."""
    mask_base = df["split"] == split
    if corpus is not None:
        mask_base = mask_base & (df["corpus"] == corpus)

    hum_idx = df.index[mask_base & (df["label"] == 0)].tolist()
    ai_idx = df.index[mask_base & (df["label"] == 1)].tolist()

    a_h = np.log(np.clip(df.loc[hum_idx, col_a].to_numpy(dtype=np.float64), 1e-3, 1e6))
    b_h = np.log(np.clip(df.loc[hum_idx, col_b].to_numpy(dtype=np.float64), 1e-3, 1e6))
    a_m = np.log(np.clip(df.loc[ai_idx, col_a].to_numpy(dtype=np.float64), 1e-3, 1e6))
    b_m = np.log(np.clip(df.loc[ai_idx, col_b].to_numpy(dtype=np.float64), 1e-3, 1e6))

    cands: List[Tuple[float, float, float, int, int]] = []
    for i, hi in enumerate(hum_idx):
        if not (np.isfinite(a_h[i]) and np.isfinite(b_h[i])):
            continue
        for j, mi in enumerate(ai_idx):
            if not (np.isfinite(a_m[j]) and np.isfinite(b_m[j])):
                continue
            dist = float(abs(a_h[i] - a_m[j]) + abs(b_h[i] - b_m[j]))
            d_a = abs(float(df.loc[hi, col_a] - df.loc[mi, col_a]))
            d_b = abs(float(df.loc[hi, col_b] - df.loc[mi, col_b]))
            cands.append((dist, d_a, d_b, int(hi), int(mi)))
    cands.sort(key=lambda x: x[0])

    used_h, used_m = set(), set()
    pairs: List[Tuple[int, int]] = []
    dists, da_l, db_l = [], [], []
    cap = min(int(max_pairs), len(hum_idx), len(ai_idx))
    for dist, d_a, d_b, hi, mi in cands:
        if hi in used_h or mi in used_m:
            continue
        used_h.add(hi)
        used_m.add(mi)
        pairs.append((hi, mi))
        dists.append(dist)
        da_l.append(d_a)
        db_l.append(d_b)
        if len(pairs) >= cap:
            break

    iso = np.zeros(len(df), dtype=bool)
    for hi, mi in pairs:
        iso[hi] = True
        iso[mi] = True
    return iso, {
        "corpus": corpus or "all",
        "split": split,
        "n_pairs": len(pairs),
        "n_docs": int(iso.sum()),
        "median_abs_dppl_a": float(np.median(da_l)) if da_l else float("nan"),
        "median_abs_dppl_b": float(np.median(db_l)) if db_l else float("nan"),
        "median_abs_dlogppl_sum": float(np.median(dists)) if dists else float("nan"),
        "max_abs_dlogppl_sum": float(np.max(dists)) if dists else float("nan"),
    }


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x64) & np.isfinite(y64)
    if int(m.sum()) < 3:
        return float("nan")
    xv, yv = x64[m], y64[m]
    if np.std(xv) <= 1e-12 or np.std(yv) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(xv, yv)[0, 1])


def evaluate_metric_on_slice(
    df: pd.DataFrame,
    metric_col: str,
    *,
    dev_mask: np.ndarray,
    eval_mask: np.ndarray,
    scalar_cols: Sequence[str],
    ref_s_c1_col: Optional[str] = None,
    cone_prod: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluate a metric on `eval_mask` with sign & spline residualizer frozen strictly on `dev_mask`."""
    y_all = df["label"].to_numpy(dtype=np.int64)
    s_all = df[metric_col].to_numpy(dtype=np.float64)
    z_all = df[list(scalar_cols)].to_numpy(dtype=np.float64)

    y_dev, s_dev = y_all[dev_mask], s_all[dev_mask]
    dev_raw_auc = compute_auroc(y_dev, s_dev)
    sign = 1 if (not np.isfinite(dev_raw_auc) or dev_raw_auc >= 0.5) else -1

    oriented_all = sign * s_all
    y_ev = y_all[eval_mask]
    s_ev_raw = s_all[eval_mask]
    s_ev_ori = oriented_all[eval_mask]
    z_ev = z_all[eval_mask]

    raw_auc = compute_auroc(y_ev, s_ev_raw)
    ori_auc = compute_auroc(y_ev, s_ev_ori)
    tpr_1pct, _ = compute_tpr_at_fpr(y_ev, s_ev_ori, 0.01)

    hum_vals = s_ev_raw[(y_ev == 0) & np.isfinite(s_ev_raw)]
    ai_vals = s_ev_raw[(y_ev == 1) & np.isfinite(s_ev_raw)]

    r_all = cubic_spline_residualize(oriented_all, z_all, fit_mask=dev_mask)
    resid_auc = compute_auroc(y_ev, r_all[eval_mask])
    lrt = nested_logistic_lrt(y_ev, z_ev, s_ev_ori)

    out: Dict[str, Any] = {
        "n_eval": int(eval_mask.sum()),
        "n_human": int(len(hum_vals)),
        "n_ai": int(len(ai_vals)),
        "dev_raw_auroc": float(dev_raw_auc),
        "dev_frozen_sign": int(sign),
        "direction": "H1 (AI > Human)" if sign > 0 else "H3 (Human > AI)",
        "raw_auroc": float(raw_auc),
        "oriented_auroc": float(ori_auc),
        "tpr_1pct": float(tpr_1pct),
        "mean_human": float(np.mean(hum_vals)) if len(hum_vals) else float("nan"),
        "mean_ai": float(np.mean(ai_vals)) if len(ai_vals) else float("nan"),
        "std_human": float(np.std(hum_vals)) if len(hum_vals) else float("nan"),
        "std_ai": float(np.std(ai_vals)) if len(ai_vals) else float("nan"),
        "resid_auroc": float(resid_auc),
        "lrt_stat": float(lrt["lrt_stat"]),
        "lrt_p": float(lrt["p_value"]),
        "lrt_n": int(lrt["n"]),
    }
    if ref_s_c1_col is not None and ref_s_c1_col in df.columns:
        out["corr_with_s_c1"] = _safe_pearson(s_ev_raw, df[ref_s_c1_col].to_numpy(dtype=np.float64)[eval_mask])
    if cone_prod is not None:
        out["corr_with_cone_prod"] = _safe_pearson(s_ev_raw, cone_prod[eval_mask])
    return out


# ---------------------------------------------------------------------------
# Main Colab GPU Execution Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    register_orthogauge_attention()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    model_dtype = torch.bfloat16 if (torch.cuda.is_available() and cc_major >= 8) else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    log(f"GPU={gpu_name} (cc={cc_major}) | dtype={model_dtype}")

    data_path = DIR_A / "within_corpus_400.parquet"
    if not data_path.is_file():
        raise FileNotFoundError(f"Missing dataset {data_path}")
    df = pd.read_parquet(data_path).reset_index(drop=True)
    assert_group_disjoint_splits(df, split_col="split", group_col="group_id")
    texts = df["text"].tolist()
    dev_mask = (df["split"] == "dev").to_numpy()
    test_mask = (df["split"] == "test").to_numpy()
    log(f"Loaded {len(df)} docs (dev={int(dev_mask.sum())}, test={int(test_mask.sum())}), corpora={df['corpus'].value_counts().to_dict()}")

    # Load Qwen2.5-3B and SmolLM2-1.7B atomic J_ell checkpoints
    j_ckpts: Dict[str, Any] = {}
    j_meta: Dict[str, Any] = {}
    for bk, _ik, _sh, tag in TARGET_FAMILIES:
        p = DIR_J / f"{tag}.pt"
        mp = DIR_J / f"{tag}_metrics.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing atomic J_ell checkpoint: {p}")
        j_ckpts[bk] = torch.load(p, map_location="cpu", weights_only=False)
        j_meta[bk] = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
    log(f"Loaded atomic J_ell checkpoints: {[f[0] for f in TARGET_FAMILIES]}")

    fa, _, sa, _ = TARGET_FAMILIES[0]
    fb, _, sb, _ = TARGET_FAMILIES[1]
    ptag = f"{sa}_{sb}"

    # Pre-tokenize & build exact synchronized character spans
    toks = {
        bk: AutoTokenizer.from_pretrained(
            MODEL_REGISTRY[bk].repo_id,
            revision=MODEL_REGISTRY[bk].revision,
            use_fast=True,
            cache_dir=str(CACHE_DIR),
        )
        for bk, _, _, _ in TARGET_FAMILIES
    }
    ids_by_fam: Dict[str, List[List[int]]] = {bk: [] for bk, _, _, _ in TARGET_FAMILIES}
    offs_by_fam: Dict[str, List[List[Tuple[int, int]]]] = {bk: [] for bk, _, _, _ in TARGET_FAMILIES}
    for txt in texts:
        for bk, _, _, _ in TARGET_FAMILIES:
            ids, offs = tokenize_with_offsets(toks[bk], txt, max_length=MAX_LEN)
            ids_by_fam[bk].append(ids)
            offs_by_fam[bk].append(offs)

    sa_l, sb_l, st_l = [], [], []
    for i in range(len(texts)):
        sp = build_synchronized_spans(offs_by_fam[fa][i], offs_by_fam[fb][i])
        sa_l.append([s.tokens_a for s in sp])
        sb_l.append([s.tokens_b for s in sp])
        st_l.append([s.k_a == 1 and s.k_b == 1 for s in sp])
    pair_spans_for_fam = {fa: sa_l, fb: sb_l}

    # Disk-chunked extraction (chunk=100 -> peak CPU RAM < 1.8 GB on 12.7 GB T4)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    colocate_inst = vram_gb >= 22.0
    chunk_root = Path("/content/tmp_og_within_chunks")
    if chunk_root.exists():
        shutil.rmtree(chunk_root)
    chunk_root.mkdir(parents=True, exist_ok=True)
    n_chunks = (len(texts) + CHUNK_SIZE - 1) // CHUNK_SIZE

    fam_out: Dict[str, Dict[str, List[Dict[str, float]]]] = {}
    for bk, ik, _sh, _tag in TARGET_FAMILIES:
        spec = MODEL_REGISTRY[bk]
        layer_idx = int(j_ckpts[bk]["layer_idx"])
        j_ell_dev = j_ckpts[bk]["J_ell"].to(device=device, dtype=torch.float32)

        log(f"=== Scoring {len(texts)} docs for {bk} + {ik} (layer {layer_idx}/{spec.num_layers}, {model_dtype}, colocate={colocate_inst}, chunk={CHUNK_SIZE}) ===")
        model, _, _ = load_observer_model(
            bk, device=device, attn_implementation=ORTHOGAUGE_ATTN_NAME, cache_dir=str(CACHE_DIR), dtype_override=model_dtype
        )
        inst_model = None
        if colocate_inst:
            inst_model, _, _ = load_observer_model(
                ik, device=device, attn_implementation="sdpa", cache_dir=str(CACHE_DIR), dtype_override=model_dtype
            )
        w_u = get_lm_head_weight(model).detach()
        norm_w = get_final_norm(model).weight.detach()
        u_fn = lambda tids: compute_effective_readout_vectors(w_u, norm_w, norm_type=spec.norm_type, token_ids=tids)

        single_m: List[Dict[str, float]] = []
        dual_m: List[Dict[str, float]] = []
        t_f = time.monotonic()

        for c_idx in range(n_chunks):
            i_start = c_idx * CHUNK_SIZE
            i_end = min(len(texts), i_start + CHUNK_SIZE)
            he_c, hL_c, gp_c, gu_c, hb_c = [], [], [], [], []
            log(f"  {bk}: docs {i_start}..{i_end - 1}/{len(texts)} (+{time.monotonic() - t_f:.1f}s)")

            for i in range(i_start, i_end):
                inp = torch.tensor(ids_by_fam[bk][i], dtype=torch.long, device=device).unsqueeze(0)
                doc_sp = pair_spans_for_fam[bk][i]
                h_ell_doc, h_L_doc = None, None
                j_norm_val = float("nan")

                if len(doc_sp) >= 2:
                    g_span, h_ell_doc, h_L_doc = compute_span_pullbacks_single_pass(
                        model, inp, doc_sp, u_fn, layer_idx, return_hidden_states=True
                    )
                    g_perp = strip_static_span_subspace_batch(g_span, inp[0], doc_sp, u_fn, j_ell_dev)
                    b_pos = torch.tensor([sp[0] - 1 for sp in doc_sp], dtype=torch.long, device=device)
                    h_bnd = h_ell_doc[b_pos]
                    j_norm_val = float(g_perp.float().norm(dim=-1).mean().item())
                    gp_c.append(g_perp.to(torch.float16).cpu())
                    gu_c.append(g_span.to(torch.float16).cpu())
                    hb_c.append(h_bnd.to(torch.float16).cpu())
                else:
                    gp_c.append(torch.empty((0, spec.d_model), dtype=torch.float16))
                    gu_c.append(torch.empty((0, spec.d_model), dtype=torch.float16))
                    hb_c.append(torch.empty((0, spec.d_model), dtype=torch.float16))

                if h_ell_doc is None or h_L_doc is None:
                    cap_e, cap_L = [], []
                    h1 = get_decoder_layers(model)[layer_idx].register_forward_hook(
                        lambda _m, _i, o: cap_e.append(o[0] if isinstance(o, tuple) else o)
                    )
                    h2 = get_final_norm(model).register_forward_pre_hook(lambda _m, x: cap_L.append(x[0]))
                    try:
                        with torch.inference_mode():
                            _ = model(input_ids=inp, use_cache=False)
                        h_ell_doc, h_L_doc = cap_e[0][0], cap_L[0][0]
                    finally:
                        h1.remove()
                        h2.remove()

                he_c.append(h_ell_doc.to(torch.float16).cpu())
                hL_c.append(h_L_doc.to(torch.float16).cpu())
                with torch.inference_mode():
                    logits_b = model.lm_head(get_final_norm(model)(h_L_doc.unsqueeze(0)))
                    sm = score_single_model_baselines(extract_token_stats_from_logits(logits_b, inp))
                    sm["phd"] = estimate_phd_intrinsic_dim(h_ell_doc.float())
                    sm["j_norm_perp"] = j_norm_val
                    sm["n_tokens"] = float(len(ids_by_fam[bk][i]))
                    single_m.append(sm)
                    if colocate_inst and inst_model is not None:
                        logits_i = inst_model(input_ids=inp, use_cache=False).logits
                        dual_m.append(score_dual_base_instruct_baselines(logits_b, logits_i, inp))

            torch.save({"he": he_c, "hL": hL_c, "gp": gp_c, "gu": gu_c, "hb": hb_c}, chunk_root / f"{bk}_c{c_idx}.pt")
            del he_c, hL_c, gp_c, gu_c, hb_c
            gc.collect()

        final_norm_cpu = get_final_norm(model).to("cpu") if not colocate_inst else None
        lm_head_cpu = model.lm_head.to("cpu") if not colocate_inst else None
        del model, w_u, norm_w, j_ell_dev
        if inst_model is not None:
            del inst_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if not colocate_inst:
            log(f"  {bk}: loading {ik} sequentially for exact Binoculars/LAPD/IRM...")
            inst_model, _, _ = load_observer_model(
                ik, device=device, attn_implementation="sdpa", cache_dir=str(CACHE_DIR), dtype_override=model_dtype
            )
            final_norm_dev = final_norm_cpu.to(device=device, dtype=model_dtype)
            lm_head_dev = lm_head_cpu.to(device=device, dtype=model_dtype)
            for c_idx in range(n_chunks):
                i_start = c_idx * CHUNK_SIZE
                hL_c = torch.load(chunk_root / f"{bk}_c{c_idx}.pt", map_location="cpu", weights_only=False)["hL"]
                for off, hL_cpu in enumerate(hL_c):
                    i = i_start + off
                    inp = torch.tensor(ids_by_fam[bk][i], dtype=torch.long, device=device).unsqueeze(0)
                    hL_i = hL_cpu.to(device=device, dtype=model_dtype).unsqueeze(0)
                    with torch.inference_mode():
                        logits_b = lm_head_dev(final_norm_dev(hL_i))
                        logits_i = inst_model(input_ids=inp, use_cache=False).logits
                        dual_m.append(score_dual_base_instruct_baselines(logits_b, logits_i, inp))
                del hL_c
                gc.collect()
            del inst_model, final_norm_dev, lm_head_dev, final_norm_cpu, lm_head_cpu
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        log(f"  {bk}: finished {len(texts)} docs in {time.monotonic() - t_f:.1f}s")
        fam_out[bk] = {"single": single_m, "dual": dual_m}

    # Assemble scalar baselines
    base_df = df.copy()
    for bk, _, sh, _ in TARGET_FAMILIES:
        base_df = pd.concat(
            [
                base_df,
                pd.DataFrame([{f"{sh}_{k}": v for k, v in r.items()} for r in fam_out[bk]["single"]]),
                pd.DataFrame([{f"{sh}_{k}": v for k, v in r.items()} for r in fam_out[bk]["dual"]]),
            ],
            axis=1,
        )

    # Load precomputed Procrustes maps (or fit fallback)
    ca, cb = j_ckpts[fa], j_ckpts[fb]
    pre_p = DIR_J / f"precomputed_{ptag}.pt"
    if pre_p.is_file():
        pre = torch.load(pre_p, map_location="cpu", weights_only=False)
        al = pre["alignment"]
        cka_j = float(al["cka_j"])
        best_eta = float(al["whitened_best_eta"])
        ow = pre["orth_w"].to(torch.float32)
        sw = pre["shuf_w"].to(torch.float32)
        hw = pre["h_w"].to(torch.float32)
        pm_orth = ProcrustesMap(ow, ow.T, 1.0, "orthogonal")
        pm_shuf = ProcrustesMap(sw, sw.T, 1.0, "shuffled")
        pm_h = ProcrustesMap(hw, hw.T, 1.0, "orthogonal")
        if pre.get("whitened_w_ab") is not None:
            pm_w = ProcrustesMap(
                pre["whitened_w_ab"].to(torch.float32),
                pre["whitened_w_ba"].to(torch.float32),
                best_eta,
                "whitened",
            )
        else:
            pm_w = pm_orth
    else:
        cka_j = float(debiased_cka(_cosine_kernel_rows(ca["V_val"]), _cosine_kernel_rows(cb["V_val"])))
        pm_orth = fit_procrustes_map(ca["V_anchors"], cb["V_anchors"], eta=1.0)
        ev_orth = evaluate_procrustes_transfer_cosine(pm_orth, ca["V_val"], cb["V_val"])
        best_eta, pm_w, ev_w = 1.0, pm_orth, ev_orth
        for eta in (0.1, 0.2, 0.35, 0.5, 0.75):
            pm = fit_procrustes_map(ca["V_anchors"], cb["V_anchors"], eta=eta, eta_floor=0.1)
            ev = evaluate_procrustes_transfer_cosine(pm, ca["V_val"], cb["V_val"])
            if ev["cos_sym"] > ev_w["cos_sym"]:
                best_eta, pm_w, ev_w = eta, pm, ev
        pm_shuf = fit_procrustes_map(ca["V_anchors"], cb["V_anchors"], eta=1.0, shuffle_seed=SEED)
        pm_h = fit_procrustes_map(ca["H_anchors"], cb["H_anchors"], eta=1.0)
        al = {"pair": f"{fa} <-> {fb}", "cka_j": cka_j, "whitened_best_eta": best_eta, "orth_val": ev_orth, "whitened_val": ev_w}

    # Pass 2a: Estimate global mean unit cone directions mu_A, mu_B (and mu_h_A, mu_h_B) STRICTLY on `dev`
    acc_ga, cnt_ga = None, 0
    acc_gb, cnt_gb = None, 0
    acc_ha, cnt_ha = None, 0
    acc_hb, cnt_hb = None, 0
    for c_idx in range(n_chunks):
        i_start = c_idx * CHUNK_SIZE
        chk_a = torch.load(chunk_root / f"{fa}_c{c_idx}.pt", map_location="cpu", weights_only=False)
        chk_b = torch.load(chunk_root / f"{fb}_c{c_idx}.pt", map_location="cpu", weights_only=False)
        dev_gp_a, dev_gp_b, dev_hb_a, dev_hb_b = [], [], [], []
        for off in range(len(chk_a["he"])):
            if dev_mask[i_start + off]:
                dev_gp_a.append(chk_a["gp"][off])
                dev_gp_b.append(chk_b["gp"][off])
                dev_hb_a.append(chk_a["hb"][off])
                dev_hb_b.append(chk_b["hb"][off])
        acc_ga, cnt_ga = accumulate_unit_span_sum(dev_gp_a, acc=acc_ga, count=cnt_ga)
        acc_gb, cnt_gb = accumulate_unit_span_sum(dev_gp_b, acc=acc_gb, count=cnt_gb)
        acc_ha, cnt_ha = accumulate_unit_span_sum(dev_hb_a, acc=acc_ha, count=cnt_ha)
        acc_hb, cnt_hb = accumulate_unit_span_sum(dev_hb_b, acc=acc_hb, count=cnt_hb)
        del chk_a, chk_b
        gc.collect()

    mu_a, rlen_a = finalize_unit_cone_direction(acc_ga, cnt_ga)
    mu_b, rlen_b = finalize_unit_cone_direction(acc_gb, cnt_gb)
    mu_ha, rlen_ha = finalize_unit_cone_direction(acc_ha, cnt_ha)
    mu_hb, rlen_hb = finalize_unit_cone_direction(acc_hb, cnt_hb)

    def _mapped_cone_cos(ma: torch.Tensor, mb: torch.Tensor, pmap: ProcrustesMap) -> float:
        a = ma.to(torch.float32).unsqueeze(0)
        b = mb.to(torch.float32).unsqueeze(0)
        return float(score_procrustes_delta_j(a, b, pmap)["s_c1"])

    cone_geometry = {
        "dev_n_docs": int(dev_mask.sum()),
        "dev_n_spans_a": int(cnt_ga),
        "dev_n_spans_b": int(cnt_gb),
        "dev_mean_resultant_length_a": float(rlen_a),
        "dev_mean_resultant_length_b": float(rlen_b),
        "dev_h_mean_resultant_length_a": float(rlen_ha),
        "dev_h_mean_resultant_length_b": float(rlen_hb),
        "cos_orth_mu_a_mu_b": _mapped_cone_cos(mu_a, mu_b, pm_orth),
        "cos_whitened_mu_a_mu_b": _mapped_cone_cos(mu_a, mu_b, pm_w),
        "cos_shuf_mu_a_mu_b": _mapped_cone_cos(mu_a, mu_b, pm_shuf),
        "cos_h_mu_ha_mu_hb": _mapped_cone_cos(mu_ha, mu_hb, pm_h),
    }
    log(
        f"Dev cone geometry: R_A={rlen_a:.4f}, R_B={rlen_b:.4f} | "
        f"cos(W_orth mu_A, mu_B)={cone_geometry['cos_orth_mu_a_mu_b']:+.4f} | "
        f"cos(W_shuf mu_A, mu_B)={cone_geometry['cos_shuf_mu_a_mu_b']:+.4f}"
    )

    # Pass 2b: Pairwise scoring (standard + doc-centered + dev-centered + cone alignments)
    shuf_perm = np.random.default_rng(SEED).permutation(ca["V_probes"].shape[0])
    va, vb = ca["V_probes"].to(device), cb["V_probes"].to(device)
    ua, ub = ca["U_probes"].to(device), cb["U_probes"].to(device)
    mu_a_dev, mu_b_dev = mu_a.to(device), mu_b.to(device)
    mu_ha_dev, mu_hb_dev = mu_ha.to(device), mu_hb.to(device)

    p_rows: List[Dict[str, float]] = []
    for c_idx in range(n_chunks):
        i_start = c_idx * CHUNK_SIZE
        chk_a = torch.load(chunk_root / f"{fa}_c{c_idx}.pt", map_location="cpu", weights_only=False)
        chk_b = torch.load(chunk_root / f"{fb}_c{c_idx}.pt", map_location="cpu", weights_only=False)
        for off in range(len(chk_a["he"])):
            i = i_start + off
            gpa, gpb = chk_a["gp"][off].to(device), chk_b["gp"][off].to(device)
            gua, gub = chk_a["gu"][off].to(device), chk_b["gu"][off].to(device)
            hba, hbb = chk_a["hb"][off].to(device), chk_b["hb"][off].to(device)
            hea, heb = chk_a["he"][off].to(device), chk_b["he"][off].to(device)
            hLa, hLb = chk_a["hL"][off].to(device), chk_b["hL"][off].to(device)

            ks = score_doc_ks_suite(
                v_a=va, v_b=vb, u_a=ua, u_b=ub,
                h_ell_a=hea, h_ell_b=heb, h_L_a=hLa, h_L_b=hLb,
                beta=0.05, deflate_top1_pc=True, shuffle_perm=shuf_perm,
            )
            ab = score_centered_ablations(
                gpa=gpa, gpb=gpb, hba=hba, hbb=hbb,
                pm_orth=pm_orth, pm_w=pm_w, pm_shuf=pm_shuf, pm_h=pm_h,
                mu_a=mu_a_dev, mu_b=mu_b_dev, mu_ha=mu_ha_dev, mu_hb=mu_hb_dev,
            )
            c1_u = score_procrustes_delta_j(gua, gub, pm_orth)
            stm = torch.tensor(st_l[i], dtype=torch.bool, device=device)
            c1_st = (
                score_procrustes_delta_j(gpa[stm], gpb[stm], pm_orth)["s_c1"]
                if (gpa.shape[0] == len(stm) and int(stm.sum().item()) >= 2)
                else float("nan")
            )
            p_rows.append(
                {
                    **ks,
                    **ab,
                    "s_c1_unproj": c1_u["s_c1"],
                    "s_c1_single_tok": c1_st,
                    "s_c3b_local_gram": score_local_gram_cka(gpa, gpb),
                }
            )
        del chk_a, chk_b
        gc.collect()
        log(f"  Pairwise {ptag}: chunk {c_idx + 1}/{n_chunks} complete ({len(p_rows)}/{len(texts)} docs)")

    pdf = pd.DataFrame(p_rows)
    for c in pdf.columns:
        base_df[f"{ptag}__{c}"] = pdf[c].to_numpy()

    # Build strictly within-corpus Iso-PPL matched masks on `test`
    iso_dx_mask, iso_dx_meta = build_within_corpus_iso_ppl_mask(
        base_df, f"{sa}_ppl", f"{sb}_ppl", split="test", corpus="detectrl_x", max_pairs=40
    )
    iso_mg_mask, iso_mg_meta = build_within_corpus_iso_ppl_mask(
        base_df, f"{sa}_ppl", f"{sb}_ppl", split="test", corpus="mage", max_pairs=40
    )
    iso_all_mask = iso_dx_mask | iso_mg_mask
    base_df[f"{ptag}__is_iso_ppl_within"] = iso_all_mask
    base_df[f"{ptag}__is_iso_ppl_detectrl_x"] = iso_dx_mask
    base_df[f"{ptag}__is_iso_ppl_mage"] = iso_mg_mask

    scalar_cols = [
        f"{sa}_neg_nll", f"{sb}_neg_nll",
        f"{sa}_binoculars", f"{sb}_binoculars",
        f"{sa}_fast_detectgpt", f"{sb}_fast_detectgpt",
        f"{sa}_diveye", f"{sb}_diveye",
        f"{sa}_lapd", f"{sb}_lapd",
    ]

    # Define evaluation slices (strictly within `test`)
    is_dx = (base_df["corpus"] == "detectrl_x").to_numpy()
    is_mg = (base_df["corpus"] == "mage").to_numpy()
    is_clean_dx = is_dx & (base_df["attack"] == "general").to_numpy()
    is_atk_dx = is_dx & (base_df["attack"] != "general").to_numpy()

    slices: Dict[str, np.ndarray] = {
        "overall": test_mask,
        "detectrl_x": test_mask & is_dx,
        "detectrl_x_clean": test_mask & is_clean_dx,
        "detectrl_x_attacked": test_mask & is_atk_dx,
        "mage": test_mask & is_mg,
        "iso_ppl_overall": iso_all_mask,
        "iso_ppl_detectrl_x": iso_dx_mask,
        "iso_ppl_mage": iso_mg_mask,
    }

    eval_metrics = [
        # Primary + Centering Ablations
        f"{ptag}__s_c1",
        f"{ptag}__s_c1_whitened",
        f"{ptag}__s_c1_rshuf",
        f"{ptag}__s_c1_single_tok",
        f"{ptag}__h_space_cos",
        f"{ptag}__s_c1_doc_centered",
        f"{ptag}__s_c1_whitened_doc_centered",
        f"{ptag}__s_c1_rshuf_doc_centered",
        f"{ptag}__h_space_doc_centered",
        f"{ptag}__s_c1_doc_centered_unnorm",
        f"{ptag}__s_c1_rshuf_doc_centered_unnorm",
        f"{ptag}__s_c1_dev_centered",
        f"{ptag}__s_c1_whitened_dev_centered",
        f"{ptag}__s_c1_rshuf_dev_centered",
        f"{ptag}__h_space_dev_centered",
        f"{ptag}__cone_align_a",
        f"{ptag}__cone_align_b",
        f"{ptag}__h_cone_align_a",
        f"{ptag}__h_cone_align_b",
        # Tier-1 & Rotation-free controls
        f"{ptag}__s_c3b_local_gram",
        f"{ptag}__s_c3a",
        f"{ptag}__s_c3a_shuf",
        f"{ptag}__ku_hL_cka",
        f"{ptag}__ku_hl_cka",
        # Single & dual baselines
        f"{sa}_neg_nll", f"{sb}_neg_nll",
        f"{sa}_binoculars", f"{sb}_binoculars",
        f"{sa}_fast_detectgpt", f"{sb}_fast_detectgpt",
        f"{sa}_diveye", f"{sb}_diveye",
        f"{sa}_lapd", f"{sb}_lapd",
        f"{sa}_irm", f"{sb}_irm",
        f"{sa}_lastde", f"{sb}_lastde",
        f"{sa}_local_entropy_fluct", f"{sb}_local_entropy_fluct",
        f"{sa}_phd", f"{sb}_phd",
        f"{sa}_j_norm_perp", f"{sb}_j_norm_perp",
    ]

    cone_prod = (
        base_df[f"{ptag}__cone_align_a"].to_numpy(dtype=np.float64)
        * base_df[f"{ptag}__cone_align_b"].to_numpy(dtype=np.float64)
    )
    ref_c1_col = f"{ptag}__s_c1"

    slice_results: Dict[str, Dict[str, Any]] = {}
    for sname, smask in slices.items():
        res_s: Dict[str, Any] = {}
        for mcol in eval_metrics:
            short_key = mcol[len(f"{ptag}__"):] if mcol.startswith(f"{ptag}__") else mcol
            res_s[short_key] = evaluate_metric_on_slice(
                base_df,
                mcol,
                dev_mask=dev_mask,
                eval_mask=smask,
                scalar_cols=scalar_cols,
                ref_s_c1_col=ref_c1_col,
                cone_prod=cone_prod,
            )
        slice_results[sname] = res_s

    # Run hardened Kill-Gate across raw / doc_centered / dev_centered on overall, detectrl_x, mage
    vjp_fp32 = float(max(j_meta[bk].get("vjp_verification", {}).get("fp32_max_rel_err", 0.0) for bk, _, _, _ in TARGET_FAMILIES))
    vjp_bf16 = float(max(j_meta[bk].get("vjp_verification", {}).get("low_prec_max_rel_err", 0.0) for bk, _, _, _ in TARGET_FAMILIES))

    y_dev = base_df.loc[dev_mask, "label"].to_numpy(dtype=np.int64)
    z_dev = base_df.loc[dev_mask, scalar_cols].to_numpy(dtype=np.float64)

    kill_gate_ablations: Dict[str, Dict[str, Any]] = {}
    for scope_name, ev_mask, iso_m in (
        ("overall", test_mask, iso_all_mask),
        ("detectrl_x", test_mask & is_dx, iso_dx_mask),
        ("mage", test_mask & is_mg, iso_mg_mask),
    ):
        y_ev = base_df.loc[ev_mask, "label"].to_numpy(dtype=np.int64)
        z_ev = base_df.loc[ev_mask, scalar_cols].to_numpy(dtype=np.float64)
        iso_ev = iso_m[ev_mask]
        scope_res: Dict[str, Any] = {}
        for variant, c1_col, rshuf_col, hs_col in (
            ("raw", "s_c1", "s_c1_rshuf", "h_space_cos"),
            ("doc_centered", "s_c1_doc_centered", "s_c1_rshuf_doc_centered", "h_space_doc_centered"),
            ("dev_centered", "s_c1_dev_centered", "s_c1_rshuf_dev_centered", "h_space_dev_centered"),
        ):
            scope_res[variant] = evaluate_stage0_kill_gate(
                y_dev=y_dev,
                y_gate=y_ev,
                iso_mask_gate=iso_ev,
                s_c1_dev=pdf.loc[dev_mask, c1_col].to_numpy(),
                s_c1_gate=pdf.loc[ev_mask, c1_col].to_numpy(),
                s_c3a_dev=pdf.loc[dev_mask, "s_c3a"].to_numpy(),
                s_c3a_gate=pdf.loc[ev_mask, "s_c3a"].to_numpy(),
                s_c1_rshuf_gate=pdf.loc[ev_mask, rshuf_col].to_numpy(),
                s_c3a_shuf_gate=pdf.loc[ev_mask, "s_c3a_shuf"].to_numpy(),
                ku_hL_cka_dev=pdf.loc[dev_mask, "ku_hL_cka"].to_numpy(),
                ku_hL_cka_gate=pdf.loc[ev_mask, "ku_hL_cka"].to_numpy(),
                j_eq_i_dev=pdf.loc[dev_mask, "ku_hl_cka"].to_numpy(),
                j_eq_i_gate=pdf.loc[ev_mask, "ku_hl_cka"].to_numpy(),
                h_space_dev=pdf.loc[dev_mask, hs_col].to_numpy(),
                h_space_gate=pdf.loc[ev_mask, hs_col].to_numpy(),
                scalar_stack_dev=z_dev,
                scalar_stack_gate=z_ev,
                vjp_rel_err_fp32=vjp_fp32,
                vjp_rel_err_bf16=vjp_bf16,
                cross_family_j_cka=cka_j,
            )
        kill_gate_ablations[scope_name] = scope_res

    for scope_name in ("overall", "detectrl_x", "mage"):
        ov = slice_results[scope_name]
        log(
            f"=== {scope_name.upper()} (n={ov['s_c1']['n_eval']}) | "
            f"raw S_C1={ov['s_c1']['oriented_auroc']:.4f} (rshuf={ov['s_c1_rshuf']['oriented_auroc']:.4f}, H={ov['h_space_cos']['oriented_auroc']:.4f}) | "
            f"doc_c S_C1={ov['s_c1_doc_centered']['oriented_auroc']:.4f} (rshuf={ov['s_c1_rshuf_doc_centered']['oriented_auroc']:.4f}, H={ov['h_space_doc_centered']['oriented_auroc']:.4f}) | "
            f"dev_c S_C1={ov['s_c1_dev_centered']['oriented_auroc']:.4f} (rshuf={ov['s_c1_rshuf_dev_centered']['oriented_auroc']:.4f}, H={ov['h_space_dev_centered']['oriented_auroc']:.4f}) ==="
        )

    scores_p = OUT_DIR / "within_corpus_scores_400.parquet"
    summary_p = OUT_DIR / "within_corpus_diag_summary.json"
    manifest_p = OUT_DIR / "within_corpus_diag_manifest.json"

    base_df.to_parquet(scores_p, index=False)
    summary = {
        "diagnostic": "stage0_within_corpus_and_mean_cone_anisotropy",
        "pair": f"{fa} <-> {fb}",
        "pair_tag": ptag,
        "gpu": gpu_name,
        "dtype": str(model_dtype),
        "dataset": {
            "n_total": int(len(base_df)),
            "n_dev": int(dev_mask.sum()),
            "n_test": int(test_mask.sum()),
            "corpus_split_label_counts": {
                f"{c}|{sp}|y={y}": int(n)
                for (c, sp, y), n in base_df.groupby(["corpus", "split", "label"]).size().items()
            },
            "mage_domain_counts_by_label": {
                f"{dom}|y={y}": int(n)
                for (dom, y), n in base_df[base_df["corpus"] == "mage"].groupby(["domain", "label"]).size().items()
            },
            "detectrl_x_attack_counts_by_label": {
                f"{atk}|y={y}": int(n)
                for (atk, y), n in base_df[base_df["corpus"] == "detectrl_x"].groupby(["attack", "label"]).size().items()
            },
        },
        "alignment": al,
        "cone_geometry_dev": cone_geometry,
        "iso_ppl_matching": {
            "detectrl_x": iso_dx_meta,
            "mage": iso_mg_meta,
            "overall_n_docs": int(iso_all_mask.sum()),
        },
        "slices": slice_results,
        "kill_gate_ablations": kill_gate_ablations,
        "elapsed_seconds": round(time.monotonic() - T0, 2),
    }
    summary_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_sha256_manifest(
        [scores_p, summary_p],
        manifest_p,
        extra_meta={"stage": "within_corpus_diag", "pair": ptag},
    )
    shutil.rmtree(chunk_root, ignore_errors=True)
    log(f"ALL DONE in {summary['elapsed_seconds']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
