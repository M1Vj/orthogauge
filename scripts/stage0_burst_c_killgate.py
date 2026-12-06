"""Stage-0 Burst C (Colab A100/H100, <= 35 min):
Scores all 600 Stage-0 Kill-Gate pilot documents across:
  - Qwen2.5-7B + Qwen2.5-7B-Instruct (87% depth)
  - OLMo-2-1124-7B + OLMo-2-1124-7B-Instruct (87% depth)
Computes:
  - Tier 1 (Doc-KS-Lift S_C3a), Final-Layer Logit-Cov CKA (K_{U,h_L}), J=I (K_{U,h_ell}),
    word-label-shuffled null (K_S^{B,pi}), s_c3a_vs_hL
  - Tier 2 (Procrustes-DeltaJ S_C1 orthogonal default & whitened, R_shuf, unprojected,
    single-token k_A=k_B=1, Local-Gram-CKA S_C3b, J-Norm-Only, Static H-Space Procrustes)
  - Full late-2026 scalar baselines (PPL, Log-Rank, LRR, Fast-DetectGPT, Binoculars, Lastde++,
    DivEye, LAPD, IRM, Local Entropy Fluctuations, PHD)
  - Explicit Iso-Perplexity ESL-vs-AI matched slice on the 400-doc frozen gate fold
  - Hardened P1-5 Stage-0 Kill-Gate Verdict!
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Optional

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

REMOTE_ROOT = Path(os.environ.get("ORTHOGAUGE_ROOT", str(Path(__file__).resolve().parent.parent)))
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
from orthogauge.stats import compute_auroc, compute_tpr_at_fpr, evaluate_stage0_kill_gate


T0 = time.monotonic()
DIR_A = REMOTE_ROOT / "stage0_a"
DIR_B = REMOTE_ROOT / "stage0_b"
OUT_DIR = REMOTE_ROOT / "outputs" / "stage0_c"
CACHE_DIR = Path(os.environ.get("HF_CACHE_DIR", str(REMOTE_ROOT / ".hf_cache")))
CHUNK_ROOT = Path(os.environ.get("ORTHOGAUGE_CHUNK_DIR", str(REMOTE_ROOT / ".tmp_og_chunks_7b")))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CC_MAJOR = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
MODEL_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and CC_MAJOR >= 8) else torch.float16
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
MAX_LEN = 512
SEED = 20261204
CHUNK_SIZE = 100


def log(msg: str) -> None:
    print(f"[stage0_c +{time.monotonic() - T0:6.1f}s] {msg}", flush=True)


def _cosine_kernel_rows(mat: torch.Tensor) -> np.ndarray:
    m = mat.to(torch.float64)
    m = m - m.mean(dim=0, keepdim=True)
    m = m / torch.clamp(m.norm(dim=-1, keepdim=True), min=1e-12)
    return (m @ m.T).cpu().numpy()


def _load_j_checkpoint(base_key: str) -> tuple[dict, Optional[dict], Path]:
    """Load either Burst-B `jlens_<key>_l87.pt` or atomic `j_<key>_l87.pt` checkpoint."""
    candidates = [
        DIR_B / f"jlens_{base_key}_l87.pt",
        DIR_B / f"j_{base_key}_l87.pt",
    ]
    ckpt_path = next((p for p in candidates if p.is_file()), None)
    if ckpt_path is None:
        raise FileNotFoundError(f"Missing J_ell checkpoint for {base_key}; checked: {[str(p) for p in candidates]}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta_p = DIR_B / f"j_{base_key}_l87_metrics.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else None
    return ckpt, meta, ckpt_path


def _load_or_fit_procrustes_and_metrics(
    j_q: dict,
    j_o: dict,
    meta_q: Optional[dict],
    meta_o: Optional[dict],
) -> tuple[ProcrustesMap, ProcrustesMap, ProcrustesMap, ProcrustesMap, dict]:
    """Load precomputed compact Procrustes bundle, Burst-B maps, or fit on-the-fly from atomic J_ell."""
    pre_p = DIR_B / "precomputed_qwen7b_olmo7b.pt"
    proc_p = DIR_B / "procrustes_qwen25_olmo2_l87.pt"
    b_metrics_p = DIR_B / "stage0_burst_b_metrics.json"
    b_metrics = json.loads(b_metrics_p.read_text(encoding="utf-8")) if b_metrics_p.is_file() else None

    alignment: dict = {}
    pre_vjp: Optional[dict] = None

    if pre_p.is_file():
        log(f"Loading compact precomputed Procrustes bundle from {pre_p.name}...")
        pre = torch.load(pre_p, map_location="cpu", weights_only=False)
        alignment = dict(pre.get("alignment", {}))
        pre_vjp = pre.get("vjp_verification")
        if "orth_w" in pre:
            ow = pre["orth_w"].to(torch.float32)
            sw = pre["shuf_w"].to(torch.float32)
            hw = pre["h_w"].to(torch.float32)
            pmap_orth = ProcrustesMap(ow, ow.T, 1.0, "orthogonal")
            pmap_shuf = ProcrustesMap(sw, sw.T, 1.0, "shuffled")
            pmap_h = ProcrustesMap(hw, hw.T, 1.0, "orthogonal")
            best_eta = float(alignment.get("whitened_best_eta", 1.0))
            if pre.get("whitened_w_ab") is not None and pre.get("whitened_w_ba") is not None:
                pmap_white = ProcrustesMap(
                    pre["whitened_w_ab"].to(torch.float32),
                    pre["whitened_w_ba"].to(torch.float32),
                    best_eta,
                    "whitened",
                )
            else:
                pmap_white = pmap_orth
        else:
            pmap_orth = ProcrustesMap(
                pre["orth"]["w_a_to_b"].to(torch.float32),
                pre["orth"]["w_b_to_a"].to(torch.float32),
                1.0,
                "orthogonal",
            )
            pmap_white = ProcrustesMap(
                pre["whitened"]["w_a_to_b"].to(torch.float32),
                pre["whitened"]["w_b_to_a"].to(torch.float32),
                float(pre["whitened"].get("eta", 1.0)),
                "whitened",
            )
            pmap_shuf = ProcrustesMap(
                pre["shuffled"]["w_a_to_b"].to(torch.float32),
                pre["shuffled"]["w_b_to_a"].to(torch.float32),
                1.0,
                "shuffled",
            )
            pmap_h = ProcrustesMap(
                pre["h_space"]["w_a_to_b"].to(torch.float32),
                pre["h_space"]["w_b_to_a"].to(torch.float32),
                1.0,
                "orthogonal",
            )
    elif proc_p.is_file():
        log(f"Loading Burst-B Procrustes maps from {proc_p.name}...")
        pmaps_raw = torch.load(proc_p, map_location="cpu", weights_only=False)
        pmap_orth = ProcrustesMap(
            pmaps_raw["orth"]["w_a_to_b"].to(torch.float32),
            pmaps_raw["orth"]["w_b_to_a"].to(torch.float32),
            1.0,
            "orthogonal",
        )
        pmap_white = ProcrustesMap(
            pmaps_raw["whitened"]["w_a_to_b"].to(torch.float32),
            pmaps_raw["whitened"]["w_b_to_a"].to(torch.float32),
            float(pmaps_raw["whitened"]["eta"]),
            "whitened",
        )
        pmap_shuf = ProcrustesMap(
            pmaps_raw["shuffled"]["w_a_to_b"].to(torch.float32),
            pmaps_raw["shuffled"]["w_b_to_a"].to(torch.float32),
            1.0,
            "shuffled",
        )
        pmap_h = ProcrustesMap(
            pmaps_raw["h_space"]["w_a_to_b"].to(torch.float32),
            pmaps_raw["h_space"]["w_b_to_a"].to(torch.float32),
            1.0,
            "orthogonal",
        )
        if b_metrics is not None:
            alignment = {
                "cka_j": float(b_metrics["cross_family_j_cka_l87"]),
                "cka_u": float(b_metrics["cross_family_u_cka_l87"]),
                "cka_h": float(b_metrics["cross_family_h_cka_l87"]),
                "orth_val": b_metrics["procrustes_orth_val"],
                "whitened_best_eta": float(b_metrics["procrustes_whitened_best_eta"]),
                "whitened_val": b_metrics["procrustes_whitened_val"],
                "shuffled_val": b_metrics["procrustes_shuffled_val"],
                "h_space_val": b_metrics["procrustes_h_space_val"],
            }
    else:
        log("No precomputed Procrustes file found; fitting cross-family Procrustes maps from J_ell checkpoints...")
        cka_j = debiased_cka(_cosine_kernel_rows(j_q["V_val"]), _cosine_kernel_rows(j_o["V_val"]))
        cka_u = debiased_cka(_cosine_kernel_rows(j_q["U_val"]), _cosine_kernel_rows(j_o["U_val"]))
        cka_h = debiased_cka(_cosine_kernel_rows(j_q["H_val"]), _cosine_kernel_rows(j_o["H_val"]))

        pmap_orth = fit_procrustes_map(j_q["V_anchors"], j_o["V_anchors"], eta=1.0)
        ev_orth = evaluate_procrustes_transfer_cosine(pmap_orth, j_q["V_val"], j_o["V_val"])
        best_eta, pmap_white, ev_w = 1.0, pmap_orth, ev_orth
        for eta in (0.1, 0.2, 0.35, 0.5, 0.75):
            pm = fit_procrustes_map(j_q["V_anchors"], j_o["V_anchors"], eta=eta, eta_floor=0.1)
            ev = evaluate_procrustes_transfer_cosine(pm, j_q["V_val"], j_o["V_val"])
            if ev["cos_sym"] > ev_w["cos_sym"]:
                best_eta, pmap_white, ev_w = eta, pm, ev
        pmap_shuf = fit_procrustes_map(j_q["V_anchors"], j_o["V_anchors"], eta=1.0, shuffle_seed=SEED)
        ev_shuf = evaluate_procrustes_transfer_cosine(pmap_shuf, j_q["V_val"], j_o["V_val"])
        pmap_h = fit_procrustes_map(j_q["H_anchors"], j_o["H_anchors"], eta=1.0)
        ev_h = evaluate_procrustes_transfer_cosine(pmap_h, j_q["H_val"], j_o["H_val"])
        alignment = {
            "pair": "qwen25_7b <-> olmo2_7b",
            "cka_j": float(cka_j),
            "cka_u": float(cka_u),
            "cka_h": float(cka_h),
            "orth_val": ev_orth,
            "whitened_best_eta": float(best_eta),
            "whitened_val": ev_w,
            "shuffled_val": ev_shuf,
            "h_space_val": ev_h,
        }

    # Resolve cross-family CKA_J and VJP numerical verification metrics
    if "cka_j" in alignment:
        cka_j_val = float(alignment["cka_j"])
    elif b_metrics is not None and "cross_family_j_cka_l87" in b_metrics:
        cka_j_val = float(b_metrics["cross_family_j_cka_l87"])
    elif "V_val" in j_q and "V_val" in j_o:
        cka_j_val = float(debiased_cka(_cosine_kernel_rows(j_q["V_val"]), _cosine_kernel_rows(j_o["V_val"])))
    else:
        cka_j_val = float("nan")

    vjp_fp32 = float("nan")
    vjp_low = float("nan")
    if b_metrics is not None:
        vjp_fp32 = float(b_metrics.get("max_vjp_rel_err_fp32", float("nan")))
        vjp_low = float(
            b_metrics.get(
                "max_vjp_rel_err_bf16",
                b_metrics.get("max_vjp_rel_err_low_prec", float("nan")),
            )
        )
    else:
        vjp_entries = []
        for m in (meta_q, meta_o):
            if m and isinstance(m.get("vjp_verification"), dict):
                vjp_entries.append(m["vjp_verification"])
        if not vjp_entries and isinstance(pre_vjp, dict):
            vjp_entries = [v for v in pre_vjp.values() if isinstance(v, dict)]
        if vjp_entries:
            vjp_fp32 = float(max(float(v["fp32_max_rel_err"]) for v in vjp_entries))
            vjp_low = float(
                max(
                    float(
                        v.get(
                            "low_prec_max_rel_err",
                            v.get("bf16_max_rel_err", v.get("fp16_max_rel_err", float("nan"))),
                        )
                    )
                    for v in vjp_entries
                )
            )

    resolved_meta = {
        "alignment": alignment,
        "cross_family_j_cka_l87": cka_j_val,
        "max_vjp_rel_err_fp32": vjp_fp32,
        "max_vjp_rel_err_bf16": vjp_low,
    }
    log(
        f"Alignment qwen7b_olmo7b: CKA_J={cka_j_val:.4f} | "
        f"VJP fp32={vjp_fp32:.3g} | low_prec={vjp_low:.3g}"
    )
    return pmap_orth, pmap_white, pmap_shuf, pmap_h, resolved_meta


def run_family_pass(
    base_key: str,
    inst_key: str,
    texts: list[str],
    spans_per_doc: list[list[tuple[int, ...]]],
    input_ids_per_doc: list[list[int]],
    j_ell_cpu: torch.Tensor,
    layer_idx: int,
    chunk_root: Path,
    chunk_size: int = CHUNK_SIZE,
) -> dict:
    """Run base (Theorem 2 single-pass + logits + h_ell + h_L) then instruct (logits only).

    Flushes hidden/pullback tensors in `chunk_size`-doc chunks to `chunk_root` so peak CPU RAM
    stays < 2.5 GB even at 7B (d=4096).
    """
    spec = MODEL_REGISTRY[base_key]
    j_ell = j_ell_cpu.to(device=DEVICE, dtype=torch.float32)

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    colocate_inst = vram_gb >= 60.0
    n_docs = len(texts)
    n_chunks = (n_docs + chunk_size - 1) // chunk_size

    log(
        f"Loading BASE {spec.repo_id} (layer {layer_idx}/{spec.num_layers}, dtype={MODEL_DTYPE}, "
        f"VRAM={vram_gb:.1f}GB, colocate={colocate_inst}, chunk={chunk_size})..."
    )
    model, _, _ = load_observer_model(
        base_key,
        device=DEVICE,
        attn_implementation=ORTHOGAUGE_ATTN_NAME,
        cache_dir=str(CACHE_DIR),
        dtype_override=MODEL_DTYPE,
    )
    w_u = get_lm_head_weight(model).detach()
    norm_w = get_final_norm(model).weight.detach()
    u_fn = lambda tids: compute_effective_readout_vectors(w_u, norm_w, norm_type=spec.norm_type, token_ids=tids)

    inst_model = None
    if colocate_inst:
        log(f"VRAM={vram_gb:.1f}GB >= 60GB: loading INSTRUCT {MODEL_REGISTRY[inst_key].repo_id} alongside BASE...")
        inst_model, _, _ = load_observer_model(
            inst_key,
            device=DEVICE,
            attn_implementation="sdpa",
            cache_dir=str(CACHE_DIR),
            dtype_override=MODEL_DTYPE,
        )
    else:
        log(f"VRAM={vram_gb:.1f}GB < 60GB: running sequential BASE then INSTRUCT pass (14 GB peak VRAM)...")

    single_metrics = []
    dual_metrics = []
    t_f = time.monotonic()

    for c_idx in range(n_chunks):
        i_start = c_idx * chunk_size
        i_end = min(n_docs, i_start + chunk_size)
        gp_c, gu_c, hb_c, he_c, hL_c = [], [], [], [], []
        log(f"  {base_key}: docs {i_start}..{i_end - 1}/{n_docs} (+{time.monotonic() - t_f:.1f}s)")

        for i in range(i_start, i_end):
            ids_list = input_ids_per_doc[i]
            doc_spans = spans_per_doc[i]
            inp = torch.tensor(ids_list, dtype=torch.long, device=DEVICE).unsqueeze(0)

            # 1. Theorem 2 single-pass pullback + capture h_ell, pre-norm h_L
            if len(doc_spans) >= 2:
                g_span, h_ell, h_L = compute_span_pullbacks_single_pass(
                    model, inp, doc_spans, u_fn, layer_idx, return_hidden_states=True
                )
                g_perp = strip_static_span_subspace_batch(g_span, inp[0], doc_spans, u_fn, j_ell)
                b_pos = torch.tensor([sp[0] - 1 for sp in doc_spans], dtype=torch.long, device=DEVICE)
                h_bnd = h_ell[b_pos]
                j_norm = float(g_perp.float().norm(dim=-1).mean().item())
                j_raw_norm = float(g_span.float().norm(dim=-1).mean().item())
                gp_c.append(g_perp.to(torch.float16).cpu())
                gu_c.append(g_span.to(torch.float16).cpu())
                hb_c.append(h_bnd.to(torch.float16).cpu())
            else:
                cap_e, cap_L = [], []
                h1 = get_decoder_layers(model)[layer_idx].register_forward_hook(
                    lambda _m, _i, o: cap_e.append(o[0] if isinstance(o, tuple) else o)
                )
                h2 = get_final_norm(model).register_forward_pre_hook(lambda _m, x: cap_L.append(x[0]))
                try:
                    with torch.inference_mode():
                        _ = model(input_ids=inp, use_cache=False)
                    h_ell, h_L = cap_e[0][0], cap_L[0][0]
                finally:
                    h1.remove()
                    h2.remove()
                j_norm, j_raw_norm = float("nan"), float("nan")
                gp_c.append(torch.empty((0, spec.d_model), dtype=torch.float16))
                gu_c.append(torch.empty((0, spec.d_model), dtype=torch.float16))
                hb_c.append(torch.empty((0, spec.d_model), dtype=torch.float16))

            he_c.append(h_ell.to(torch.float16).cpu())
            hL_c.append(h_L.to(torch.float16).cpu())

            # 2. Fast inference logits reusing pre-norm h_L (saves a full 7B base forward pass!)
            with torch.inference_mode():
                logits_b = model.lm_head(get_final_norm(model)(h_L.unsqueeze(0)))
                tok_stats = extract_token_stats_from_logits(logits_b, inp)
                sm = score_single_model_baselines(tok_stats)
                sm["phd"] = estimate_phd_intrinsic_dim(h_ell.float())
                sm["j_norm_perp"] = j_norm
                sm["j_norm_raw"] = j_raw_norm
                sm["n_tokens"] = len(ids_list)
                single_metrics.append(sm)
                if colocate_inst and inst_model is not None:
                    logits_i = inst_model(input_ids=inp, use_cache=False).logits
                    dual_metrics.append(score_dual_base_instruct_baselines(logits_b, logits_i, inp))

        # Flush chunk to local disk immediately to keep CPU RAM < 2.5 GB!
        torch.save(
            {"gp": gp_c, "gu": gu_c, "hb": hb_c, "he": he_c, "hL": hL_c},
            chunk_root / f"{base_key}_c{c_idx}.pt",
        )
        del gp_c, gu_c, hb_c, he_c, hL_c
        gc.collect()

    final_norm_cpu = get_final_norm(model).to("cpu") if not colocate_inst else None
    lm_head_cpu = model.lm_head.to("cpu") if not colocate_inst else None
    del model, w_u, norm_w, j_ell
    if inst_model is not None:
        del inst_model
    gc.collect()
    torch.cuda.empty_cache()

    if not colocate_inst:
        log(f"Loading INSTRUCT {MODEL_REGISTRY[inst_key].repo_id} sequentially for exact Binoculars/LAPD/IRM...")
        inst_model, _, _ = load_observer_model(
            inst_key,
            device=DEVICE,
            attn_implementation="sdpa",
            cache_dir=str(CACHE_DIR),
            dtype_override=MODEL_DTYPE,
        )
        # Recompute exact base logits on-the-fly from disk-chunked h_L using base final_norm + lm_head (~0.5 GB VRAM!)
        final_norm_dev = final_norm_cpu.to(device=DEVICE, dtype=MODEL_DTYPE)
        lm_head_dev = lm_head_cpu.to(device=DEVICE, dtype=MODEL_DTYPE)
        t_i = time.monotonic()
        for c_idx in range(n_chunks):
            i_start = c_idx * chunk_size
            i_end = min(n_docs, i_start + chunk_size)
            log(f"  {inst_key}: docs {i_start}..{i_end - 1}/{n_docs} (+{time.monotonic() - t_i:.1f}s)")
            hL_c = torch.load(chunk_root / f"{base_key}_c{c_idx}.pt", map_location="cpu", weights_only=False)["hL"]
            for off, hL_cpu in enumerate(hL_c):
                i = i_start + off
                inp = torch.tensor(input_ids_per_doc[i], dtype=torch.long, device=DEVICE).unsqueeze(0)
                hL_i = hL_cpu.to(device=DEVICE, dtype=MODEL_DTYPE).unsqueeze(0)
                with torch.inference_mode():
                    logits_b = lm_head_dev(final_norm_dev(hL_i))
                    logits_i = inst_model(input_ids=inp, use_cache=False).logits
                    dual_metrics.append(score_dual_base_instruct_baselines(logits_b, logits_i, inp))
            del hL_c
            gc.collect()
        del inst_model, final_norm_dev, lm_head_dev, final_norm_cpu, lm_head_cpu
        gc.collect()
        torch.cuda.empty_cache()

    log(f"  {base_key}: finished {n_docs} docs in {time.monotonic() - t_f:.1f}s")
    return {
        "single": single_metrics,
        "dual": dual_metrics,
        "n_chunks": n_chunks,
    }


def build_iso_ppl_esl_vs_ai_mask(df: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Match ESL human vs AI on the 400-doc frozen gate fold minimizing |d log PPL_A| + |d log PPL_B|."""
    gate = df["split"] == "gate"
    esl_idx = df.index[gate & (df["label"] == 0) & (df["pilot_stratum"] == "esl_human")].tolist()
    # Include all gate human if ESL alone has < 50 valid
    ai_idx = df.index[gate & (df["label"] == 1)].tolist()

    def _lp(idx_list):
        a = np.log(np.clip(df.loc[idx_list, "qwen_ppl"].to_numpy(dtype=np.float64), 1e-3, 1e6))
        b = np.log(np.clip(df.loc[idx_list, "olmo_ppl"].to_numpy(dtype=np.float64), 1e-3, 1e6))
        return a, b

    a_h, b_h = _lp(esl_idx)
    a_m, b_m = _lp(ai_idx)
    used_ai = set()
    pairs = []
    diffs_a, diffs_b = [], []
    # Greedy 1-to-1 closest perplexity matching
    cand_pairs = []
    for i, hi in enumerate(esl_idx):
        if not (np.isfinite(a_h[i]) and np.isfinite(b_h[i])):
            continue
        for j, mi in enumerate(ai_idx):
            if not (np.isfinite(a_m[j]) and np.isfinite(b_m[j])):
                continue
            d_a = abs(float(df.loc[hi, "qwen_ppl"] - df.loc[mi, "qwen_ppl"]))
            d_b = abs(float(df.loc[hi, "olmo_ppl"] - df.loc[mi, "olmo_ppl"]))
            cost = abs(a_h[i] - a_m[j]) + abs(b_h[i] - b_m[j])
            cand_pairs.append((cost, d_a, d_b, hi, mi))
    cand_pairs.sort(key=lambda x: x[0])

    used_h = set()
    for cost, d_a, d_b, hi, mi in cand_pairs:
        if hi in used_h or mi in used_ai:
            continue
        used_h.add(hi)
        used_ai.add(mi)
        pairs.append((hi, mi))
        diffs_a.append(d_a)
        diffs_b.append(d_b)
        if len(pairs) >= min(65, len(esl_idx)):
            break

    iso_mask = np.zeros(len(df), dtype=bool)
    for hi, mi in pairs:
        iso_mask[hi] = True
        iso_mask[mi] = True
    meta = {
        "n_pairs": len(pairs),
        "median_abs_dppl_qwen": float(np.median(diffs_a)) if diffs_a else float("nan"),
        "median_abs_dppl_olmo": float(np.median(diffs_b)) if diffs_b else float("nan"),
        "mean_abs_dppl_qwen": float(np.mean(diffs_a)) if diffs_a else float("nan"),
        "mean_abs_dppl_olmo": float(np.mean(diffs_b)) if diffs_b else float("nan"),
    }
    return iso_mask, meta


def main() -> None:
    register_orthogauge_attention()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    log(f"GPU={GPU_NAME} (cc={CC_MAJOR}) | dtype={MODEL_DTYPE} | chunk_size={CHUNK_SIZE}")

    pilot_df = pd.read_parquet(DIR_A / "stage0_pilot_600.parquet").reset_index(drop=True)
    assert_group_disjoint_splits(pilot_df, split_col="split", group_col="group_id")
    texts = pilot_df["text"].tolist()

    j_q, meta_q, path_q = _load_j_checkpoint("qwen25_7b")
    j_o, meta_o, path_o = _load_j_checkpoint("olmo2_7b")
    log(f"Loaded J_ell checkpoints: {path_q.name}, {path_o.name}")

    pmap_orth, pmap_white, pmap_shuf, pmap_h, b_metrics = _load_or_fit_procrustes_and_metrics(
        j_q, j_o, meta_q, meta_o
    )
    j_ell_q = j_q["J_ell"]
    j_ell_o = j_o["J_ell"]
    layer_q = int(j_q.get("layer_idx", MODEL_REGISTRY["qwen25_7b"].layer_87))
    layer_o = int(j_o.get("layer_idx", MODEL_REGISTRY["olmo2_7b"].layer_87))
    v_q_cpu = j_q["V_probes"]
    v_o_cpu = j_o["V_probes"]
    u_q_cpu = j_q["U_probes"]
    u_o_cpu = j_o["U_probes"]
    del j_q, j_o
    gc.collect()

    # 1. Pre-tokenize & compute exact synchronized character spans across Qwen2.5-7B & OLMo-2-1124-7B
    log("Tokenizing 600 pilot docs & building synchronized character spans (max_length=512)...")
    tok_q = AutoTokenizer.from_pretrained(MODEL_REGISTRY["qwen25_7b"].repo_id, revision=MODEL_REGISTRY["qwen25_7b"].revision, use_fast=True, cache_dir=str(CACHE_DIR))
    tok_o = AutoTokenizer.from_pretrained(MODEL_REGISTRY["olmo2_7b"].repo_id, revision=MODEL_REGISTRY["olmo2_7b"].revision, use_fast=True, cache_dir=str(CACHE_DIR))

    ids_q_all, ids_o_all = [], []
    spans_q_all, spans_o_all, single_tok_masks = [], [], []
    for txt in texts:
        iq, oq = tokenize_with_offsets(tok_q, txt, max_length=MAX_LEN)
        io, oo = tokenize_with_offsets(tok_o, txt, max_length=MAX_LEN)
        spans = build_synchronized_spans(oq, oo)
        ids_q_all.append(iq)
        ids_o_all.append(io)
        spans_q_all.append([s.tokens_a for s in spans])
        spans_o_all.append([s.tokens_b for s in spans])
        single_tok_masks.append([s.k_a == 1 and s.k_b == 1 for s in spans])

    if CHUNK_ROOT.exists():
        shutil.rmtree(CHUNK_ROOT)
    CHUNK_ROOT.mkdir(parents=True, exist_ok=True)

    try:
        # 2. Run Qwen2.5-7B + Instruct, then OLMo-2-1124-7B + Instruct (disk-chunked to keep CPU RAM < 2.5 GB)
        res_q = run_family_pass(
            "qwen25_7b", "qwen25_7b_inst", texts, spans_q_all, ids_q_all, j_ell_q, layer_q, CHUNK_ROOT, CHUNK_SIZE
        )
        res_o = run_family_pass(
            "olmo2_7b", "olmo2_7b_inst", texts, spans_o_all, ids_o_all, j_ell_o, layer_o, CHUNK_ROOT, CHUNK_SIZE
        )
        n_chunks = res_q["n_chunks"]

        # 3. Pairwise Tier-1 & Tier-2 scoring + ALL P0-3 / P1-1 / P1-5 controls (streamed per chunk)
        log("Computing pairwise Tier-1 (Doc-KS-Lift + K_{U,h_L}) & Tier-2 (Procrustes-DeltaJ + controls)...")
        v_q = v_q_cpu.to(DEVICE)
        v_o = v_o_cpu.to(DEVICE)
        u_q = u_q_cpu.to(DEVICE)
        u_o = u_o_cpu.to(DEVICE)
        rng = np.random.default_rng(SEED)
        shuf_perm = rng.permutation(v_q.shape[0])

        rows = []
        for c_idx in range(n_chunks):
            i_start = c_idx * CHUNK_SIZE
            chk_q = torch.load(CHUNK_ROOT / f"qwen25_7b_c{c_idx}.pt", map_location="cpu", weights_only=False)
            chk_o = torch.load(CHUNK_ROOT / f"olmo2_7b_c{c_idx}.pt", map_location="cpu", weights_only=False)
            for off in range(len(chk_q["he"])):
                i = i_start + off
                gp_q = chk_q["gp"][off].to(DEVICE)
                gp_o = chk_o["gp"][off].to(DEVICE)
                gu_q = chk_q["gu"][off].to(DEVICE)
                gu_o = chk_o["gu"][off].to(DEVICE)
                hb_q = chk_q["hb"][off].to(DEVICE)
                hb_o = chk_o["hb"][off].to(DEVICE)
                he_q = chk_q["he"][off].to(DEVICE)
                he_o = chk_o["he"][off].to(DEVICE)
                hL_q = chk_q["hL"][off].to(DEVICE)
                hL_o = chk_o["hL"][off].to(DEVICE)

                # Tier 1 + P0-3 controls
                ks_res = score_doc_ks_suite(
                    v_a=v_q, v_b=v_o, u_a=u_q, u_b=u_o,
                    h_ell_a=he_q, h_ell_b=he_o, h_L_a=hL_q, h_L_b=hL_o,
                    beta=0.05, deflate_top1_pc=True, shuffle_perm=shuf_perm,
                )

                # Tier 2 + controls
                c1_orth = score_procrustes_delta_j(gp_q, gp_o, pmap_orth)
                c1_white = score_procrustes_delta_j(gp_q, gp_o, pmap_white)
                c1_shuf = score_procrustes_delta_j(gp_q, gp_o, pmap_shuf)
                c1_unproj = score_procrustes_delta_j(gu_q, gu_o, pmap_orth)
                h_space = score_procrustes_delta_j(hb_q, hb_o, pmap_h)

                # Strict single-token-only ablation (k_A == k_B == 1)
                st_mask = torch.tensor(single_tok_masks[i], dtype=torch.bool, device=DEVICE)
                if gp_q.shape[0] == len(st_mask) and int(st_mask.sum().item()) >= 2:
                    c1_st = score_procrustes_delta_j(gp_q[st_mask], gp_o[st_mask], pmap_orth)["s_c1"]
                else:
                    c1_st = float("nan")

                # Rotation-free Local-Gram-CKA S_C3b
                s_c3b = score_local_gram_cka(gp_q, gp_o)

                row = {
                    **{f"qwen_{k}": v for k, v in res_q["single"][i].items()},
                    **{f"qwen_{k}": v for k, v in res_q["dual"][i].items()},
                    **{f"olmo_{k}": v for k, v in res_o["single"][i].items()},
                    **{f"olmo_{k}": v for k, v in res_o["dual"][i].items()},
                    **ks_res,
                    "s_c1": c1_orth["s_c1"],
                    "s_c1_ab": c1_orth["s_c1_ab"],
                    "s_c1_ba": c1_orth["s_c1_ba"],
                    "n_valid_spans": c1_orth["n_valid_spans"],
                    "n_single_tok_spans": int(sum(single_tok_masks[i])),
                    "s_c1_whitened": c1_white["s_c1"],
                    "s_c1_rshuf": c1_shuf["s_c1"],
                    "s_c1_unproj": c1_unproj["s_c1"],
                    "s_c1_single_tok": c1_st,
                    "h_space_cos": h_space["s_c1"],
                    "s_c3b_local_gram": s_c3b,
                    "fertility_ratio": float(len(ids_q_all[i])) / max(float(len(ids_o_all[i])), 1.0),
                }
                rows.append(row)
            del chk_q, chk_o
            gc.collect()
            log(f"  Pairwise scoring: chunk {c_idx + 1}/{n_chunks} complete ({len(rows)}/{len(texts)} docs)")
    finally:
        shutil.rmtree(CHUNK_ROOT, ignore_errors=True)

    scores_df = pd.concat([pilot_df, pd.DataFrame(rows)], axis=1)
    iso_mask, iso_meta = build_iso_ppl_esl_vs_ai_mask(scores_df)
    scores_df["is_iso_ppl_esl_vs_ai"] = iso_mask
    scores_df.to_parquet(OUT_DIR / "stage0_scores_600.parquet", index=False)

    # 4. Evaluate Hardened P1-5 Stage-0 Kill-Gate
    dev = (scores_df["split"] == "dev").to_numpy()
    gate = (scores_df["split"] == "gate").to_numpy()

    scalar_cols = [
        "qwen_neg_nll", "olmo_neg_nll",
        "qwen_binoculars", "olmo_binoculars",
        "qwen_fast_detectgpt", "olmo_fast_detectgpt",
        "qwen_diveye", "olmo_diveye",
        "qwen_lapd", "olmo_lapd",
    ]
    z_dev = scores_df.loc[dev, scalar_cols].to_numpy(dtype=np.float64)
    z_gate = scores_df.loc[gate, scalar_cols].to_numpy(dtype=np.float64)

    verdict = evaluate_stage0_kill_gate(
        y_dev=scores_df.loc[dev, "label"].to_numpy(),
        y_gate=scores_df.loc[gate, "label"].to_numpy(),
        iso_mask_gate=iso_mask[gate],
        s_c1_dev=scores_df.loc[dev, "s_c1"].to_numpy(),
        s_c1_gate=scores_df.loc[gate, "s_c1"].to_numpy(),
        s_c3a_dev=scores_df.loc[dev, "s_c3a"].to_numpy(),
        s_c3a_gate=scores_df.loc[gate, "s_c3a"].to_numpy(),
        s_c1_rshuf_gate=scores_df.loc[gate, "s_c1_rshuf"].to_numpy(),
        s_c3a_shuf_gate=scores_df.loc[gate, "s_c3a_shuf"].to_numpy(),
        ku_hL_cka_dev=scores_df.loc[dev, "ku_hL_cka"].to_numpy(),
        ku_hL_cka_gate=scores_df.loc[gate, "ku_hL_cka"].to_numpy(),
        j_eq_i_dev=scores_df.loc[dev, "ku_hl_cka"].to_numpy(),
        j_eq_i_gate=scores_df.loc[gate, "ku_hl_cka"].to_numpy(),
        h_space_dev=scores_df.loc[dev, "h_space_cos"].to_numpy(),
        h_space_gate=scores_df.loc[gate, "h_space_cos"].to_numpy(),
        scalar_stack_dev=z_dev,
        scalar_stack_gate=z_gate,
        vjp_rel_err_fp32=float(b_metrics["max_vjp_rel_err_fp32"]),
        vjp_rel_err_bf16=float(b_metrics["max_vjp_rel_err_bf16"]),
        cross_family_j_cka=float(b_metrics["cross_family_j_cka_l87"]),
    )

    # Also log full baseline leaderboard on frozen 400-doc gate fold AND iso-PPL slice!
    y_g = scores_df.loc[gate, "label"].to_numpy()
    y_iso = scores_df.loc[iso_mask, "label"].to_numpy()
    leaderboard = {}
    for col in [
        "s_c1", "s_c1_whitened", "s_c1_unproj", "s_c1_single_tok", "s_c1_rshuf", "s_c3b_local_gram",
        "s_c3a", "s_c3a_vs_hL", "ks_cka", "ku_hl_cka", "ku_hL_cka", "ks_shuf_cka",
        "h_space_cos", "qwen_j_norm_perp", "olmo_j_norm_perp",
        "qwen_neg_nll", "olmo_neg_nll", "qwen_binoculars", "olmo_binoculars",
        "qwen_fast_detectgpt", "olmo_fast_detectgpt", "qwen_diveye", "olmo_diveye",
        "qwen_lapd", "olmo_lapd", "qwen_irm", "olmo_irm", "qwen_lastde", "olmo_lastde",
        "qwen_local_entropy_fluct", "olmo_local_entropy_fluct", "qwen_phd", "olmo_phd",
    ]:
        sd = scores_df.loc[dev, col].to_numpy()
        sg = scores_df.loc[gate, col].to_numpy()
        si = scores_df.loc[iso_mask, col].to_numpy()
        # Freeze orientation on dev fold
        auc_d = compute_auroc(scores_df.loc[dev, "label"].to_numpy(), sd)
        sgn = 1 if (not np.isfinite(auc_d) or auc_d >= 0.5) else -1
        auc_g = compute_auroc(y_g, sgn * sg)
        tpr_g, _ = compute_tpr_at_fpr(y_g, sgn * sg, 0.01)
        auc_i = compute_auroc(y_iso, sgn * si)
        leaderboard[col] = {
            "dev_sign": int(sgn),
            "gate_auroc": float(auc_g),
            "gate_tpr_1pct": float(tpr_g),
            "iso_esl_vs_ai_auroc": float(auc_i),
        }

    full_verdict = {
        "gpu": GPU_NAME,
        "dtype": str(MODEL_DTYPE),
        "alignment": b_metrics.get("alignment", {}),
        "verdict": verdict,
        "iso_ppl_matching": iso_meta,
        "gate_leaderboard": leaderboard,
        "elapsed_seconds": round(time.monotonic() - T0, 2),
    }
    (OUT_DIR / "stage0_kill_gate_verdict.json").write_text(json.dumps(full_verdict, indent=2) + "\n", encoding="utf-8")

    write_sha256_manifest(
        [OUT_DIR / "stage0_scores_600.parquet", OUT_DIR / "stage0_kill_gate_verdict.json"],
        OUT_DIR / "stage0_burst_c_manifest.json",
        extra_meta={"stage": "stage0_burst_c", "decision": verdict["decision"]},
    )
    log(f"DONE! STAGE-0 DECISION = {verdict['decision']}")
    log(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
