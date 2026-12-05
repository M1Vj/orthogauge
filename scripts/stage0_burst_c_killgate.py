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
from pathlib import Path
import sys
import time

REMOTE_ROOT = Path("/content/orthogauge")
SRC_DIR = REMOTE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import torch

from orthogauge.attention_hook import ORTHOGAUGE_ATTN_NAME, register_orthogauge_attention
from orthogauge.baselines import (
    estimate_phd_intrinsic_dim,
    extract_token_stats_from_logits,
    score_dual_base_instruct_baselines,
    score_single_model_baselines,
)
from orthogauge.data import assert_group_disjoint_splits, write_sha256_manifest
from orthogauge.jacobian import compute_span_pullbacks_single_pass, strip_static_span_subspace_batch
from orthogauge.kernels import score_doc_ks_suite
from orthogauge.models import (
    MODEL_REGISTRY,
    compute_effective_readout_vectors,
    get_final_norm,
    get_lm_head_weight,
    load_observer_model,
)
from orthogauge.procrustes import ProcrustesMap, score_local_gram_cka, score_procrustes_delta_j
from orthogauge.spans import build_synchronized_spans, tokenize_with_offsets
from orthogauge.stats import compute_auroc, compute_tpr_at_fpr, evaluate_stage0_kill_gate


T0 = time.monotonic()
DIR_A = REMOTE_ROOT / "stage0_a"
DIR_B = REMOTE_ROOT / "stage0_b"
OUT_DIR = REMOTE_ROOT / "outputs" / "stage0_c"
CACHE_DIR = Path("/content/hf_cache")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LEN = 512


def log(msg: str) -> None:
    print(f"[stage0_c +{time.monotonic() - T0:6.1f}s] {msg}", flush=True)


def run_family_pass(
    base_key: str,
    inst_key: str,
    texts: list[str],
    spans_per_doc: list[list[tuple[int, ...]]],
    input_ids_per_doc: list[list[int]],
    jlens_ckpt: dict,
) -> dict:
    """Run base (Theorem 2 single-pass + logits + h_ell + h_L) then instruct (logits only)."""
    spec = MODEL_REGISTRY[base_key]
    layer_idx = spec.layer_87
    j_ell = jlens_ckpt["J_ell"].to(device=DEVICE, dtype=torch.float32)

    log(f"Loading BASE {spec.repo_id} on {DEVICE}...")
    model, _, _ = load_observer_model(
        base_key, device=DEVICE, attn_implementation=ORTHOGAUGE_ATTN_NAME, cache_dir=str(CACHE_DIR)
    )
    w_u = get_lm_head_weight(model).detach()
    norm_w = get_final_norm(model).weight.detach()
    u_fn = lambda tids: compute_effective_readout_vectors(w_u, norm_w, norm_type=spec.norm_type, token_ids=tids)

    n_docs = len(texts)
    single_metrics = []
    # Store compact float16 tensors per doc on CPU for pairwise stage
    g_perp_list = []
    g_unproj_list = []
    h_boundary_list = []
    h_ell_list = []
    h_L_list = []
    base_logits_cache_stats = []  # store only needed scalars; recompute dual inside inst pass!

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    colocate_inst = vram_gb >= 60.0
    inst_model = None
    if colocate_inst:
        log(f"VRAM={vram_gb:.1f}GB >= 60GB: loading INSTRUCT {MODEL_REGISTRY[inst_key].repo_id} alongside BASE...")
        inst_model, _, _ = load_observer_model(
            inst_key, device=DEVICE, attn_implementation="sdpa", cache_dir=str(CACHE_DIR)
        )
    else:
        log(f"VRAM={vram_gb:.1f}GB < 60GB: running sequential BASE then INSTRUCT pass (14 GB peak VRAM)...")

    dual_metrics = []
    cached_base_hL_normed = [] if not colocate_inst else None
    for i in range(n_docs):
        if i % 100 == 0:
            log(f"  {base_key}: scoring doc {i}/{n_docs}...")
        ids_list = input_ids_per_doc[i]
        doc_spans = spans_per_doc[i]
        inp = torch.tensor(ids_list, dtype=torch.long, device=DEVICE).unsqueeze(0)

        # 1. Theorem 2 single-pass pullback + capture h_ell, h_L
        if len(doc_spans) >= 2:
            g_span, h_ell, h_L = compute_span_pullbacks_single_pass(
                model, inp, doc_spans, u_fn, layer_idx, return_hidden_states=True
            )
            g_perp = strip_static_span_subspace_batch(g_span, inp[0], doc_spans, u_fn, j_ell)
            b_pos = torch.tensor([sp[0] - 1 for sp in doc_spans], dtype=torch.long, device=DEVICE)
            h_bnd = h_ell[b_pos]
            j_norm = float(g_perp.float().norm(dim=-1).mean().item())
            j_raw_norm = float(g_span.float().norm(dim=-1).mean().item())
            g_perp_list.append(g_perp.to(torch.float16).cpu())
            g_unproj_list.append(g_span.to(torch.float16).cpu())
            h_boundary_list.append(h_bnd.to(torch.float16).cpu())
        else:
            with torch.inference_mode():
                out_b = model(input_ids=inp, output_hidden_states=True, use_cache=False)
                h_ell = out_b.hidden_states[layer_idx + 1][0]
                h_L = out_b.hidden_states[-1][0]
            j_norm, j_raw_norm = float("nan"), float("nan")
            g_perp_list.append(torch.empty((0, spec.d_model), dtype=torch.float16))
            g_unproj_list.append(torch.empty((0, spec.d_model), dtype=torch.float16))
            h_boundary_list.append(torch.empty((0, spec.d_model), dtype=torch.float16))

        h_ell_list.append(h_ell.to(torch.float16).cpu())
        h_L_list.append(h_L.to(torch.float16).cpu())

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
            else:
                # Save only base log-probs & top-k / mean stats? Actually save base tok_lp & probs summary on CPU?
                # Better: store compact base nll & entropy; compute exact dual in inst pass via CPU-saved base hidden?
                # Wait: base lm_head weight + h_L is small; we can recompute logits_b? No, save base_tok_lp and run inst pass!
                cached_base_hL_normed.append(tok_stats["tok_lp"].clone())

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
            inst_key, device=DEVICE, attn_implementation="sdpa", cache_dir=str(CACHE_DIR)
        )
        # Recompute exact base logits on-the-fly from cached h_L using exact base final_norm + lm_head (~0.5 GB VRAM!)
        final_norm_dev = final_norm_cpu.to(device=DEVICE, dtype=torch.bfloat16)
        lm_head_dev = lm_head_cpu.to(device=DEVICE, dtype=torch.bfloat16)
        for i in range(n_docs):
            inp = torch.tensor(input_ids_per_doc[i], dtype=torch.long, device=DEVICE).unsqueeze(0)
            hL_i = h_L_list[i].to(device=DEVICE, dtype=torch.bfloat16).unsqueeze(0)
            with torch.inference_mode():
                logits_b = lm_head_dev(final_norm_dev(hL_i))
                logits_i = inst_model(input_ids=inp, use_cache=False).logits
                dual_metrics.append(score_dual_base_instruct_baselines(logits_b, logits_i, inp))
        del inst_model, final_norm_dev, lm_head_dev, final_norm_cpu, lm_head_cpu
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "single": single_metrics,
        "dual": dual_metrics,
        "g_perp": g_perp_list,
        "g_unproj": g_unproj_list,
        "h_bnd": h_boundary_list,
        "h_ell": h_ell_list,
        "h_L": h_L_list,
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
    pilot_df = pd.read_parquet(DIR_A / "stage0_pilot_600.parquet").reset_index(drop=True)
    assert_group_disjoint_splits(pilot_df, split_col="split", group_col="group_id")
    texts = pilot_df["text"].tolist()

    j_q = torch.load(DIR_B / "jlens_qwen25_7b_l87.pt", map_location="cpu", weights_only=False)
    j_o = torch.load(DIR_B / "jlens_olmo2_7b_l87.pt", map_location="cpu", weights_only=False)
    pmaps_raw = torch.load(DIR_B / "procrustes_qwen25_olmo2_l87.pt", map_location="cpu", weights_only=False)
    b_metrics = json.loads((DIR_B / "stage0_burst_b_metrics.json").read_text(encoding="utf-8"))

    # 1. Pre-tokenize & compute exact synchronized character spans across Qwen2.5-7B & OLMo-2-1124-7B
    log("Tokenizing 600 pilot docs & building synchronized character spans (max_length=512)...")
    from transformers import AutoTokenizer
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

    # 2. Run Qwen2.5-7B + Instruct, then OLMo-2-1124-7B + Instruct
    res_q = run_family_pass("qwen25_7b", "qwen25_7b_inst", texts, spans_q_all, ids_q_all, j_q)
    res_o = run_family_pass("olmo2_7b", "olmo2_7b_inst", texts, spans_o_all, ids_o_all, j_o)

    # 3. Pairwise Tier-1 & Tier-2 scoring + ALL P0-3 / P1-1 / P1-5 controls
    log("Computing pairwise Tier-1 (Doc-KS-Lift + K_{U,h_L}) & Tier-2 (Procrustes-DeltaJ + controls)...")
    pmap_orth = ProcrustesMap(pmaps_raw["orth"]["w_a_to_b"], pmaps_raw["orth"]["w_b_to_a"], 1.0, "orthogonal")
    pmap_white = ProcrustesMap(pmaps_raw["whitened"]["w_a_to_b"], pmaps_raw["whitened"]["w_b_to_a"], float(pmaps_raw["whitened"]["eta"]), "whitened")
    pmap_shuf = ProcrustesMap(pmaps_raw["shuffled"]["w_a_to_b"], pmaps_raw["shuffled"]["w_b_to_a"], 1.0, "shuffled")
    pmap_h = ProcrustesMap(pmaps_raw["h_space"]["w_a_to_b"], pmaps_raw["h_space"]["w_b_to_a"], 1.0, "orthogonal")

    v_q = j_q["V_probes"].to(DEVICE)
    v_o = j_o["V_probes"].to(DEVICE)
    u_q = j_q["U_probes"].to(DEVICE)
    u_o = j_o["U_probes"].to(DEVICE)
    rng = np.random.default_rng(20261204)
    shuf_perm = rng.permutation(v_q.shape[0])

    rows = []
    for i in range(len(texts)):
        if i % 100 == 0:
            log(f"  Pairwise scoring doc {i}/{len(texts)}...")
        gp_q = res_q["g_perp"][i].to(DEVICE)
        gp_o = res_o["g_perp"][i].to(DEVICE)
        gu_q = res_q["g_unproj"][i].to(DEVICE)
        gu_o = res_o["g_unproj"][i].to(DEVICE)
        hb_q = res_q["h_bnd"][i].to(DEVICE)
        hb_o = res_o["h_bnd"][i].to(DEVICE)
        he_q = res_q["h_ell"][i].to(DEVICE)
        he_o = res_o["h_ell"][i].to(DEVICE)
        hL_q = res_q["h_L"][i].to(DEVICE)
        hL_o = res_o["h_L"][i].to(DEVICE)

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
