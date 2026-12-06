"""Stage-0 Fast 600-Doc Kill-Gate Scoring Burst (Loads Pre-Extracted Atomic J_ell Checkpoints):
Zero J_ell recomputation! Loads `j_olmo2_1b_l87.pt`, `j_smollm2_1p7b_l87.pt`, `j_qwen25_3b_l87.pt`,
fits all 3 cross-family Procrustes maps (orthogonal default eta=1.0, whitened eta>=0.1, shuffled,
static H-space), scores ALL 600 Stage-0 pilot documents across all 3 families + byte-exact Instruct
twins in native fp16 (T4) / bf16 (A100/H100/G4/L4), and evaluates the Hardened P1-5 Stage-0 Kill-Gate!

Runtime: ~12-16 min on Tesla T4 (~3 min on A100/L4), strictly <= 25 min!
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import sys
import time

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
DIR_J = REMOTE_ROOT / "atomic_j"
OUT_DIR = REMOTE_ROOT / "outputs" / "stage0_gate3"
CACHE_DIR = Path(os.environ.get("HF_CACHE_DIR", str(REMOTE_ROOT / ".hf_cache")))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CC_MAJOR = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
MODEL_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and CC_MAJOR >= 8) else torch.float16
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
MAX_LEN = 512
SEED = 20261204

ALL_FAMILIES = (
    ("qwen25_3b", "qwen25_3b_inst", "q3b", "j_qwen25_3b_l87"),
    ("olmo2_1b", "olmo2_1b_inst", "olmo1b", "j_olmo2_1b_l87"),
    ("smollm2_1p7b", "smollm2_1p7b_inst", "smol", "j_smollm2_1p7b_l87"),
)


def log(msg: str) -> None:
    print(f"[og_gate3 +{time.monotonic() - T0:6.1f}s] {msg}", flush=True)


def _cosine_kernel_rows(mat: torch.Tensor) -> np.ndarray:
    m = mat.to(torch.float64)
    m = m - m.mean(dim=0, keepdim=True)
    m = m / torch.clamp(m.norm(dim=-1, keepdim=True), min=1e-12)
    return (m @ m.T).cpu().numpy()


def build_iso_ppl_mask(df: pd.DataFrame, col_a: str, col_b: str) -> tuple[np.ndarray, dict]:
    gate = df["split"] == "gate"
    esl_idx = df.index[gate & (df["label"] == 0) & (df["pilot_stratum"] == "esl_human")].tolist()
    ai_idx = df.index[gate & (df["label"] == 1)].tolist()
    a_h = np.log(np.clip(df.loc[esl_idx, col_a].to_numpy(dtype=np.float64), 1e-3, 1e6))
    b_h = np.log(np.clip(df.loc[esl_idx, col_b].to_numpy(dtype=np.float64), 1e-3, 1e6))
    a_m = np.log(np.clip(df.loc[ai_idx, col_a].to_numpy(dtype=np.float64), 1e-3, 1e6))
    b_m = np.log(np.clip(df.loc[ai_idx, col_b].to_numpy(dtype=np.float64), 1e-3, 1e6))
    cands = []
    for i, hi in enumerate(esl_idx):
        if not (np.isfinite(a_h[i]) and np.isfinite(b_h[i])):
            continue
        for j, mi in enumerate(ai_idx):
            if not (np.isfinite(a_m[j]) and np.isfinite(b_m[j])):
                continue
            d_a = abs(float(df.loc[hi, col_a] - df.loc[mi, col_a]))
            d_b = abs(float(df.loc[hi, col_b] - df.loc[mi, col_b]))
            cands.append((abs(a_h[i] - a_m[j]) + abs(b_h[i] - b_m[j]), d_a, d_b, hi, mi))
    cands.sort(key=lambda x: x[0])
    used_h, used_m, pairs, da_l, db_l = set(), set(), [], [], []
    for _, d_a, d_b, hi, mi in cands:
        if hi in used_h or mi in used_m:
            continue
        used_h.add(hi)
        used_m.add(mi)
        pairs.append((hi, mi))
        da_l.append(d_a)
        db_l.append(d_b)
        if len(pairs) >= min(65, len(esl_idx)):
            break
    iso = np.zeros(len(df), dtype=bool)
    for hi, mi in pairs:
        iso[hi] = True
        iso[mi] = True
    return iso, {
        "n_pairs": len(pairs),
        "median_abs_dppl_a": float(np.median(da_l)) if da_l else float("nan"),
        "median_abs_dppl_b": float(np.median(db_l)) if db_l else float("nan"),
    }


def main() -> None:
    register_orthogauge_attention()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    log(f"GPU={GPU_NAME} (cc={CC_MAJOR}) | dtype={MODEL_DTYPE}")

    pilot_df = pd.read_parquet(DIR_A / "stage0_pilot_600.parquet").reset_index(drop=True)
    assert_group_disjoint_splits(pilot_df, split_col="split", group_col="group_id")
    texts = pilot_df["text"].tolist()

    # Load all available atomic J_ell checkpoints
    avail = []
    j_ckpts = {}
    j_meta = {}
    for bk, ik, sh, tag in ALL_FAMILIES:
        p = DIR_J / f"{tag}.pt"
        mp = DIR_J / f"{tag}_metrics.json"
        if p.is_file() and mp.is_file():
            avail.append((bk, ik, sh, tag))
            j_ckpts[bk] = torch.load(p, map_location="cpu", weights_only=False)
            j_meta[bk] = json.loads(mp.read_text(encoding="utf-8"))
    if len(avail) < 2:
        raise RuntimeError(f"Need >= 2 atomic J_ell checkpoints in {DIR_J}, found {len(avail)}")
    log(f"Loaded {len(avail)} atomic J_ell checkpoints: {[a[0] for a in avail]}")

    pairs = []
    for i in range(len(avail)):
        for j in range(i + 1, len(avail)):
            pairs.append((avail[i][0], avail[j][0]))
    short_map = {bk: sh for bk, _, sh, _ in avail}

    # Pre-tokenize & compute exact synchronized character spans for all pairs
    toks = {
        bk: AutoTokenizer.from_pretrained(MODEL_REGISTRY[bk].repo_id, revision=MODEL_REGISTRY[bk].revision, use_fast=True, cache_dir=str(CACHE_DIR))
        for bk, _, _, _ in avail
    }
    ids_by_fam = {bk: [] for bk, _, _, _ in avail}
    offs_by_fam = {bk: [] for bk, _, _, _ in avail}
    for txt in texts:
        for bk, _, _, _ in avail:
            ids, offs = tokenize_with_offsets(toks[bk], txt, max_length=MAX_LEN)
            ids_by_fam[bk].append(ids)
            offs_by_fam[bk].append(offs)

    pair_spans_for_fam = {bk: {} for bk, _, _, _ in avail}
    st_masks = {}
    for fa, fb in pairs:
        sa_l, sb_l, st_l = [], [], []
        for i in range(len(texts)):
            sp = build_synchronized_spans(offs_by_fam[fa][i], offs_by_fam[fb][i])
            sa_l.append([s.tokens_a for s in sp])
            sb_l.append([s.tokens_b for s in sp])
            st_l.append([s.k_a == 1 and s.k_b == 1 for s in sp])
        pair_spans_for_fam[fa][fb] = sa_l
        pair_spans_for_fam[fb][fa] = sb_l
        st_masks[(fa, fb)] = st_l

    # Score all 600 pilot docs per family with disk-chunked tensor offloading (peak CPU RAM < 1.8 GB on 12.7 GB T4!)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    colocate_inst = vram_gb >= 22.0
    chunk_size = 100
    chunk_root = Path(os.environ.get("ORTHOGAUGE_CHUNK_DIR", str(REMOTE_ROOT / ".tmp_og_chunks")))
    if chunk_root.exists():
        shutil.rmtree(chunk_root)
    chunk_root.mkdir(parents=True, exist_ok=True)
    n_chunks = (len(texts) + chunk_size - 1) // chunk_size

    fam_out = {}
    for bk, ik, sh, _ in avail:
        spec = MODEL_REGISTRY[bk]
        layer_idx = int(j_ckpts[bk]["layer_idx"])
        j_ell_dev = j_ckpts[bk]["J_ell"].to(device=DEVICE, dtype=torch.float32)

        log(f"=== Scoring {len(texts)} docs for {bk} + {ik} (layer {layer_idx}/{spec.num_layers}, {MODEL_DTYPE}, colocate={colocate_inst}, chunk={chunk_size}) ===")
        model, _, _ = load_observer_model(bk, device=DEVICE, attn_implementation=ORTHOGAUGE_ATTN_NAME, cache_dir=str(CACHE_DIR), dtype_override=MODEL_DTYPE)
        inst_model = None
        if colocate_inst:
            inst_model, _, _ = load_observer_model(ik, device=DEVICE, attn_implementation="sdpa", cache_dir=str(CACHE_DIR), dtype_override=MODEL_DTYPE)
        w_u = get_lm_head_weight(model).detach()
        norm_w = get_final_norm(model).weight.detach()
        u_fn = lambda tids: compute_effective_readout_vectors(w_u, norm_w, norm_type=spec.norm_type, token_ids=tids)

        partners = list(pair_spans_for_fam[bk].keys())
        single_m, dual_m = [], []

        t_f = time.monotonic()
        for c_idx in range(n_chunks):
            i_start = c_idx * chunk_size
            i_end = min(len(texts), i_start + chunk_size)
            he_c, hL_c = [], []
            gp_c = {p: [] for p in partners}
            gu_c = {p: [] for p in partners}
            hb_c = {p: [] for p in partners}

            log(f"  {bk}: docs {i_start}..{i_end - 1}/{len(texts)} (+{time.monotonic() - t_f:.1f}s)")
            for i in range(i_start, i_end):
                inp = torch.tensor(ids_by_fam[bk][i], dtype=torch.long, device=DEVICE).unsqueeze(0)
                h_ell_doc, h_L_doc = None, None
                jn_vals = []
                for partner in partners:
                    doc_sp = pair_spans_for_fam[bk][partner][i]
                    if len(doc_sp) >= 2:
                        need_h = h_ell_doc is None
                        g_span, h_ell, h_L = compute_span_pullbacks_single_pass(
                            model, inp, doc_sp, u_fn, layer_idx, return_hidden_states=need_h
                        )
                        if need_h:
                            h_ell_doc, h_L_doc = h_ell, h_L
                        g_perp = strip_static_span_subspace_batch(g_span, inp[0], doc_sp, u_fn, j_ell_dev)
                        b_pos = torch.tensor([sp[0] - 1 for sp in doc_sp], dtype=torch.long, device=DEVICE)
                        h_bnd = h_ell_doc[b_pos]
                        jn_vals.append(float(g_perp.float().norm(dim=-1).mean().item()))
                        gp_c[partner].append(g_perp.to(torch.float16).cpu())
                        gu_c[partner].append(g_span.to(torch.float16).cpu())
                        hb_c[partner].append(h_bnd.to(torch.float16).cpu())
                    else:
                        gp_c[partner].append(torch.empty((0, spec.d_model), dtype=torch.float16))
                        gu_c[partner].append(torch.empty((0, spec.d_model), dtype=torch.float16))
                        hb_c[partner].append(torch.empty((0, spec.d_model), dtype=torch.float16))

                if h_ell_doc is None or h_L_doc is None:
                    cap_e, cap_L = [], []
                    h1 = get_decoder_layers(model)[layer_idx].register_forward_hook(lambda _m, _i, o: cap_e.append(o[0] if isinstance(o, tuple) else o))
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
                    sm["j_norm_perp"] = float(np.mean(jn_vals)) if jn_vals else float("nan")
                    sm["n_tokens"] = len(ids_by_fam[bk][i])
                    single_m.append(sm)
                    if colocate_inst and inst_model is not None:
                        logits_i = inst_model(input_ids=inp, use_cache=False).logits
                        dual_m.append(score_dual_base_instruct_baselines(logits_b, logits_i, inp))

            # Flush chunk to local disk immediately to keep CPU RAM < 1.5 GB!
            torch.save({"he": he_c, "hL": hL_c, "gp": gp_c, "gu": gu_c, "hb": hb_c}, chunk_root / f"{bk}_c{c_idx}.pt")
            del he_c, hL_c, gp_c, gu_c, hb_c
            gc.collect()

        final_norm_cpu = get_final_norm(model).to("cpu") if not colocate_inst else None
        lm_head_cpu = model.lm_head.to("cpu") if not colocate_inst else None
        del model, w_u, norm_w, j_ell_dev
        if inst_model is not None:
            del inst_model
        gc.collect()
        torch.cuda.empty_cache()

        if not colocate_inst:
            log(f"  {bk}: loading {ik} sequentially for exact Binoculars/LAPD/IRM...")
            inst_model, _, _ = load_observer_model(ik, device=DEVICE, attn_implementation="sdpa", cache_dir=str(CACHE_DIR), dtype_override=MODEL_DTYPE)
            log(f"  {bk}: loaded {ik}; scoring {len(texts)} docs across {n_chunks} chunks...")
            final_norm_dev = final_norm_cpu.to(device=DEVICE, dtype=MODEL_DTYPE)
            lm_head_dev = lm_head_cpu.to(device=DEVICE, dtype=MODEL_DTYPE)
            for c_idx in range(n_chunks):
                i_start = c_idx * chunk_size
                hL_c = torch.load(chunk_root / f"{bk}_c{c_idx}.pt", map_location="cpu", weights_only=False)["hL"]
                for off, hL_cpu in enumerate(hL_c):
                    i = i_start + off
                    inp = torch.tensor(ids_by_fam[bk][i], dtype=torch.long, device=DEVICE).unsqueeze(0)
                    hL_i = hL_cpu.to(device=DEVICE, dtype=MODEL_DTYPE).unsqueeze(0)
                    with torch.inference_mode():
                        logits_b = lm_head_dev(final_norm_dev(hL_i))
                        logits_i = inst_model(input_ids=inp, use_cache=False).logits
                        dual_m.append(score_dual_base_instruct_baselines(logits_b, logits_i, inp))
                del hL_c
                gc.collect()
            del inst_model, final_norm_dev, lm_head_dev, final_norm_cpu, lm_head_cpu
            gc.collect()
            torch.cuda.empty_cache()

        log(f"  {bk}: finished {len(texts)} docs in {time.monotonic() - t_f:.1f}s")
        fam_out[bk] = {"single": single_m, "dual": dual_m}

    # Assemble scalar baselines & evaluate ALL cross-family pairs!
    base_df = pilot_df.copy()
    for bk, _, sh, _ in avail:
        base_df = pd.concat(
            [
                base_df,
                pd.DataFrame([{f"{sh}_{k}": v for k, v in r.items()} for r in fam_out[bk]["single"]]),
                pd.DataFrame([{f"{sh}_{k}": v for k, v in r.items()} for r in fam_out[bk]["dual"]]),
            ],
            axis=1,
        )

    dev = (base_df["split"] == "dev").to_numpy()
    gate = (base_df["split"] == "gate").to_numpy()
    y_dev, y_gate = base_df.loc[dev, "label"].to_numpy(), base_df.loc[gate, "label"].to_numpy()
    shuf_perm = np.random.default_rng(SEED).permutation(j_ckpts[avail[0][0]]["V_probes"].shape[0])

    alignment_metrics = {}
    pair_verdicts = {}
    vjp_reports = {bk: j_meta[bk]["vjp_verification"] for bk, _, _, _ in avail}

    for fa, fb in pairs:
        ca, cb = j_ckpts[fa], j_ckpts[fb]
        sa, sb = short_map[fa], short_map[fb]
        ptag = f"{sa}_{sb}"
        pre_p = DIR_J / f"precomputed_{ptag}.pt"
        if pre_p.is_file():
            pre = torch.load(pre_p, map_location="cpu", weights_only=False)
            al = pre["alignment"]
            cka_j, cka_u, cka_h = float(al["cka_j"]), float(al["cka_u"]), float(al["cka_h"])
            ev_orth, best_eta, ev_w = al["orth_val"], float(al["whitened_best_eta"]), al["whitened_val"]
            ev_shuf, ev_h = al["shuffled_val"], al["h_space_val"]
            ow = pre["orth_w"].to(torch.float32)
            sw = pre["shuf_w"].to(torch.float32)
            hw = pre["h_w"].to(torch.float32)
            pm_orth = ProcrustesMap(ow, ow.T, 1.0, "orthogonal")
            pm_shuf = ProcrustesMap(sw, sw.T, 1.0, "shuffled")
            pm_h = ProcrustesMap(hw, hw.T, 1.0, "orthogonal")
            if pre.get("whitened_w_ab") is not None:
                pm_w = ProcrustesMap(pre["whitened_w_ab"].to(torch.float32), pre["whitened_w_ba"].to(torch.float32), best_eta, "whitened")
            else:
                pm_w = pm_orth
            alignment_metrics[ptag] = al
        else:
            cka_j = debiased_cka(_cosine_kernel_rows(ca["V_val"]), _cosine_kernel_rows(cb["V_val"]))
            cka_u = debiased_cka(_cosine_kernel_rows(ca["U_val"]), _cosine_kernel_rows(cb["U_val"]))
            cka_h = debiased_cka(_cosine_kernel_rows(ca["H_val"]), _cosine_kernel_rows(cb["H_val"]))

            pm_orth = fit_procrustes_map(ca["V_anchors"], cb["V_anchors"], eta=1.0)
            ev_orth = evaluate_procrustes_transfer_cosine(pm_orth, ca["V_val"], cb["V_val"])
            best_eta, pm_w, ev_w = 1.0, pm_orth, ev_orth
            for eta in (0.1, 0.2, 0.35, 0.5, 0.75):
                pm = fit_procrustes_map(ca["V_anchors"], cb["V_anchors"], eta=eta, eta_floor=0.1)
                ev = evaluate_procrustes_transfer_cosine(pm, ca["V_val"], cb["V_val"])
                if ev["cos_sym"] > ev_w["cos_sym"]:
                    best_eta, pm_w, ev_w = eta, pm, ev
            pm_shuf = fit_procrustes_map(ca["V_anchors"], cb["V_anchors"], eta=1.0, shuffle_seed=SEED)
            ev_shuf = evaluate_procrustes_transfer_cosine(pm_shuf, ca["V_val"], cb["V_val"])
            pm_h = fit_procrustes_map(ca["H_anchors"], cb["H_anchors"], eta=1.0)
            ev_h = evaluate_procrustes_transfer_cosine(pm_h, ca["H_val"], cb["H_val"])
            alignment_metrics[ptag] = {
                "pair": f"{fa} <-> {fb}",
                "cka_j": float(cka_j), "cka_u": float(cka_u), "cka_h": float(cka_h),
                "orth_val": ev_orth, "whitened_best_eta": float(best_eta), "whitened_val": ev_w,
                "shuffled_val": ev_shuf, "h_space_val": ev_h,
            }
        log(f"Alignment {ptag}: CKA_J={cka_j:.4f} (U={cka_u:.4f}, H={cka_h:.4f}) | Orth={ev_orth['cos_sym']:.4f} | White(eta={best_eta})={ev_w['cos_sym']:.4f}")

        va, vb = ca["V_probes"].to(DEVICE), cb["V_probes"].to(DEVICE)
        ua, ub = ca["U_probes"].to(DEVICE), cb["U_probes"].to(DEVICE)

        p_rows = []
        for c_idx in range(n_chunks):
            i_start = c_idx * chunk_size
            chk_a = torch.load(chunk_root / f"{fa}_c{c_idx}.pt", map_location="cpu", weights_only=False)
            chk_b = torch.load(chunk_root / f"{fb}_c{c_idx}.pt", map_location="cpu", weights_only=False)
            for off in range(len(chk_a["he"])):
                i = i_start + off
                gpa, gpb = chk_a["gp"][fb][off].to(DEVICE), chk_b["gp"][fa][off].to(DEVICE)
                gua, gub = chk_a["gu"][fb][off].to(DEVICE), chk_b["gu"][fa][off].to(DEVICE)
                hba, hbb = chk_a["hb"][fb][off].to(DEVICE), chk_b["hb"][fa][off].to(DEVICE)
                hea, heb = chk_a["he"][off].to(DEVICE), chk_b["he"][off].to(DEVICE)
                hLa, hLb = chk_a["hL"][off].to(DEVICE), chk_b["hL"][off].to(DEVICE)

                ks = score_doc_ks_suite(v_a=va, v_b=vb, u_a=ua, u_b=ub, h_ell_a=hea, h_ell_b=heb, h_L_a=hLa, h_L_b=hLb, beta=0.05, deflate_top1_pc=True, shuffle_perm=shuf_perm)
                c1 = score_procrustes_delta_j(gpa, gpb, pm_orth)
                c1_w = score_procrustes_delta_j(gpa, gpb, pm_w)
                c1_s = score_procrustes_delta_j(gpa, gpb, pm_shuf)
                c1_u = score_procrustes_delta_j(gua, gub, pm_orth)
                hs = score_procrustes_delta_j(hba, hbb, pm_h)
                stm = torch.tensor(st_masks[(fa, fb)][i], dtype=torch.bool, device=DEVICE)
                c1_st = score_procrustes_delta_j(gpa[stm], gpb[stm], pm_orth)["s_c1"] if (gpa.shape[0] == len(stm) and int(stm.sum().item()) >= 2) else float("nan")
                p_rows.append({**ks, "s_c1": c1["s_c1"], "s_c1_whitened": c1_w["s_c1"], "s_c1_rshuf": c1_s["s_c1"], "s_c1_unproj": c1_u["s_c1"], "s_c1_single_tok": c1_st, "h_space_cos": hs["s_c1"], "s_c3b_local_gram": score_local_gram_cka(gpa, gpb), "n_valid_spans": c1["n_valid_spans"]})
            del chk_a, chk_b
            gc.collect()
            log(f"  Pairwise {ptag}: chunk {c_idx + 1}/{n_chunks} complete ({len(p_rows)}/{len(texts)} docs)")

        pdf = pd.DataFrame(p_rows)
        for c in pdf.columns:
            base_df[f"{ptag}__{c}"] = pdf[c].to_numpy()

        iso_mask, iso_meta = build_iso_ppl_mask(base_df, f"{sa}_ppl", f"{sb}_ppl")
        base_df[f"{ptag}__is_iso_ppl"] = iso_mask
        scalar_cols = [
            f"{sa}_neg_nll", f"{sb}_neg_nll", f"{sa}_binoculars", f"{sb}_binoculars",
            f"{sa}_fast_detectgpt", f"{sb}_fast_detectgpt", f"{sa}_diveye", f"{sb}_diveye",
            f"{sa}_lapd", f"{sb}_lapd",
        ]
        verdict = evaluate_stage0_kill_gate(
            y_dev=y_dev, y_gate=y_gate, iso_mask_gate=iso_mask[gate],
            s_c1_dev=pdf.loc[dev, "s_c1"].to_numpy(), s_c1_gate=pdf.loc[gate, "s_c1"].to_numpy(),
            s_c3a_dev=pdf.loc[dev, "s_c3a"].to_numpy(), s_c3a_gate=pdf.loc[gate, "s_c3a"].to_numpy(),
            s_c1_rshuf_gate=pdf.loc[gate, "s_c1_rshuf"].to_numpy(),
            s_c3a_shuf_gate=pdf.loc[gate, "s_c3a_shuf"].to_numpy(),
            ku_hL_cka_dev=pdf.loc[dev, "ku_hL_cka"].to_numpy(), ku_hL_cka_gate=pdf.loc[gate, "ku_hL_cka"].to_numpy(),
            j_eq_i_dev=pdf.loc[dev, "ku_hl_cka"].to_numpy(), j_eq_i_gate=pdf.loc[gate, "ku_hl_cka"].to_numpy(),
            h_space_dev=pdf.loc[dev, "h_space_cos"].to_numpy(), h_space_gate=pdf.loc[gate, "h_space_cos"].to_numpy(),
            scalar_stack_dev=base_df.loc[dev, scalar_cols].to_numpy(dtype=np.float64),
            scalar_stack_gate=base_df.loc[gate, scalar_cols].to_numpy(dtype=np.float64),
            vjp_rel_err_fp32=float(max(v["fp32_max_rel_err"] for v in vjp_reports.values())),
            vjp_rel_err_bf16=float(max(v["low_prec_max_rel_err"] for v in vjp_reports.values())),
            cross_family_j_cka=float(cka_j),
        )
        pair_verdicts[ptag] = {"pair": f"{fa} <-> {fb}", "iso_ppl_matching": iso_meta, "verdict": verdict}
        log(
            f"=== VERDICT {ptag}: {verdict['decision']} | "
            f"T1(S_C3a)={verdict['tier1_S_C3a']['gate_auroc']:.4f} (iso_r={verdict['tier1_S_C3a']['iso_resid_auroc']:.4f}, p={verdict['tier1_S_C3a']['iso_lrt_p']:.3g}) | "
            f"T2(S_C1)={verdict['tier2_S_C1']['gate_auroc']:.4f} (iso_r={verdict['tier2_S_C1']['iso_resid_auroc']:.4f}, p={verdict['tier2_S_C1']['iso_lrt_p']:.3g}) ==="
        )

    scores_p = OUT_DIR / "stage0_3family_scores_600.parquet"
    verdicts_p = OUT_DIR / "stage0_3family_verdicts.json"
    base_df.to_parquet(scores_p, index=False)
    summary = {
        "gpu": GPU_NAME,
        "dtype": str(MODEL_DTYPE),
        "families": [a[0] for a in avail],
        "j_extraction_meta": j_meta,
        "vjp_verification": vjp_reports,
        "alignment": alignment_metrics,
        "pairs": pair_verdicts,
        "elapsed_seconds": round(time.monotonic() - T0, 2),
    }
    verdicts_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_sha256_manifest([scores_p, verdicts_p], OUT_DIR / "stage0_gate3_manifest.json", extra_meta={"stage": "stage0_gate3"})
    shutil.rmtree(chunk_root, ignore_errors=True)
    log(f"ALL DONE in {summary['elapsed_seconds']}s!")


if __name__ == "__main__":
    main()
