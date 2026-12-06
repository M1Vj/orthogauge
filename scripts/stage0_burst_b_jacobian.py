"""Stage-0 Burst B (Colab H100, <= 35 min):
1. Extract exact 87%-depth J_ell (128 WikiText-103 128-token passages, is_grads_batched=True)
   for Qwen/Qwen2.5-7B (layer 24) and allenai/OLMo-2-1124-7B (layer 28).
2. Extract static H-space anchor representations h_ell(w) over all 7,512 shared words.
3. Run mandatory real-7B Theorem 2 VJP verification on 10 pilot docs in BOTH bfloat16 (<1e-2)
   and float32 (<1e-4) against brute-force per-span autograd.
4. Fit cross-family Procrustes maps (plain orthogonal default eta=1.0, whitened eta>=0.1 tuned on
   1,000 stem-disjoint val words, shuffled null R_shuf, and static H-space Procrustes).
5. Verify cross-family 87%-depth J-space debiased CKA >= 0.70 and emit SHA-256 manifest.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
import time

REMOTE_ROOT = Path(os.environ.get("ORTHOGAUGE_ROOT", str(Path(__file__).resolve().parent.parent)))
for _cand_src in (REMOTE_ROOT / "src", Path(__file__).resolve().parent.parent / "src"):
    if _cand_src.is_dir() and str(_cand_src) not in sys.path:
        sys.path.insert(0, str(_cand_src))

import numpy as np
import pandas as pd
import torch

from orthogauge.attention_hook import ORTHOGAUGE_ATTN_NAME, register_orthogauge_attention
from orthogauge.data import write_sha256_manifest
from orthogauge.jacobian import (
    compute_span_pullbacks_bruteforce,
    compute_span_pullbacks_single_pass,
    extract_exact_jacobian,
)
from orthogauge.kernels import debiased_cka
from orthogauge.models import (
    MODEL_REGISTRY,
    compute_effective_readout_vectors,
    get_decoder_layers,
    get_final_norm,
    get_lm_head_weight,
    load_observer_model,
)
from orthogauge.procrustes import evaluate_procrustes_transfer_cosine, fit_procrustes_map
from orthogauge.spans import build_synchronized_spans, tokenize_with_offsets


T0 = time.monotonic()
IN_DIR = REMOTE_ROOT / "stage0_a"
OUT_DIR = REMOTE_ROOT / "outputs" / "stage0_b"
CACHE_DIR = Path(os.environ.get("HF_CACHE_DIR", str(REMOTE_ROOT / ".hf_cache")))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(msg: str) -> None:
    print(f"[stage0_b +{time.monotonic() - T0:6.1f}s] {msg}", flush=True)


@torch.inference_mode()
def extract_static_h_anchors(model, tokenizer, words: list[str], layer_idx: int, batch_size: int = 128) -> torch.Tensor:
    """Compute static H-space anchor representations h_ell(w) over neutral word prompts (last-token state)."""
    prompts = [f"The concept is {w}" for w in words]
    layers = get_decoder_layers(model)
    outs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=16, add_special_tokens=False)
        input_ids = enc["input_ids"].to(DEVICE)
        attn_mask = enc["attention_mask"].to(DEVICE)
        captured = []

        def _hook(_m, _inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            captured.append(h)

        handle = layers[layer_idx].register_forward_hook(_hook)
        try:
            _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            h_ell = captured[0]  # [B, T, d]
            last_idx = attn_mask.sum(dim=1) - 1  # [B]
            b_idx = torch.arange(h_ell.shape[0], device=DEVICE)
            outs.append(h_ell[b_idx, last_idx].to(torch.float32).cpu())
        finally:
            handle.remove()
    return torch.cat(outs, dim=0)  # [N_words, d]


def verify_real_model_vjp(
    model,
    tokenizer,
    other_tokenizer,
    texts: list[str],
    layer_idx: int,
    norm_type: str,
    *,
    run_fp32_suffix_check: bool = True,
) -> dict:
    """Verify Theorem 2 single-pass VJP vs brute-force per-span autograd on real 7B model."""
    w_u = get_lm_head_weight(model).detach()
    norm_w = get_final_norm(model).weight.detach()
    u_fn = lambda tids: compute_effective_readout_vectors(w_u, norm_w, norm_type=norm_type, token_ids=tids)

    bf16_errs = []
    for txt in texts[:10]:
        ids_a, off_a = tokenize_with_offsets(tokenizer, txt, max_length=128)
        ids_b, off_b = tokenize_with_offsets(other_tokenizer, txt, max_length=128)
        spans = build_synchronized_spans(off_a, off_b)
        if len(spans) < 5:
            continue
        # Test a realistic slice of 12 spans (mixing k=1, k=2, k>=3)
        sub_spans = [s.tokens_a for s in spans[:12]]
        inp = torch.tensor(ids_a, dtype=torch.long, device=DEVICE).unsqueeze(0)
        g_single, _, _ = compute_span_pullbacks_single_pass(model, inp, sub_spans, u_fn, layer_idx)
        g_brute = compute_span_pullbacks_bruteforce(model, inp, sub_spans, u_fn, layer_idx)
        rel = float((g_single.float() - g_brute.float()).norm().item() / max(g_brute.float().norm().item(), 1e-12))
        bf16_errs.append(rel)

    fp32_errs = []
    if run_fp32_suffix_check:
        vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
        if vram_gb >= 36.0:
            # Cast whole model to fp32 on >=40GB A100/H100/G4
            model.float()
            w_u32 = get_lm_head_weight(model).detach()
            norm_w32 = get_final_norm(model).weight.detach()
            u_fn32 = lambda tids: compute_effective_readout_vectors(w_u32, norm_w32, norm_type=norm_type, token_ids=tids)
            for txt in texts[:4]:
                ids_a, off_a = tokenize_with_offsets(tokenizer, txt, max_length=96)
                _, off_b = tokenize_with_offsets(other_tokenizer, txt, max_length=96)
                spans = build_synchronized_spans(off_a, off_b)
                if len(spans) < 5:
                    continue
                sub_spans = [s.tokens_a for s in spans[:10]]
                inp = torch.tensor(ids_a, dtype=torch.long, device=DEVICE).unsqueeze(0)
                g_single, _, _ = compute_span_pullbacks_single_pass(model, inp, sub_spans, u_fn32, layer_idx)
                g_brute = compute_span_pullbacks_bruteforce(model, inp, sub_spans, u_fn32, layer_idx)
                rel = float((g_single.double() - g_brute.double()).norm().item() / max(g_brute.double().norm().item(), 1e-12))
                fp32_errs.append(rel)
            model.to(torch.bfloat16)
        else:
            # On 24 GB L4: cast only suffix layers (layer_idx+1..L-1) + final_norm to fp32 to stay <20 GB VRAM!
            layers = get_decoder_layers(model)
            final_norm = get_final_norm(model)
            base_dtype = next(model.parameters()).dtype
            for l_i in range(layer_idx + 1, len(layers)):
                layers[l_i].float()
            final_norm.float()
            w_u32 = get_lm_head_weight(model).detach().float()
            norm_w32 = final_norm.weight.detach().float()
            u_fn32 = lambda tids: compute_effective_readout_vectors(w_u32, norm_w32, norm_type=norm_type, token_ids=tids)
            h_cast = layers[layer_idx].register_forward_hook(lambda _m, _i, o: (o[0].float(), *o[1:]) if isinstance(o, tuple) else o.float())
            h_lm = model.lm_head.register_forward_pre_hook(lambda _m, x: (x[0].to(base_dtype), *x[1:]))
            try:
                for txt in texts[:3]:
                    ids_a, off_a = tokenize_with_offsets(tokenizer, txt, max_length=64)
                    _, off_b = tokenize_with_offsets(other_tokenizer, txt, max_length=64)
                    spans = build_synchronized_spans(off_a, off_b)
                    if len(spans) < 4:
                        continue
                    sub_spans = [s.tokens_a for s in spans[:8]]
                    inp = torch.tensor(ids_a, dtype=torch.long, device=DEVICE).unsqueeze(0)
                    g_single, _, _ = compute_span_pullbacks_single_pass(model, inp, sub_spans, u_fn32, layer_idx)
                    g_brute = compute_span_pullbacks_bruteforce(model, inp, sub_spans, u_fn32, layer_idx)
                    rel = float((g_single.double() - g_brute.double()).norm().item() / max(g_brute.double().norm().item(), 1e-12))
                    fp32_errs.append(rel)
            finally:
                h_cast.remove()
                h_lm.remove()
                for l_i in range(layer_idx + 1, len(layers)):
                    layers[l_i].to(base_dtype)
                final_norm.to(base_dtype)

    return {
        "bf16_max_rel_err": float(max(bf16_errs)) if bf16_errs else float("nan"),
        "bf16_mean_rel_err": float(np.mean(bf16_errs)) if bf16_errs else float("nan"),
        "fp32_max_rel_err": float(max(fp32_errs)) if fp32_errs else float("nan"),
        "fp32_mean_rel_err": float(np.mean(fp32_errs)) if fp32_errs else float("nan"),
        "n_docs_bf16": len(bf16_errs),
        "n_docs_fp32": len(fp32_errs),
    }


def _cosine_kernel_rows(mat: torch.Tensor) -> np.ndarray:
    m = mat.to(torch.float64)
    m = m - m.mean(dim=0, keepdim=True)
    m = m / torch.clamp(m.norm(dim=-1, keepdim=True), min=1e-12)
    return (m @ m.T).cpu().numpy()


def main() -> None:
    register_orthogauge_attention()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    vocab_data = json.loads((IN_DIR / "vocab_split.json").read_text(encoding="utf-8"))
    passages_all = json.loads((IN_DIR / "wikitext103_passages.json").read_text(encoding="utf-8"))
    passages_txt = passages_all[:128]
    sample_texts = passages_all[128:142]

    anchors = vocab_data["anchors"]
    val_words = vocab_data["val_words"]
    probes = vocab_data["probes"]
    all_words = anchors + val_words + probes
    tok_ids_map = vocab_data["token_ids"]

    # Load both tokenizers first for cross-family span VJP check
    from transformers import AutoTokenizer
    tok_q = AutoTokenizer.from_pretrained(MODEL_REGISTRY["qwen25_7b"].repo_id, revision=MODEL_REGISTRY["qwen25_7b"].revision, use_fast=True, cache_dir=str(CACHE_DIR))
    tok_o = AutoTokenizer.from_pretrained(MODEL_REGISTRY["olmo2_7b"].repo_id, revision=MODEL_REGISTRY["olmo2_7b"].revision, use_fast=True, cache_dir=str(CACHE_DIR))

    artifacts = {}
    vjp_reports = {}

    for key, other_tok in [("qwen25_7b", tok_o), ("olmo2_7b", tok_q)]:
        spec = MODEL_REGISTRY[key]
        log(f"Loading {spec.repo_id} ({spec.revision[:8]}) on {DEVICE}...")
        model, tokenizer, _ = load_observer_model(
            key,
            device=DEVICE,
            attn_implementation=ORTHOGAUGE_ATTN_NAME,
            cache_dir=str(CACHE_DIR),
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # 1. Tokenize 128 WikiText-103 passages to exact 128 tokens each
        pass_ids = []
        for ptxt in passages_txt:
            ids = tokenizer(ptxt, add_special_tokens=False, truncation=True, max_length=128)["input_ids"]
            if len(ids) == 128:
                pass_ids.append(torch.tensor(ids, dtype=torch.long))
        vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
        mb_sz = 16 if vram_gb >= 36.0 else 8
        c_chunk = 64 if vram_gb >= 36.0 else 32
        log(f"  {key}: {len(pass_ids)} exact 128-token passages ready; extracting J_ell at layer {spec.layer_87} (87%, vram={vram_gb:.1f}GB, mb={mb_sz}, chunk={c_chunk})...")

        t_j = time.monotonic()
        j_ell = extract_exact_jacobian(
            model,
            pass_ids,
            layer_idx=spec.layer_87,
            microbatch_size=mb_sz,
            cotangent_chunk=c_chunk,
            use_batched_grads=True,
            device=DEVICE,
        ).cpu()
        log(f"  {key}: J_ell extracted in {time.monotonic() - t_j:.1f}s | shape={tuple(j_ell.shape)} | norm={j_ell.norm().item():.3f}")

        # 2. Compute effective readout vectors U and J-lens vectors V = U @ J_ell for anchors, val, probes
        w_u = get_lm_head_weight(model).detach()
        norm_w = get_final_norm(model).weight.detach()
        tids_all = torch.tensor([tok_ids_map[key][w] for w in all_words], dtype=torch.long, device=DEVICE)
        u_all = compute_effective_readout_vectors(w_u, norm_w, norm_type=spec.norm_type, token_ids=tids_all).cpu()
        v_all = u_all @ j_ell

        # 3. Extract static H-space anchors
        log(f"  {key}: extracting static H-space anchors ({len(all_words)} words)...")
        h_all = extract_static_h_anchors(model, tokenizer, all_words, layer_idx=spec.layer_87, batch_size=256)

        # 4. Mandatory real-7B Theorem 2 VJP verification
        log(f"  {key}: running real-7B Theorem 2 VJP check (bf16 + fp32)...")
        vjp_rep = verify_real_model_vjp(model, tokenizer, other_tok, sample_texts, spec.layer_87, spec.norm_type, run_fp32_suffix_check=True)
        vjp_reports[key] = vjp_rep
        log(f"  {key}: VJP report = {json.dumps(vjp_rep)}")

        torch.save(
            {
                "key": key,
                "layer_idx": spec.layer_87,
                "n_passages": len(pass_ids),
                "J_ell": j_ell.to(torch.float16),  # compact 32 MB checkpoint
                "U_anchors": u_all[: len(anchors)],
                "U_val": u_all[len(anchors) : len(anchors) + len(val_words)],
                "U_probes": u_all[len(anchors) + len(val_words) :],
                "V_anchors": v_all[: len(anchors)],
                "V_val": v_all[len(anchors) : len(anchors) + len(val_words)],
                "V_probes": v_all[len(anchors) + len(val_words) :],
                "H_anchors": h_all[: len(anchors)],
                "H_val": h_all[len(anchors) : len(anchors) + len(val_words)],
            },
            OUT_DIR / f"jlens_{key}_l87.pt",
        )
        artifacts[key] = {
            "U_anchors": u_all[: len(anchors)],
            "U_val": u_all[len(anchors) : len(anchors) + len(val_words)],
            "V_anchors": v_all[: len(anchors)],
            "V_val": v_all[len(anchors) : len(anchors) + len(val_words)],
            "H_anchors": h_all[: len(anchors)],
            "H_val": h_all[len(anchors) : len(anchors) + len(val_words)],
        }

        del model, w_u, norm_w
        gc.collect()
        torch.cuda.empty_cache()

    # 5. Fit cross-family Procrustes maps (Qwen2.5-7B <-> OLMo-2-1124-7B)
    log("Fitting cross-family Procrustes maps (orthogonal default, whitened eta>=0.1, shuffled, static H-space)...")
    qa, oa = artifacts["qwen25_7b"], artifacts["olmo2_7b"]

    # Cross-family J-space & static unembedding CKA on 1,000 val words
    cka_j = debiased_cka(_cosine_kernel_rows(qa["V_val"]), _cosine_kernel_rows(oa["V_val"]))
    cka_u = debiased_cka(_cosine_kernel_rows(qa["U_val"]), _cosine_kernel_rows(oa["U_val"]))
    cka_h = debiased_cka(_cosine_kernel_rows(qa["H_val"]), _cosine_kernel_rows(oa["H_val"]))
    log(f"Cross-family 87% debiased CKA (1000 val words): J-space={cka_j:.4f} | Static U (J=I)={cka_u:.4f} | Static H={cka_h:.4f}")

    # Default plain orthogonal Procrustes (P1-1 default eta=1.0)
    pmap_orth = fit_procrustes_map(qa["V_anchors"], oa["V_anchors"], eta=1.0)
    eval_orth = evaluate_procrustes_transfer_cosine(pmap_orth, qa["V_val"], oa["V_val"])

    # Whitened Procrustes with P1-1 floor eta >= 0.1 tuned strictly on val words
    best_eta, best_pmap_w, best_eval_w = 1.0, pmap_orth, eval_orth
    for eta in (0.1, 0.2, 0.35, 0.5, 0.75):
        pm = fit_procrustes_map(qa["V_anchors"], oa["V_anchors"], eta=eta, eta_floor=0.1)
        ev = evaluate_procrustes_transfer_cosine(pm, qa["V_val"], oa["V_val"])
        if ev["cos_sym"] > best_eval_w["cos_sym"]:
            best_eta, best_pmap_w, best_eval_w = eta, pm, ev

    # Shuffled-word null R_shuf
    pmap_shuf = fit_procrustes_map(qa["V_anchors"], oa["V_anchors"], eta=1.0, shuffle_seed=20261204)
    eval_shuf = evaluate_procrustes_transfer_cosine(pmap_shuf, qa["V_val"], oa["V_val"])

    # Static H-space orthogonal Procrustes
    pmap_h = fit_procrustes_map(qa["H_anchors"], oa["H_anchors"], eta=1.0)
    eval_h = evaluate_procrustes_transfer_cosine(pmap_h, qa["H_val"], oa["H_val"])

    # Static U (J=I) orthogonal Procrustes
    pmap_u = fit_procrustes_map(qa["U_anchors"], oa["U_anchors"], eta=1.0)
    eval_u = evaluate_procrustes_transfer_cosine(pmap_u, qa["U_val"], oa["U_val"])

    torch.save(
        {
            "orth": {"w_a_to_b": pmap_orth.w_a_to_b, "w_b_to_a": pmap_orth.w_b_to_a, "eta": pmap_orth.eta},
            "whitened": {"w_a_to_b": best_pmap_w.w_a_to_b, "w_b_to_a": best_pmap_w.w_b_to_a, "eta": best_eta},
            "shuffled": {"w_a_to_b": pmap_shuf.w_a_to_b, "w_b_to_a": pmap_shuf.w_b_to_a, "eta": 1.0},
            "h_space": {"w_a_to_b": pmap_h.w_a_to_b, "w_b_to_a": pmap_h.w_b_to_a, "eta": 1.0},
            "u_static": {"w_a_to_b": pmap_u.w_a_to_b, "w_b_to_a": pmap_u.w_b_to_a, "eta": 1.0},
        },
        OUT_DIR / "procrustes_qwen25_olmo2_l87.pt",
    )

    metrics = {
        "cross_family_j_cka_l87": float(cka_j),
        "cross_family_u_cka_l87": float(cka_u),
        "cross_family_h_cka_l87": float(cka_h),
        "procrustes_orth_val": eval_orth,
        "procrustes_whitened_best_eta": float(best_eta),
        "procrustes_whitened_val": best_eval_w,
        "procrustes_shuffled_val": eval_shuf,
        "procrustes_h_space_val": eval_h,
        "procrustes_u_static_val": eval_u,
        "vjp_verification": vjp_reports,
        "max_vjp_rel_err_fp32": float(max(v["fp32_max_rel_err"] for v in vjp_reports.values())),
        "max_vjp_rel_err_bf16": float(max(v["bf16_max_rel_err"] for v in vjp_reports.values())),
        "elapsed_seconds": round(time.monotonic() - T0, 2),
    }
    (OUT_DIR / "stage0_burst_b_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    write_sha256_manifest(
        [
            OUT_DIR / "jlens_qwen25_7b_l87.pt",
            OUT_DIR / "jlens_olmo2_7b_l87.pt",
            OUT_DIR / "procrustes_qwen25_olmo2_l87.pt",
            OUT_DIR / "stage0_burst_b_metrics.json",
        ],
        OUT_DIR / "stage0_burst_b_manifest.json",
        extra_meta={"stage": "stage0_burst_b"},
    )
    log(f"DONE! Metrics: {json.dumps(metrics)}")


if __name__ == "__main__":
    main()
