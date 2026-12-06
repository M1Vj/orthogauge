"""Atomic, Bulletproof, Time-Guarded Single-Model Exact J_ell + Theorem 2 VJP GPU Burst.

Configured via env vars (or CLI defaults embedded by wrapper):
  - OG_MODEL_KEY: e.g. 'olmo2_1b', 'smollm2_1p7b', 'qwen25_3b', 'qwen25_7b', 'olmo2_7b', 'mistral_7b'
  - OG_PARTNER_KEY: partner tokenizer for cross-family span VJP check
  - OG_DEPTH_PCT: 87 or 53
  - OG_PASS_START: starting WikiText-103 passage index (default 0)
  - OG_PASS_COUNT_T4: number of passages when running on T4 (e.g. 128 for 1B/1.7B, 64 for 3B)
  - OG_PASS_COUNT_FAST: number of passages when running on L4/A100/G4/H100 (default 128)
  - OG_VOCAB_FILE: 'vocab_split_small3.json' or 'vocab_split.json'
  - OG_TAG: output tag (default f'j_{OG_MODEL_KEY}_l{OG_DEPTH_PCT}')

Features:
  - True sm_80+ bf16 / sm_75 fp16 Tensor Core detection (`get_device_capability(0)[0] >= 8`)
  - Exact `is_grads_batched=True` (cotangent_chunk=64) with strict internal time guard (1950s):
    if time guard approaches, cleanly exits the passage loop, normalizes exact partial mean over
    `n_passages_done` completed passages, runs Theorem 2 VJP verification, saves `.pt` + `.json` +
    SHA-256 manifest, and exits 0 so partial results sync back cleanly.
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
import torch
from transformers import AutoTokenizer

from orthogauge.attention_hook import ORTHOGAUGE_ATTN_NAME, register_orthogauge_attention
from orthogauge.data import write_sha256_manifest
from orthogauge.jacobian import (
    _math_sdpa_context,
    _rewrap_hidden,
    _unwrap_hidden,
    compute_span_pullbacks_bruteforce,
    compute_span_pullbacks_single_pass,
)
from orthogauge.models import (
    MODEL_REGISTRY,
    compute_effective_readout_vectors,
    get_decoder_layers,
    get_final_norm,
    get_lm_head_weight,
    load_observer_model,
)
from orthogauge.spans import build_synchronized_spans, tokenize_with_offsets
from orthogauge.vocab import build_shared_vocab_split


T0 = time.monotonic()
GUARD_SEC = 1900.0  # Leave >= 13 min headroom for H-anchors, VJP check, save, and sync-down!
IN_DIR = REMOTE_ROOT / "stage0_a"
CACHE_DIR = Path(os.environ.get("HF_CACHE_DIR", str(REMOTE_ROOT / ".hf_cache")))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CC_MAJOR = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
USE_BF16 = bool(torch.cuda.is_available() and CC_MAJOR >= 8)
MODEL_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
VRAM_GB = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

MODEL_KEY = os.environ.get("OG_MODEL_KEY", "qwen25_3b")
PARTNER_KEY = os.environ.get("OG_PARTNER_KEY", "olmo2_1b")
DEPTH_PCT = int(os.environ.get("OG_DEPTH_PCT", "87"))
PASS_START = int(os.environ.get("OG_PASS_START", "0"))
PASS_COUNT_T4 = int(os.environ.get("OG_PASS_COUNT_T4", "64"))
PASS_COUNT_FAST = int(os.environ.get("OG_PASS_COUNT_FAST", "128"))
VOCAB_FILE = os.environ.get("OG_VOCAB_FILE", "vocab_split.json")
TAG = os.environ.get("OG_TAG", f"j_{MODEL_KEY}_l{DEPTH_PCT}")

OUT_DIR = REMOTE_ROOT / "outputs" / TAG


def log(msg: str) -> None:
    print(f"[{TAG} +{time.monotonic() - T0:6.1f}s] {msg}", flush=True)


@torch.inference_mode()
def extract_static_h_anchors(model, tokenizer, words: list[str], layer_idx: int, batch_size: int = 128) -> torch.Tensor:
    prompts = [f"The concept is {w}" for w in words]
    layers = get_decoder_layers(model)
    outs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=16, add_special_tokens=False)
        input_ids, attn_mask = enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)
        cap = []
        h = layers[layer_idx].register_forward_hook(lambda _m, _i, o: cap.append(o[0] if isinstance(o, (tuple, list)) else o))
        try:
            _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
            h_ell = cap[0]
            last_idx = attn_mask.sum(dim=1) - 1
            outs.append(h_ell[torch.arange(h_ell.shape[0], device=DEVICE), last_idx].to(torch.float32).cpu())
        finally:
            h.remove()
    return torch.cat(outs, dim=0)


def extract_j_time_guarded(
    model,
    pass_ids: list[torch.Tensor],
    layer_idx: int,
    *,
    microbatch_size: int,
    cotangent_chunk: int = 64,
) -> tuple[torch.Tensor, int]:
    """Exact batched J_ell extraction with per-microbatch time guard so partial work is never lost."""
    layers = get_decoder_layers(model)
    final_norm = get_final_norm(model)
    j_accum = None
    total_positions = 0
    passages_done = 0
    use_batched = True

    for mb_start in range(0, len(pass_ids), microbatch_size):
        if passages_done > 0 and (time.monotonic() - T0) >= GUARD_SEC:
            log(f"Time guard ({GUARD_SEC}s) reached after {passages_done}/{len(pass_ids)} passages; returning exact mean!")
            break
        mb = pass_ids[mb_start : mb_start + microbatch_size]
        batch_ids = torch.stack([t.to(device=DEVICE, dtype=torch.long) for t in mb], dim=0)
        bsz, seq_len = batch_ids.shape
        cap_ell, cap_L = [], []

        def _hook_ell(_m, _i, out):
            h = _unwrap_hidden(out).detach().requires_grad_(True)
            cap_ell.append(h)
            return _rewrap_hidden(out, h)

        def _hook_L(_m, inp):
            cap_L.append(inp[0])

        h1 = layers[layer_idx].register_forward_hook(_hook_ell)
        h2 = final_norm.register_forward_pre_hook(_hook_L)
        try:
            with torch.enable_grad(), _math_sdpa_context():
                _ = model(input_ids=batch_ids, use_cache=False)
                h_ell, h_L = cap_ell[0], cap_L[0]
                d_model = int(h_L.shape[-1])
                if j_accum is None:
                    j_accum = torch.zeros((d_model, d_model), dtype=torch.float64, device=DEVICE)
                s_L = h_L.sum(dim=(0, 1))
                eye = torch.eye(d_model, dtype=s_L.dtype, device=DEVICE)
                for c_start in range(0, d_model, cotangent_chunk):
                    c_end = min(c_start + cotangent_chunk, d_model)
                    retain = c_end < d_model
                    if use_batched:
                        try:
                            grads = torch.autograd.grad(
                                outputs=s_L,
                                inputs=h_ell,
                                grad_outputs=eye[c_start:c_end],
                                retain_graph=retain,
                                is_grads_batched=True,
                            )[0]
                            j_accum[c_start:c_end] += grads.to(torch.float64).sum(dim=(1, 2))
                            continue
                        except RuntimeError as exc:
                            log(f"is_grads_batched fallback: {exc}")
                            use_batched = False
                    for r in range(c_start, c_end):
                        g_r = torch.autograd.grad(s_L[r], h_ell, retain_graph=(r < d_model - 1))[0]
                        j_accum[r] += g_r.to(torch.float64).sum(dim=(0, 1))
                total_positions += bsz * seq_len
                passages_done += bsz
                log(f"  J_ell progress: {passages_done}/{len(pass_ids)} passages (batched={use_batched})")
        finally:
            h1.remove()
            h2.remove()

    assert j_accum is not None and total_positions > 0
    return (j_accum / float(total_positions)).to(torch.float32).cpu(), passages_done


def verify_vjp(model, tokenizer, other_tok, texts: list[str], layer_idx: int, norm_type: str) -> dict:
    w_u = get_lm_head_weight(model).detach()
    norm_w = get_final_norm(model).weight.detach()
    u_fn = lambda tids: compute_effective_readout_vectors(w_u, norm_w, norm_type=norm_type, token_ids=tids)

    low_errs = []
    for txt in texts[:10]:
        ids_a, off_a = tokenize_with_offsets(tokenizer, txt, max_length=128)
        _, off_b = tokenize_with_offsets(other_tok, txt, max_length=128)
        spans = build_synchronized_spans(off_a, off_b)
        if len(spans) < 5:
            continue
        sub = [s.tokens_a for s in spans[:12]]
        inp = torch.tensor(ids_a, dtype=torch.long, device=DEVICE).unsqueeze(0)
        g_s, _, _ = compute_span_pullbacks_single_pass(model, inp, sub, u_fn, layer_idx)
        g_b = compute_span_pullbacks_bruteforce(model, inp, sub, u_fn, layer_idx)
        low_errs.append(float((g_s.float() - g_b.float()).norm().item() / max(g_b.float().norm().item(), 1e-12)))

    # Suffix-only fp32 VJP check (fits even on 14.6 GB T4 for 3B and 24 GB L4 for 7B!)
    torch.cuda.empty_cache()
    layers = get_decoder_layers(model)
    final_norm = get_final_norm(model)
    for l_i in range(layer_idx + 1, len(layers)):
        layers[l_i].float()
    final_norm.float()
    w_u32 = get_lm_head_weight(model).detach().float()
    norm_w32 = final_norm.weight.detach().float()
    u_fn32 = lambda tids: compute_effective_readout_vectors(w_u32, norm_w32, norm_type=norm_type, token_ids=tids)
    h_cast = layers[layer_idx].register_forward_hook(
        lambda _m, _i, o: (o[0].float(), *o[1:]) if isinstance(o, tuple) else o.float()
    )
    h_lm = model.lm_head.register_forward_pre_hook(
        lambda _m, x: (x[0].to(MODEL_DTYPE), *x[1:])
    )
    fp32_errs = []
    try:
        for txt in texts[:4]:
            ids_a, off_a = tokenize_with_offsets(tokenizer, txt, max_length=64)
            _, off_b = tokenize_with_offsets(other_tok, txt, max_length=64)
            spans = build_synchronized_spans(off_a, off_b)
            if len(spans) < 4:
                continue
            sub = [s.tokens_a for s in spans[:8]]
            inp = torch.tensor(ids_a, dtype=torch.long, device=DEVICE).unsqueeze(0)
            g_s, _, _ = compute_span_pullbacks_single_pass(model, inp, sub, u_fn32, layer_idx)
            g_b = compute_span_pullbacks_bruteforce(model, inp, sub, u_fn32, layer_idx)
            fp32_errs.append(float((g_s.double() - g_b.double()).norm().item() / max(g_b.double().norm().item(), 1e-12)))
    finally:
        h_cast.remove()
        h_lm.remove()
        for l_i in range(layer_idx + 1, len(layers)):
            layers[l_i].to(MODEL_DTYPE)
        final_norm.to(MODEL_DTYPE)
        torch.cuda.empty_cache()

    return {
        "low_prec_dtype": str(MODEL_DTYPE),
        "low_prec_max_rel_err": float(max(low_errs)) if low_errs else float("nan"),
        "low_prec_mean_rel_err": float(np.mean(low_errs)) if low_errs else float("nan"),
        "fp32_max_rel_err": float(max(fp32_errs)) if fp32_errs else float("nan"),
        "fp32_mean_rel_err": float(np.mean(fp32_errs)) if fp32_errs else float("nan"),
        "n_docs_low": len(low_errs),
        "n_docs_fp32": len(fp32_errs),
    }


def main() -> None:
    register_orthogauge_attention()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    is_fast_gpu = CC_MAJOR >= 8 and VRAM_GB >= 20.0
    target_passages = PASS_COUNT_FAST if is_fast_gpu else PASS_COUNT_T4
    mb = 16 if VRAM_GB >= 36.0 else 8
    c_chunk = 64 if VRAM_GB >= 36.0 else 32
    log(f"GPU={GPU_NAME} (cc={CC_MAJOR}, {VRAM_GB:.1f}GB) | dtype={MODEL_DTYPE} | target_passages={target_passages} (start={PASS_START}) | mb={mb} | chunk={c_chunk}")

    spec = MODEL_REGISTRY[MODEL_KEY]
    layer_idx = spec.layer_53 if DEPTH_PCT == 53 else spec.layer_87
    passages_all = json.loads((IN_DIR / "wikitext103_passages.json").read_text(encoding="utf-8"))
    vjp_texts = passages_all[128:142]

    # Load pre-built 7B vocab_split.json if present & matches MODEL_KEY; otherwise build deterministic 3-family small split
    vocab_json_p = IN_DIR / VOCAB_FILE
    if vocab_json_p.is_file():
        vdata = json.loads(vocab_json_p.read_text(encoding="utf-8"))
        if MODEL_KEY in vdata.get("token_ids", {}):
            all_words = vdata["anchors"] + vdata["val_words"] + vdata["probes"]
            n_a, n_v = len(vdata["anchors"]), len(vdata["val_words"])
            tok_id_lookup = vdata["token_ids"][MODEL_KEY]
        else:
            vdata = None
    else:
        vdata = None

    if vdata is None:
        small_fams = ("smollm2_1p7b", "qwen25_3b", "olmo2_1b")
        vocabs = {}
        for fk in small_fams:
            fspec = MODEL_REGISTRY[fk]
            vocabs[fk] = AutoTokenizer.from_pretrained(fspec.repo_id, revision=fspec.revision, use_fast=True, cache_dir=str(CACHE_DIR)).get_vocab()
        vsplit = build_shared_vocab_split(vocabs, n_anchors=6000, n_val=1000, n_probes=512, seed=20261204)
        all_words = vsplit.anchors + vsplit.val_words + vsplit.probes
        n_a, n_v = len(vsplit.anchors), len(vsplit.val_words)
        tok_id_lookup = vsplit.token_ids[MODEL_KEY]

    partner_spec = MODEL_REGISTRY[PARTNER_KEY]
    other_tok = AutoTokenizer.from_pretrained(partner_spec.repo_id, revision=partner_spec.revision, use_fast=True, cache_dir=str(CACHE_DIR))

    log(f"Loading {spec.repo_id} ({MODEL_DTYPE})...")
    model, tokenizer, _ = load_observer_model(
        MODEL_KEY, device=DEVICE, attn_implementation=ORTHOGAUGE_ATTN_NAME, cache_dir=str(CACHE_DIR), dtype_override=MODEL_DTYPE
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Collect exact 128-token passages starting at PASS_START
    valid_passages = []
    for ptxt in passages_all[:220]:
        ids = tokenizer(ptxt, add_special_tokens=False, truncation=True, max_length=128)["input_ids"]
        if len(ids) == 128:
            valid_passages.append(torch.tensor(ids, dtype=torch.long))
    chosen = valid_passages[PASS_START : PASS_START + target_passages]
    log(f"Selected {len(chosen)} x 128-tok passages [{PASS_START}:{PASS_START + len(chosen)}] at layer {layer_idx}/{spec.num_layers} ({DEPTH_PCT}%)")

    t_j = time.monotonic()
    j_ell, n_done = extract_j_time_guarded(model, chosen, layer_idx, microbatch_size=mb, cotangent_chunk=c_chunk)
    j_sec = time.monotonic() - t_j
    log(f"J_ell complete: {n_done} passages in {j_sec:.1f}s | shape={tuple(j_ell.shape)} | norm={j_ell.norm().item():.3f}")

    w_u = get_lm_head_weight(model).detach()
    norm_w = get_final_norm(model).weight.detach()
    tids_all = torch.tensor([tok_id_lookup[w] for w in all_words], dtype=torch.long, device=DEVICE)
    u_all = compute_effective_readout_vectors(w_u, norm_w, norm_type=spec.norm_type, token_ids=tids_all).cpu()
    v_all = u_all @ j_ell

    h_all = None
    if PASS_START == 0:
        log("Extracting static H-space anchors (7,512 words)...")
        h_all = extract_static_h_anchors(model, tokenizer, all_words, layer_idx=layer_idx, batch_size=128)

    log("Running real-GPU Theorem 2 VJP verification (low-prec + fp32)...")
    vjp_rep = verify_vjp(model, tokenizer, other_tok, vjp_texts, layer_idx, spec.norm_type)
    log(f"VJP report: {json.dumps(vjp_rep)}")

    ckpt_p = OUT_DIR / f"{TAG}.pt"
    payload = {
        "tag": TAG,
        "key": MODEL_KEY,
        "depth_pct": DEPTH_PCT,
        "layer_idx": layer_idx,
        "pass_start": PASS_START,
        "n_passages_done": n_done,
        "J_ell": j_ell.to(torch.float16),
        "U_anchors": u_all[:n_a],
        "U_val": u_all[n_a : n_a + n_v],
        "U_probes": u_all[n_a + n_v :],
        "V_anchors": v_all[:n_a],
        "V_val": v_all[n_a : n_a + n_v],
        "V_probes": v_all[n_a + n_v :],
    }
    if h_all is not None:
        payload["H_anchors"] = h_all[:n_a]
        payload["H_val"] = h_all[n_a : n_a + n_v]
    torch.save(payload, ckpt_p)

    meta_p = OUT_DIR / f"{TAG}_metrics.json"
    meta = {
        "tag": TAG,
        "model_key": MODEL_KEY,
        "repo_id": spec.repo_id,
        "revision": spec.revision,
        "gpu": GPU_NAME,
        "dtype": str(MODEL_DTYPE),
        "depth_pct": DEPTH_PCT,
        "layer_idx": layer_idx,
        "pass_start": PASS_START,
        "n_passages_done": n_done,
        "j_norm": float(j_ell.norm().item()),
        "j_elapsed_seconds": round(j_sec, 2),
        "vjp_verification": vjp_rep,
        "total_elapsed_seconds": round(time.monotonic() - T0, 2),
    }
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    write_sha256_manifest([ckpt_p, meta_p], OUT_DIR / f"{TAG}_manifest.json", extra_meta={"tag": TAG})
    log(f"DONE! Saved {ckpt_p.name} ({ckpt_p.stat().st_size / 1e6:.1f} MB) + SHA-256 manifest.")


if __name__ == "__main__":
    main()
