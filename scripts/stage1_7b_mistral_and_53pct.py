"""Stage 1 (P0-4 Compliant <=35m Bursts):
Modular exact J_ell extraction for:
  - 7B primary triangle at 53% & 87% depth (128 WikiText-103 passages, is_grads_batched=True)
  - Auxiliary & trajectory models (OLMo-2 SFT/DPO/Inst, falcon-7b LayerNorm, SmolLM2/Qwen3B/OLMo1B 53%)
    at 64 passages (87% depth)
Controlled via environment variable `OG_STAGE1_TARGETS` (comma-separated `<model_key>:<depth_pct>:<n_passages>`),
so every single Colab burst fits strictly inside <= 35 min with SHA-256 checkpointing.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

REMOTE_ROOT = Path(os.environ.get("ORTHOGAUGE_ROOT", str(Path(__file__).resolve().parent.parent)))
for _cand_src in (REMOTE_ROOT / "src", Path(__file__).resolve().parent.parent / "src"):
    if _cand_src.is_dir() and str(_cand_src) not in sys.path:
        sys.path.insert(0, str(_cand_src))

import torch

from orthogauge.attention_hook import ORTHOGAUGE_ATTN_NAME, register_orthogauge_attention
from orthogauge.data import write_sha256_manifest
from orthogauge.jacobian import _math_sdpa_context, _rewrap_hidden, _unwrap_hidden
from orthogauge.models import (
    MODEL_REGISTRY,
    compute_effective_readout_vectors,
    get_decoder_layers,
    get_final_norm,
    get_lm_head_weight,
    load_observer_model,
)


T0 = time.monotonic()
GUARD_SEC = 1900.0
IN_DIR = REMOTE_ROOT / "stage0_a"
OUT_DIR = REMOTE_ROOT / "outputs" / "stage1"
CACHE_DIR = Path(os.environ.get("HF_CACHE_DIR", str(REMOTE_ROOT / ".hf_cache")))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CC_MAJOR = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
USE_BF16 = bool(torch.cuda.is_available() and CC_MAJOR >= 8)
MODEL_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


def log(msg: str) -> None:
    print(f"[stage1 +{time.monotonic() - T0:6.1f}s] {msg}", flush=True)


def extract_j_time_guarded(
    model,
    pass_ids: list[torch.Tensor],
    layer_idx: int,
    *,
    microbatch_size: int,
    cotangent_chunk: int,
) -> tuple[torch.Tensor, int, bool]:
    """Exact batched J_ell extraction with per-microbatch GUARD_SEC time guard."""
    layers = get_decoder_layers(model)
    final_norm = get_final_norm(model)
    j_accum = None
    total_positions = 0
    passages_done = 0
    use_batched = True
    guarded = False

    for mb_start in range(0, len(pass_ids), microbatch_size):
        if passages_done > 0 and (time.monotonic() - T0) >= GUARD_SEC:
            log(
                f"  Time guard ({GUARD_SEC:.0f}s) reached after {passages_done}/{len(pass_ids)} passages; "
                "returning exact partial mean!"
            )
            guarded = True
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
                            log(f"  is_grads_batched fallback: {exc}")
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

    if j_accum is None or total_positions == 0:
        raise ValueError("Empty pass_ids provided to extract_j_time_guarded")
    return (j_accum / float(total_positions)).to(torch.float32).cpu(), passages_done, guarded


def main() -> None:
    register_orthogauge_attention()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    mb = 16 if vram_gb >= 36.0 else 8
    c_chunk = 64 if vram_gb >= 36.0 else 32
    log(
        f"GPU={GPU_NAME} (cc={CC_MAJOR}, {vram_gb:.1f}GB) | dtype={MODEL_DTYPE} | "
        f"mb={mb} | chunk={c_chunk} | guard={GUARD_SEC:.0f}s"
    )

    passages_txt = json.loads((IN_DIR / "wikitext103_passages.json").read_text(encoding="utf-8"))
    vocab_data = json.loads((IN_DIR / "vocab_split.json").read_text(encoding="utf-8"))
    all_words = vocab_data["anchors"] + vocab_data["val_words"] + vocab_data["probes"]
    n_a, n_v = len(vocab_data["anchors"]), len(vocab_data["val_words"])

    targets_env = os.environ.get("OG_STAGE1_TARGETS", "mistral_7b:87:128")
    targets = []
    for tok in targets_env.split(","):
        tok = tok.strip()
        if not tok:
            continue
        k, d_str, n_str = tok.split(":")
        targets.append((k, int(d_str), int(n_str)))

    saved_files = []
    results_meta = {}

    for key, depth_pct, n_pass in targets:
        if time.monotonic() - T0 >= GUARD_SEC - 180.0:
            log(f"Time guard approaching before {key}:{depth_pct}; stopping cleanly.")
            break
        spec = MODEL_REGISTRY[key]
        layer_idx = spec.layer_53 if depth_pct == 53 else spec.layer_87
        log(f"=== Loading {spec.repo_id} for depth={depth_pct}% (layer {layer_idx}/{spec.num_layers}, {n_pass} pass.) ===")
        model, tokenizer, _ = load_observer_model(
            key, device=DEVICE, attn_implementation=ORTHOGAUGE_ATTN_NAME, cache_dir=str(CACHE_DIR), dtype_override=MODEL_DTYPE
        )
        pass_ids = []
        for ptxt in passages_txt[: n_pass + 32]:
            ids = tokenizer(ptxt, add_special_tokens=False, truncation=True, max_length=128)["input_ids"]
            if len(ids) == 128:
                pass_ids.append(torch.tensor(ids, dtype=torch.long))
            if len(pass_ids) >= n_pass:
                break

        t_j = time.monotonic()
        j_ell, n_done, guarded = extract_j_time_guarded(
            model, pass_ids, layer_idx=layer_idx, microbatch_size=mb, cotangent_chunk=c_chunk
        )
        dt = time.monotonic() - t_j
        log(f"  {key}@{depth_pct}% done ({n_done}/{len(pass_ids)} pass., guarded={guarded}) in {dt:.1f}s | norm={j_ell.norm().item():.3f}")

        ckpt_payload = {
            "key": key,
            "depth_pct": depth_pct,
            "layer_idx": layer_idx,
            "n_passages": n_done,
            "n_passages_done": n_done,
            "time_guarded": guarded,
            "J_ell": j_ell.to(torch.float16),
        }
        # Also save pre-projected U/V if key is in vocab_split
        base_fam = key.replace("_sft", "").replace("_dpo", "").replace("_inst", "")
        if base_fam in vocab_data["token_ids"]:
            w_u = get_lm_head_weight(model).detach()
            norm_w = get_final_norm(model).weight.detach()
            tids = torch.tensor([vocab_data["token_ids"][base_fam][w] for w in all_words], dtype=torch.long, device=DEVICE)
            u_all = compute_effective_readout_vectors(w_u, norm_w, norm_type=spec.norm_type, token_ids=tids).cpu()
            v_all = u_all @ j_ell
            ckpt_payload.update(
                {
                    "U_anchors": u_all[:n_a], "U_val": u_all[n_a : n_a + n_v], "U_probes": u_all[n_a + n_v :],
                    "V_anchors": v_all[:n_a], "V_val": v_all[n_a : n_a + n_v], "V_probes": v_all[n_a + n_v :],
                }
            )

        out_p = OUT_DIR / f"jlens_{key}_l{depth_pct}.pt"
        torch.save(ckpt_payload, out_p)
        saved_files.append(out_p)
        results_meta[f"{key}_l{depth_pct}"] = {
            "elapsed_s": round(dt, 2),
            "n_passages": n_done,
            "n_passages_target": len(pass_ids),
            "time_guarded": guarded,
            "norm": float(j_ell.norm().item()),
        }

        del model, j_ell
        gc.collect()
        torch.cuda.empty_cache()

        if guarded:
            log("Time guard triggered during extraction; saving partial exact results and exiting 0 cleanly.")
            break

    meta_p = OUT_DIR / "stage1_summary.json"
    meta_p.write_text(
        json.dumps(
            {
                "gpu": GPU_NAME,
                "cc_major": CC_MAJOR,
                "dtype": str(MODEL_DTYPE),
                "microbatch_size": mb,
                "cotangent_chunk": c_chunk,
                "results": results_meta,
                "elapsed_seconds": round(time.monotonic() - T0, 2),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    saved_files.append(meta_p)
    write_sha256_manifest(saved_files, OUT_DIR / "stage1_manifest.json", extra_meta={"stage": "stage1"})
    log("DONE!")


if __name__ == "__main__":
    main()
