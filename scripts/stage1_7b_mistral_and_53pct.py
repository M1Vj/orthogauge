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

REMOTE_ROOT = Path("/content/orthogauge")
SRC_DIR = REMOTE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch

from orthogauge.attention_hook import ORTHOGAUGE_ATTN_NAME, register_orthogauge_attention
from orthogauge.data import write_sha256_manifest
from orthogauge.jacobian import extract_exact_jacobian
from orthogauge.models import (
    MODEL_REGISTRY,
    compute_effective_readout_vectors,
    get_final_norm,
    get_lm_head_weight,
    load_observer_model,
)


T0 = time.monotonic()
GUARD_SEC = 2150.0
IN_DIR = REMOTE_ROOT / "stage0_a"
OUT_DIR = REMOTE_ROOT / "outputs" / "stage1"
CACHE_DIR = Path("/content/hf_cache")
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = bool(torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
MODEL_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16


def log(msg: str) -> None:
    print(f"[stage1 +{time.monotonic() - T0:6.1f}s] {msg}", flush=True)


def main() -> None:
    register_orthogauge_attention()
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    mb = 16 if vram_gb >= 40.0 else 8
    log(f"GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | VRAM={vram_gb:.1f}GB | dtype={MODEL_DTYPE} | mb={mb}")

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
        if time.monotonic() - T0 > GUARD_SEC - 240:
            log(f"Time guard reached before {key}:{depth_pct}; stopping cleanly.")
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
        j_ell = extract_exact_jacobian(
            model, pass_ids, layer_idx=layer_idx, microbatch_size=mb, cotangent_chunk=64, use_batched_grads=True, device=DEVICE
        ).cpu()
        dt = time.monotonic() - t_j
        log(f"  {key}@{depth_pct}% done in {dt:.1f}s | norm={j_ell.norm().item():.3f}")

        ckpt_payload = {
            "key": key,
            "depth_pct": depth_pct,
            "layer_idx": layer_idx,
            "n_passages": len(pass_ids),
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
        results_meta[f"{key}_l{depth_pct}"] = {"elapsed_s": round(dt, 2), "n_passages": len(pass_ids), "norm": float(j_ell.norm().item())}

        del model, j_ell
        gc.collect()
        torch.cuda.empty_cache()

    meta_p = OUT_DIR / "stage1_summary.json"
    meta_p.write_text(json.dumps({"results": results_meta, "elapsed_seconds": round(time.monotonic() - T0, 2)}, indent=2) + "\n", encoding="utf-8")
    saved_files.append(meta_p)
    write_sha256_manifest(saved_files, OUT_DIR / "stage1_manifest.json", extra_meta={"stage": "stage1"})
    log("DONE!")


if __name__ == "__main__":
    main()
