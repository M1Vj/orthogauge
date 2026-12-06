"""Stage 4 (Frontier Evasion & Two-Sided Robustness Generator):
Generates controlled evasion corpora for K6 evaluation:
  1. `EASE` Entropy-Adaptive Distribution Shaping (arXiv:2610.09976v2):
     Decodes from an unseen generator while dynamically adjusting per-step temperature
     to match a target human-like token entropy curve H* ~ 2.45 nats (blinding scalar
     perplexity / DivEye / Fast-DetectGPT detectors!).
  2. Two-Sided Human Polish (arXiv:2610.18151v1):
     Applies light grammar/fluency polishing to genuine human ESL & native essays
     to measure realized FPR drift on polished human writing!
  3. Unseen Reasoning-Model Holdout (`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` or `Qwen2.5-3B-Instruct`).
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

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from orthogauge.data import canonicalize_text, write_sha256_manifest
from orthogauge.models import MODEL_REGISTRY, load_observer_model


T0 = time.monotonic()
GUARD_SEC = 1900.0
DIR_A = REMOTE_ROOT / "stage0_a"
OUT_DIR = REMOTE_ROOT / "outputs" / "stage4_evasion"
CACHE_DIR = Path(os.environ.get("HF_CACHE_DIR", str(REMOTE_ROOT / ".hf_cache")))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CC_MAJOR = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
USE_BF16 = bool(torch.cuda.is_available() and CC_MAJOR >= 8)
MODEL_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"


def log(msg: str) -> None:
    print(f"[stage4 +{time.monotonic() - T0:6.1f}s] {msg}", flush=True)


def ease_entropy_shaped_generate(
    model,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 160,
    target_entropy: float = 2.45,
    temp_min: float = 0.5,
    temp_max: float = 2.2,
    top_p: float = 0.95,
) -> tuple[str, float]:
    """EASE-style decoding: bisection per step to find temperature T* matching target_entropy."""
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
    input_ids = enc["input_ids"].to(DEVICE)
    entropies = []
    past_key_values = None
    cur_ids = input_ids
    generated = []

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            out = model(input_ids=cur_ids, past_key_values=past_key_values, use_cache=True)
            logits = out.logits[0, -1, :].to(torch.float32)
            past_key_values = out.past_key_values

            # 8-step binary search on temperature to hit target_entropy
            lo, hi = temp_min, temp_max
            for _b in range(8):
                mid = 0.5 * (lo + hi)
                lp = F.log_softmax(logits / mid, dim=-1)
                h = float(-(torch.exp(lp) * lp).sum().item())
                if h < target_entropy:
                    lo = mid
                else:
                    hi = mid
            t_star = 0.5 * (lo + hi)
            probs = F.softmax(logits / t_star, dim=-1)
            lp_star = torch.log(torch.clamp(probs, min=1e-12))
            entropies.append(float(-(probs * lp_star).sum().item()))

            # Nucleus top-p sampling at T*
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cum_p = torch.cumsum(sorted_p, dim=-1)
            keep = cum_p <= top_p
            keep[0] = True
            filtered_p = sorted_p[keep]
            filtered_p = filtered_p / filtered_p.sum()
            choice = torch.multinomial(filtered_p, num_samples=1)
            next_tok = sorted_idx[keep][choice]
            tid = int(next_tok.item())
            if tid == tokenizer.eos_token_id:
                break
            generated.append(tid)
            cur_ids = next_tok.view(1, 1)

    text = canonicalize_text(tokenizer.decode(generated, skip_special_tokens=True))
    return text, float(np.mean(entropies)) if entropies else float("nan")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
    gen_key = "deepseek_r1_distill_qwen7b" if vram_gb >= 22.0 else "qwen25_3b_inst"
    mb = 16 if vram_gb >= 36.0 else 8
    c_chunk = 64 if vram_gb >= 36.0 else 32
    log(
        f"GPU={GPU_NAME} (cc={CC_MAJOR}, {vram_gb:.1f}GB) | dtype={MODEL_DTYPE} | "
        f"generator={gen_key} | mb={mb} | chunk={c_chunk} | guard={GUARD_SEC:.0f}s"
    )

    pilot = pd.read_parquet(DIR_A / "stage0_pilot_600.parquet")
    hum_gate = pilot[(pilot["split"] == "gate") & (pilot["label"] == 0)].head(60).reset_index(drop=True)

    model, tok, _ = load_observer_model(
        gen_key, device=DEVICE, attn_implementation="sdpa", cache_dir=str(CACHE_DIR), dtype_override=MODEL_DTYPE
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = []
    time_guarded = False
    for i, r in hum_gate.iterrows():
        if i > 0 and (time.monotonic() - T0) >= GUARD_SEC:
            log(
                f"Time guard ({GUARD_SEC:.0f}s) reached after {i}/{len(hum_gate)} pairs ({len(rows)} docs); "
                "saving exact partial results cleanly."
            )
            time_guarded = True
            break
        if i % 10 == 0:
            log(f"  Generating pair {i}/{len(hum_gate)}...")
        prefix = " ".join(str(r["text"]).split()[:25])
        ease_txt, mean_h = ease_entropy_shaped_generate(model, tok, prefix, max_new_tokens=150, target_entropy=2.45)
        rows.append(
            {
                "doc_id": f"ease_{i}",
                "group_id": str(r["group_id"]),
                "corpus": "ease_evasion",
                "generator": gen_key,
                "attack": "ease_entropy_shaping",
                "label": 1,
                "mean_step_entropy": mean_h,
                "text": ease_txt,
            }
        )
        # Two-sided grammar polish of genuine human essay
        polish_prompt = f"Fix only grammar and spelling errors in the following essay without changing ideas:\n\n{str(r['text'])[:900]}\n\nCorrected essay:\n"
        enc = tok(polish_prompt, return_tensors="pt", truncation=True, max_length=320).to(DEVICE)
        with torch.inference_mode():
            gen_ids = model.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
        pol_txt = canonicalize_text(tok.decode(gen_ids[0, enc["input_ids"].shape[1] :], skip_special_tokens=True))
        rows.append(
            {
                "doc_id": f"human_polished_{i}",
                "group_id": str(r["group_id"]),
                "corpus": "two_sided_polish",
                "generator": f"human_polished_by_{gen_key}",
                "attack": "human_grammar_polish",
                "label": 0,
                "mean_step_entropy": float("nan"),
                "text": pol_txt,
            }
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    out_df = pd.DataFrame(rows)
    out_p = OUT_DIR / "stage4_evasion_120.parquet"
    out_df.to_parquet(out_p, index=False)
    write_sha256_manifest(
        [out_p],
        OUT_DIR / "stage4_evasion_manifest.json",
        extra_meta={
            "stage": "stage4_evasion",
            "generator": gen_key,
            "gpu": GPU_NAME,
            "dtype": str(MODEL_DTYPE),
            "n_docs": len(out_df),
            "time_guarded": time_guarded,
        },
    )
    log(f"Generated {len(out_df)} EASE + two-sided human-polish docs (guarded={time_guarded})!")


if __name__ == "__main__":
    main()
