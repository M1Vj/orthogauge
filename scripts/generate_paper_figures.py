"""Publication-grade Okabe-Ito figure generator for ORTHOGAUGE v1.1.

Strictly data-driven from verified manifests in `results/manifests/*.json` and optional
Stage-0 Kill-Gate analysis/verdict JSON outputs. Never fabricates or hardcodes results.

Outputs 300 DPI PNG AND SVG for every generated figure:
  - Fig 1 (`fig1_cross_family_geometry.{png,svg}`):
      Cross-family 87%-depth CKA_J (Exact J_ell) vs CKA_U (J=I Static Unembedding) vs CKA_H
      (Static Hidden) + Orthogonal vs Shrinkage-Whitened (eta >= 0.1) vs Shuffled-Null
      Procrustes transfer cosine across all available pairs in `small3_triangle_alignment.json`
      (automatically includes 7B pair if `stage0_burst_b_metrics.json` or 7B alignment exists).
  - Fig 2 (`fig2_theorem2_vjp_verification.{png,svg}`):
      Real-GPU Theorem 2 single-pass vs brute-force per-span autograd relative L2 error
      (fp32 vs fp16/bf16, log-scale with P0-1 acceptance thresholds 1e-4 and 1e-2) across all
      completed real models in `j_*_metrics.json`, paired with J_ell Frobenius norm and
      extraction throughput summary.
  - Fig 3 (`fig3_stage0_killgate_and_isoppl.{png,svg}`):
      Triggered automatically when `--analysis-json` / `--verdicts-json` is provided.
      Stage-0 Kill-Gate overall AUROC + 95% CI, Iso-PPL ESL-vs-AI residualized AUROC,
      and nested Logistic LRT -log10(p) comparing Tier-1 S_C3a, Tier-2 S_C1, K_{U,h_L},
      J=I, H-space, R_shuf, and top late-2026 baselines.
  - Fig 4 (`fig4_esl_fpr_and_strata.{png,svg}`):
      Triggered automatically when `--analysis-json` is provided.
      Zero-peeking native-calibrated 1% FPR transfer -> realized Native vs ESL FPR fairness
      audit + per-stratum AI AUROC across clean_ai, paraphrase_ai, and frontier_chat_ai.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


# Okabe-Ito colorblind-safe palette (exact canonical hex codes)
OKABE_ITO = [
    "#0072B2",  # 0: Blue
    "#D55E00",  # 1: Vermilion
    "#009E73",  # 2: Bluish Green
    "#CC79A7",  # 3: Reddish Purple
    "#E69F00",  # 4: Orange
    "#56B4E9",  # 5: Sky Blue
    "#000000",  # 6: Black
]

OI_BLUE = OKABE_ITO[0]
OI_VERMILION = OKABE_ITO[1]
OI_GREEN = OKABE_ITO[2]
OI_PURPLE = OKABE_ITO[3]
OI_ORANGE = OKABE_ITO[4]
OI_SKY = OKABE_ITO[5]
OI_BLACK = OKABE_ITO[6]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.labelweight": "normal",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "svg.fonttype": "path",
    }
)

MODEL_DISPLAY: Dict[str, Tuple[str, int]] = {
    "olmo2_1b": ("OLMo-2-1B", 1),
    "smollm2_1p7b": ("SmolLM2-1.7B", 2),
    "qwen25_3b": ("Qwen2.5-3B", 3),
    "qwen25_7b": ("Qwen2.5-7B", 4),
    "olmo2_7b": ("OLMo-2-7B", 5),
    "mistral_7b": ("Mistral-7B-v0.3", 6),
    "falcon_7b": ("Falcon-7B", 7),
}

PAIR_DISPLAY: Dict[str, Tuple[str, int]] = {
    "q3b_olmo1b": ("Qwen2.5-3B\n↔ OLMo-2-1B", 1),
    "q3b_smol": ("Qwen2.5-3B\n↔ SmolLM2-1.7B", 2),
    "olmo1b_smol": ("OLMo-2-1B\n↔ SmolLM2-1.7B", 3),
    "smol_olmo1b": ("SmolLM2-1.7B\n↔ OLMo-2-1B", 3),
    "smol_q3b": ("SmolLM2-1.7B\n↔ Qwen2.5-3B", 2),
    "qwen7b_olmo7b": ("Qwen2.5-7B\n↔ OLMo-2-7B", 4),
    "qwen_olmo": ("Qwen2.5-7B\n↔ OLMo-2-7B", 4),
    "qwen7b_mistral7b": ("Qwen2.5-7B\n↔ Mistral-7B", 5),
    "olmo7b_mistral7b": ("OLMo-2-7B\n↔ Mistral-7B", 6),
}

FAMILY_LABEL: Dict[str, str] = {
    "q3b": "Qwen2.5-3B",
    "olmo1b": "OLMo-2-1B",
    "smol": "SmolLM2-1.7B",
    "qwen": "Qwen2.5-7B",
    "qwen7b": "Qwen2.5-7B",
    "olmo": "OLMo-2-7B",
    "olmo7b": "OLMo-2-7B",
    "mistral": "Mistral-7B",
}


def _save_png_and_svg(fig: plt.Figure, out_dir: Path, stem: str) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p_png = out_dir / f"{stem}.png"
    p_svg = out_dir / f"{stem}.svg"
    fig.savefig(p_png, dpi=300, bbox_inches="tight", pad_inches=0.18)
    fig.savefig(
        p_svg,
        format="svg",
        bbox_inches="tight",
        pad_inches=0.18,
        metadata={"Creator": "ORTHOGAUGE", "Date": None},
    )
    plt.close(fig)
    return [p_png, p_svg]


def _pretty_pair_multiline(pair_key: str, raw_pair: Optional[str] = None) -> str:
    if pair_key in PAIR_DISPLAY:
        return PAIR_DISPLAY[pair_key][0]
    if raw_pair and "<->" in raw_pair:
        parts = [p.strip() for p in raw_pair.split("<->", 1)]
        a = MODEL_DISPLAY.get(parts[0], (parts[0], 99))[0]
        b = MODEL_DISPLAY.get(parts[1], (parts[1], 99))[0]
        return f"{a}\n↔ {b}"
    return pair_key.replace("_", "\n↔ ")


def _pretty_pair_inline(pair_key: str) -> str:
    return _pretty_pair_multiline(pair_key).replace("\n", " ")


def _pretty_model_name(model_key: str, repo_id: Optional[str] = None) -> str:
    if model_key in MODEL_DISPLAY:
        return MODEL_DISPLAY[model_key][0]
    if repo_id and "/" in repo_id:
        return repo_id.split("/", 1)[1]
    return model_key


def _short_gpu(gpu: str) -> str:
    g = str(gpu or "").strip()
    if "T4" in g:
        return "T4"
    if "H100" in g:
        return "H100"
    if "A100" in g:
        return "A100"
    if "L4" in g:
        return "L4"
    return g[:10] if g else "GPU"


def _short_dtype(dtype_str: str) -> str:
    s = str(dtype_str or "").lower()
    if "bfloat16" in s or "bf16" in s:
        return "BF16"
    if "float16" in s or "fp16" in s:
        return "FP16"
    if "float32" in s or "fp32" in s:
        return "FP32"
    return s.upper() or "Low-Prec"


def _fmt_sci(v: float) -> str:
    """Compact scientific notation without leading exponent zero (e.g. 9.6e-7)."""
    if not np.isfinite(v) or v <= 0.0:
        return "0"
    exp = int(math.floor(math.log10(abs(v))))
    mant = v / (10.0 ** exp)
    if round(mant, 1) >= 10.0:
        mant /= 10.0
        exp += 1
    return f"{mant:.1f}e{exp}"


LABEL_HALO = dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.88)


def load_alignment_records(
    manifests_dir: Path,
    verdicts: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Collect real cross-family alignment records from live manifests (small3 + optional 7B)."""
    by_key: Dict[str, Dict[str, Any]] = {}

    # 1. Small 3-family triangle alignment
    tri_path = manifests_dir / "small3_triangle_alignment.json"
    if tri_path.is_file():
        tri = json.loads(tri_path.read_text(encoding="utf-8"))
        for k, rec in tri.items():
            if isinstance(rec, dict) and "cka_j" in rec:
                by_key[k] = {
                    "key": k,
                    "label": _pretty_pair_multiline(k, rec.get("pair")),
                    "order": PAIR_DISPLAY.get(k, (k, 50))[1],
                    "cka_j": float(rec["cka_j"]),
                    "cka_u": float(rec["cka_u"]),
                    "cka_h": float(rec["cka_h"]),
                    "orth_cos": float(rec["orth_val"]["cos_sym"]),
                    "whitened_cos": float(rec["whitened_val"]["cos_sym"]),
                    "whitened_eta": float(rec.get("whitened_best_eta", float("nan"))),
                    "shuffled_cos": float(rec["shuffled_val"]["cos_sym"]),
                }

    # 2. Optional 7B Burst B alignment manifest
    burst_b = manifests_dir / "stage0_burst_b_metrics.json"
    if burst_b.is_file():
        bm = json.loads(burst_b.read_text(encoding="utf-8"))
        if "cross_family_j_cka_l87" in bm:
            k = "qwen7b_olmo7b"
            by_key[k] = {
                "key": k,
                "label": _pretty_pair_multiline(k),
                "order": PAIR_DISPLAY[k][1],
                "cka_j": float(bm["cross_family_j_cka_l87"]),
                "cka_u": float(bm["cross_family_u_cka_l87"]),
                "cka_h": float(bm["cross_family_h_cka_l87"]),
                "orth_cos": float(bm["procrustes_orth_val"]["cos_sym"]),
                "whitened_cos": float(bm["procrustes_whitened_val"]["cos_sym"]),
                "whitened_eta": float(bm.get("procrustes_whitened_best_eta", float("nan"))),
                "shuffled_cos": float(bm["procrustes_shuffled_val"]["cos_sym"]),
            }

    # 3. Optional extra *alignment*.json manifests (e.g. 7B triangle)
    for extra in sorted(manifests_dir.glob("*alignment*.json")):
        if extra.name in ("small3_triangle_alignment.json",) or extra.name.endswith("_manifest.json"):
            continue
        try:
            payload = json.loads(extra.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict):
            for k, rec in payload.items():
                if isinstance(rec, dict) and "cka_j" in rec and "orth_val" in rec and k not in by_key:
                    by_key[k] = {
                        "key": k,
                        "label": _pretty_pair_multiline(k, rec.get("pair")),
                        "order": PAIR_DISPLAY.get(k, (k, 60))[1],
                        "cka_j": float(rec["cka_j"]),
                        "cka_u": float(rec["cka_u"]),
                        "cka_h": float(rec["cka_h"]),
                        "orth_cos": float(rec["orth_val"]["cos_sym"]),
                        "whitened_cos": float(rec["whitened_val"]["cos_sym"]),
                        "whitened_eta": float(rec.get("whitened_best_eta", float("nan"))),
                        "shuffled_cos": float(rec.get("shuffled_val", {}).get("cos_sym", 0.0)),
                    }

    # 4. Optional alignment entries from verdicts JSON if not already loaded
    if verdicts and isinstance(verdicts.get("alignment"), dict):
        for k, rec in verdicts["alignment"].items():
            if isinstance(rec, dict) and "cka_j" in rec and k not in by_key:
                by_key[k] = {
                    "key": k,
                    "label": _pretty_pair_multiline(k, rec.get("pair")),
                    "order": PAIR_DISPLAY.get(k, (k, 70))[1],
                    "cka_j": float(rec["cka_j"]),
                    "cka_u": float(rec["cka_u"]),
                    "cka_h": float(rec["cka_h"]),
                    "orth_cos": float(rec["orth_val"]["cos_sym"]),
                    "whitened_cos": float(rec["whitened_val"]["cos_sym"]),
                    "whitened_eta": float(rec.get("whitened_best_eta", float("nan"))),
                    "shuffled_cos": float(rec.get("shuffled_val", {}).get("cos_sym", 0.0)),
                }

    return sorted(by_key.values(), key=lambda r: (r["order"], r["key"]))


def load_vjp_and_j_records(manifests_dir: Path) -> List[Dict[str, Any]]:
    """Collect real-GPU Theorem 2 VJP verification + J_ell metrics from `j_*_metrics.json`."""
    records: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()

    for mp in sorted(manifests_dir.glob("j_*_metrics.json")):
        rec = json.loads(mp.read_text(encoding="utf-8"))
        mk = str(rec.get("model_key", mp.stem))
        vjp = rec.get("vjp_verification", {})
        if not vjp:
            continue
        low_err = vjp.get(
            "low_prec_max_rel_err",
            vjp.get("fp16_max_rel_err", vjp.get("bf16_max_rel_err", float("nan"))),
        )
        low_mean = vjp.get(
            "low_prec_mean_rel_err",
            vjp.get("fp16_mean_rel_err", vjp.get("bf16_mean_rel_err", float("nan"))),
        )
        low_dtype = _short_dtype(vjp.get("low_prec_dtype", rec.get("dtype", "fp16")))
        n_pass = int(rec.get("n_passages_done", 0))
        j_sec = float(rec.get("j_elapsed_seconds", float("nan")))
        tput = (n_pass / (j_sec / 60.0)) if (n_pass > 0 and np.isfinite(j_sec) and j_sec > 0) else float("nan")
        records.append(
            {
                "model_key": mk,
                "display_name": _pretty_model_name(mk, rec.get("repo_id")),
                "order": MODEL_DISPLAY.get(mk, (mk, 50))[1],
                "gpu": _short_gpu(rec.get("gpu", "")),
                "depth_pct": int(rec.get("depth_pct", 87)),
                "layer_idx": int(rec.get("layer_idx", -1)),
                "n_passages": n_pass,
                "j_norm": float(rec.get("j_norm", float("nan"))),
                "j_elapsed_sec": j_sec,
                "throughput_ppm": float(tput),
                "fp32_max": float(vjp.get("fp32_max_rel_err", float("nan"))),
                "fp32_mean": float(vjp.get("fp32_mean_rel_err", float("nan"))),
                "low_max": float(low_err),
                "low_mean": float(low_mean),
                "low_dtype": low_dtype,
            }
        )
        seen_keys.add(mk)

    # Also ingest 7B VJP entries from stage0_burst_b_metrics.json if present and not already covered
    burst_b = manifests_dir / "stage0_burst_b_metrics.json"
    if burst_b.is_file():
        bm = json.loads(burst_b.read_text(encoding="utf-8"))
        for mk, vjp in bm.get("vjp_verification", {}).items():
            if mk in seen_keys or not isinstance(vjp, dict):
                continue
            low_err = vjp.get("bf16_max_rel_err", vjp.get("low_prec_max_rel_err", vjp.get("fp16_max_rel_err", float("nan"))))
            low_mean = vjp.get("bf16_mean_rel_err", vjp.get("low_prec_mean_rel_err", float("nan")))
            low_dtype = "BF16" if "bf16_max_rel_err" in vjp else _short_dtype(vjp.get("low_prec_dtype", "bf16"))
            records.append(
                {
                    "model_key": mk,
                    "display_name": _pretty_model_name(mk),
                    "order": MODEL_DISPLAY.get(mk, (mk, 60))[1],
                    "gpu": "H100/A100",
                    "depth_pct": 87,
                    "layer_idx": -1,
                    "n_passages": 128,
                    "j_norm": float(bm.get(f"{mk}_j_norm", float("nan"))),
                    "j_elapsed_sec": float("nan"),
                    "throughput_ppm": float("nan"),
                    "fp32_max": float(vjp.get("fp32_max_rel_err", float("nan"))),
                    "fp32_mean": float(vjp.get("fp32_mean_rel_err", float("nan"))),
                    "low_max": float(low_err),
                    "low_mean": float(low_mean),
                    "low_dtype": low_dtype,
                }
            )
            seen_keys.add(mk)

    return sorted(records, key=lambda r: (r["order"], r["model_key"]))


def plot_fig1_cross_family_geometry(
    align_records: Sequence[Dict[str, Any]],
    out_dir: Path,
) -> List[Path]:
    """Fig 1: Cross-family 87%-depth CKA (J vs U vs H) + Procrustes transfer cosine."""
    if not align_records:
        raise ValueError("No cross-family alignment records found for Fig 1.")

    n = len(align_records)
    fig_w = max(11.8, 2.2 * n + 5.6)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_w, 5.25), gridspec_kw={"wspace": 0.24})

    x = np.arange(n, dtype=np.float64)
    w = 0.25 if n <= 4 else 0.22
    labels = [r["label"] for r in align_records]

    # --- Panel A: Cross-Family Debiased CKA ---
    j_vals = [r["cka_j"] for r in align_records]
    u_vals = [r["cka_u"] for r in align_records]
    h_vals = [r["cka_h"] for r in align_records]

    ax1.grid(axis="y", linestyle="--", alpha=0.28, color="#888888", zorder=0)
    b1 = ax1.bar(x - w, j_vals, width=w, color=OI_BLUE, edgecolor="#FFFFFF", linewidth=0.6, label=r"$\mathrm{CKA}_J$ (Exact $J_\ell$, 87% depth)", zorder=3)
    b2 = ax1.bar(x, u_vals, width=w, color=OI_VERMILION, edgecolor="#FFFFFF", linewidth=0.6, label=r"$\mathrm{CKA}_U$ ($J=I$ Static Unembedding)", zorder=3)
    b3 = ax1.bar(x + w, h_vals, width=w, color=OI_ORANGE, edgecolor="#FFFFFF", linewidth=0.6, label=r"$\mathrm{CKA}_H$ (Static Hidden $h_\ell$)", zorder=3)
    ax1.axhline(0.70, color=OI_BLACK, linestyle="--", linewidth=1.2, label="Stage-0 Numerical Gate (0.70)", zorder=4)

    val_fs = 8.0 if n <= 3 else 7.4
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.018,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=val_fs,
                fontweight="bold",
                color="#1A1A1A",
                bbox=LABEL_HALO,
                zorder=6,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0.0, 1.07)
    ax1.set_ylabel("Debiased CKA (1,000 Held-Out Words)")
    ax1.set_title("A. Cross-Family 87%-Depth Kernel Alignment", pad=42)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=8.1,
        columnspacing=1.1,
        handlelength=1.4,
    )

    # --- Panel B: Procrustes Cross-Family Transfer Cosine ---
    orth_vals = [r["orth_cos"] for r in align_records]
    white_vals = [r["whitened_cos"] for r in align_records]
    white_etas = [r["whitened_eta"] for r in align_records]
    shuf_vals = [r["shuffled_cos"] for r in align_records]

    ax2.grid(axis="y", linestyle="--", alpha=0.28, color="#888888", zorder=0)
    p1 = ax2.bar(x - w, orth_vals, width=w, color=OI_SKY, edgecolor="#FFFFFF", linewidth=0.6, label=r"Orthogonal ($\eta = 1.0$)", zorder=3)
    p2 = ax2.bar(x, white_vals, width=w, color=OI_GREEN, edgecolor="#FFFFFF", linewidth=0.6, label=r"Shrinkage-Whitened ($\eta \geq 0.1$)", zorder=3)
    p3 = ax2.bar(x + w, shuf_vals, width=w, color=OI_BLACK, edgecolor="#FFFFFF", linewidth=0.6, label=r"Shuffled Null ($R_{\mathrm{shuf}}$)", zorder=3)

    for bar in p1:
        v = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.015,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=val_fs,
            fontweight="bold",
            color="#1A1A1A",
            bbox=LABEL_HALO,
            zorder=6,
        )
    for bar, eta in zip(p2, white_etas):
        v = bar.get_height()
        cx = bar.get_x() + bar.get_width() / 2.0
        ax2.text(
            cx,
            v + 0.015,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=val_fs,
            fontweight="bold",
            color="#1A1A1A",
            bbox=LABEL_HALO,
            zorder=6,
        )
        if np.isfinite(eta) and v >= 0.25:
            ax2.text(
                cx,
                v * 0.50,
                f"η = {eta:.2f}",
                ha="center",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color="#FFFFFF",
                rotation=90,
                zorder=5,
            )
    for bar in p3:
        v = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(v, 0.0) + 0.015,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=val_fs,
            fontweight="bold",
            color="#1A1A1A",
            zorder=6,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    max_cos = max(max(orth_vals), max(white_vals), 0.70)
    ax2.set_ylim(0.0, min(1.05, max_cos * 1.24))
    ax2.set_ylabel("Symmetric Transfer Cosine (1,000 Held-Out Words)")
    ax2.set_title("B. Procrustes Alignment vs. Shuffled Null", pad=42)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=8.1,
        columnspacing=1.1,
        handlelength=1.4,
    )

    return _save_png_and_svg(fig, out_dir, "fig1_cross_family_geometry")


def plot_fig2_theorem2_vjp_verification(
    vjp_records: Sequence[Dict[str, Any]],
    out_dir: Path,
) -> List[Path]:
    """Fig 2: Real-GPU Theorem 2 single-pass VJP error (log scale) + J_ell Frobenius norm & throughput."""
    if not vjp_records:
        raise ValueError("No Theorem 2 VJP verification manifests (`j_*_metrics.json`) found for Fig 2.")

    n = len(vjp_records)
    fig_w = max(12.0, 2.2 * n + 5.8)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_w, 5.25), gridspec_kw={"wspace": 0.30})

    x = np.arange(n, dtype=np.float64)
    w = 0.29
    gap = 0.02

    xlabels = []
    for r in vjp_records:
        l_txt = f"L{r['layer_idx']}" if r["layer_idx"] >= 0 else f"{r['depth_pct']}%"
        p_txt = f"{r['n_passages']}p" if r["n_passages"] > 0 else ""
        meta_bits = " · ".join(bit for bit in (l_txt, r["gpu"], p_txt) if bit)
        xlabels.append(f"{r['display_name']}\n({meta_bits})")

    # --- Panel A: Log-scale Relative L2 Error vs Brute-Force Autograd ---
    fp32_max = [max(r["fp32_max"], 1e-12) for r in vjp_records]
    low_max = [max(r["low_max"], 1e-12) for r in vjp_records]
    dtypes_present = sorted({r["low_dtype"] for r in vjp_records})
    low_lbl = "/".join(dtypes_present) + " Max Rel. L2 Error"

    ax1.grid(axis="y", which="major", linestyle="--", alpha=0.28, color="#888888", zorder=0)
    b_fp32 = ax1.bar(x - w / 2.0 - gap, fp32_max, width=w, color=OI_GREEN, edgecolor="#FFFFFF", linewidth=0.6, label="FP32 Max Rel. L2 Error", zorder=3)
    b_low = ax1.bar(x + w / 2.0 + gap, low_max, width=w, color=OI_BLUE, edgecolor="#FFFFFF", linewidth=0.6, label=low_lbl, zorder=3)

    ax1.axhline(1e-4, color=OI_GREEN, linestyle="--", linewidth=1.25, label=r"P0-1 FP32 Threshold ($10^{-4}$)", zorder=4)
    ax1.axhline(1e-2, color=OI_VERMILION, linestyle="-.", linewidth=1.25, label=r"P0-1 FP16/BF16 Threshold ($10^{-2}$)", zorder=4)

    ax1.set_yscale("log")
    y_min = min(1e-8, min(fp32_max) * 0.12)
    y_max = max(2.2e-1, max(low_max) * 24.0)
    ax1.set_ylim(y_min, y_max)

    for bar, v in zip(b_fp32, fp32_max):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v * 1.48,
            _fmt_sci(v),
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#1A1A1A",
            bbox=LABEL_HALO,
            zorder=6,
        )
    for bar, v in zip(b_low, low_max):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v * 1.48,
            _fmt_sci(v),
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#1A1A1A",
            bbox=LABEL_HALO,
            zorder=6,
        )

    # Clean inline threshold tags in open whitespace (zero bar or spine overlap)
    # Center FP32 gate tag strictly in the open corridor between model 0 and model 1 low-prec bars:
    # model 0 low-prec right edge = w + gap, model 1 low-prec left edge = 1 + gap -> midpoint = 0.5 + w/2 + gap
    x_fp32_tag = (0.5 + w / 2.0 + gap) if n >= 2 else -0.40
    ax1.text(
        x_fp32_tag,
        1e-4 * 1.28,
        "FP32 gate\n(1e-4)" if n >= 2 else "FP32 gate (1e-4)",
        ha="center" if n >= 2 else "left",
        va="bottom",
        fontsize=7.4,
        fontweight="bold",
        linespacing=1.15,
        color=OI_GREEN,
        bbox=LABEL_HALO,
        zorder=6,
    )
    ax1.text(
        -0.40,
        1e-2 * 1.32,
        "FP16/BF16 gate (1e-2)",
        ha="left",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=OI_VERMILION,
        bbox=LABEL_HALO,
        zorder=6,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8.4)
    ax1.set_ylabel("Relative L2 Error vs. Brute-Force Autograd")
    ax1.set_title("A. Theorem 2 Single-Pass VJP Verification (P0-1)", pad=42)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=8.0,
        columnspacing=1.0,
        handlelength=1.4,
    )

    # --- Panel B: J_ell Frobenius Norm & Extraction Throughput Summary ---
    j_norms = [r["j_norm"] if np.isfinite(r["j_norm"]) else 0.0 for r in vjp_records]
    tputs = [r["throughput_ppm"] if np.isfinite(r["throughput_ppm"]) else 0.0 for r in vjp_records]
    wall_mins = [r["j_elapsed_sec"] / 60.0 if np.isfinite(r["j_elapsed_sec"]) else float("nan") for r in vjp_records]

    ax2.grid(axis="y", linestyle="--", alpha=0.28, color="#888888", zorder=0)
    b_norm = ax2.bar(
        x - w / 2.0 - gap,
        j_norms,
        width=w,
        color=OI_SKY,
        edgecolor="#FFFFFF",
        linewidth=0.6,
        label=r"$\|J_\ell\|_F$ (Frobenius Norm)",
        zorder=3,
    )
    max_norm = max(j_norms) if any(j_norms) else 100.0
    ax2.set_ylim(0.0, max_norm * 1.28)
    ax2.set_ylabel(r"Exact Jacobian Norm $\|J_\ell\|_F$", color=OI_BLUE)
    ax2.tick_params(axis="y", colors=OI_BLUE)

    for bar, v in zip(b_norm, j_norms):
        if v > 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + max_norm * 0.022,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.1,
                fontweight="bold",
                color="#1A1A1A",
            )

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_visible(True)
    ax2_r.spines["right"].set_color("#8C5A00")
    ax2_r.spines["right"].set_linewidth(0.9)

    b_tput = ax2_r.bar(
        x + w / 2.0 + gap,
        tputs,
        width=w,
        color=OI_ORANGE,
        edgecolor="#FFFFFF",
        linewidth=0.6,
        label="Throughput (passages / min)",
        zorder=3,
    )
    max_tput = max(tputs) if any(tputs) else 10.0
    ax2_r.set_ylim(0.0, max_tput * 1.28)
    ax2_r.set_ylabel("Extraction Throughput (passages / min)", color="#8C5A00")
    ax2_r.tick_params(axis="y", colors="#8C5A00")

    for bar, v, wm in zip(b_tput, tputs, wall_mins):
        if v > 0:
            cx = bar.get_x() + bar.get_width() / 2.0
            ax2_r.text(
                cx,
                v + max_tput * 0.022,
                f"{v:.2f}/m",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#1A1A1A",
            )
            if np.isfinite(wm) and v >= max_tput * 0.25:
                ax2_r.text(
                    cx,
                    v * 0.50,
                    f"{wm:.1f} min",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold",
                    color=OI_BLACK,
                    rotation=90,
                    zorder=5,
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=8.4)
    ax2.set_title(r"B. Exact $J_\ell$ Scale & Extraction Throughput", pad=42)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        h1 + h2,
        l1 + l2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=8.1,
        columnspacing=1.1,
        handlelength=1.4,
    )

    return _save_png_and_svg(fig, out_dir, "fig2_theorem2_vjp_verification")


def _select_primary_pair(
    analysis: Optional[Dict[str, Any]],
    verdicts: Optional[Dict[str, Any]],
    requested_pair: Optional[str],
) -> Tuple[str, str, str]:
    pairs_avail: List[str] = []
    if analysis and isinstance(analysis.get("pairs"), dict):
        pairs_avail = list(analysis["pairs"].keys())
    elif verdicts and isinstance(verdicts.get("pairs"), dict):
        pairs_avail = list(verdicts["pairs"].keys())
    elif verdicts and "verdict" in verdicts:
        pairs_avail = ["qwen7b_olmo7b"]

    if not pairs_avail:
        raise ValueError("No pair results found in analysis/verdicts JSON.")

    if requested_pair and requested_pair in pairs_avail:
        chosen = requested_pair
    elif "qwen7b_olmo7b" in pairs_avail:
        chosen = "qwen7b_olmo7b"
    elif "q3b_olmo1b" in pairs_avail:
        chosen = "q3b_olmo1b"
    else:
        chosen = pairs_avail[0]

    fam_a, fam_b = "", ""
    if analysis and chosen in analysis.get("pairs", {}):
        fam_a = str(analysis["pairs"][chosen].get("fam_a", ""))
        fam_b = str(analysis["pairs"][chosen].get("fam_b", ""))
    if not fam_a or not fam_b:
        fallback = {
            "q3b_olmo1b": ("q3b", "olmo1b"),
            "q3b_smol": ("q3b", "smol"),
            "olmo1b_smol": ("olmo1b", "smol"),
            "smol_olmo1b": ("smol", "olmo1b"),
            "smol_q3b": ("smol", "q3b"),
            "qwen7b_olmo7b": ("qwen", "olmo"),
        }
        fam_a, fam_b = fallback.get(chosen, tuple(chosen.split("_", 1)) if "_" in chosen else ("qwen", "olmo"))
    return chosen, fam_a, fam_b


def plot_fig3_stage0_killgate_and_isoppl(
    analysis: Optional[Dict[str, Any]],
    verdicts: Optional[Dict[str, Any]],
    primary_pair: str,
    fam_a: str,
    fam_b: str,
    out_dir: Path,
) -> List[Path]:
    """Fig 3: Stage-0 Kill-Gate AUROC + 95% CI, Iso-PPL Residualized AUROC, and LRT -log10(p)."""
    fa_lbl = FAMILY_LABEL.get(fam_a, fam_a)
    fb_lbl = FAMILY_LABEL.get(fam_b, fam_b)

    # Gather Panel A (overall frozen gate AUROC + 95% CI)
    panel_a_rows: List[Tuple[str, float, float, float, str]] = []
    if analysis and primary_pair in analysis.get("pairs", {}):
        pdata = analysis["pairs"][primary_pair]["methods"]
        specs = [
            ("S_C3a_doc_ks_lift", r"Tier 1: $S_{C3a}$ (Doc-KS-Lift)", OI_BLUE),
            ("S_C3a_vs_hL", r"Tier 1: $S_{C3a}$ vs. $h_L$", OI_BLUE),
            ("S_C1_orth", r"Tier 2: $S_{C1}$ (Orth. Procrustes)", OI_GREEN),
            ("S_C1_whitened", r"Tier 2: $S_{C1}$ (Whitened $\eta\geq 0.1$)", OI_SKY),
            ("S_C3b_local_gram", r"Tier 2: $S_{C3b}$ (Local-Gram)", OI_SKY),
            ("K_U_h_L_logit_cov", r"Ctrl: Final-Layer Logit-Cov ($K_{U,h_L}$)", OI_ORANGE),
            ("K_U_h_ell_J_eq_I", r"Ctrl: Static Unembedding ($J=I$)", OI_VERMILION),
            ("H_space_procrustes", r"Ctrl: Static $H$-Space Procrustes", OI_ORANGE),
            ("S_C1_rshuf", r"Null: Shuffled Procrustes ($R_{\mathrm{shuf}}$)", OI_BLACK),
            (f"Binoculars_{fam_a}", f"SOTA: Binoculars ({fa_lbl})", OI_PURPLE),
            (f"Binoculars_{fam_b}", f"SOTA: Binoculars ({fb_lbl})", OI_PURPLE),
            (f"FastDetectGPT_{fam_a}", f"SOTA: Fast-DetectGPT ({fa_lbl})", OI_PURPLE),
            (f"DivEye_{fam_a}", f"SOTA: DivEye ({fa_lbl})", OI_PURPLE),
            (f"LAPD_{fam_a}", f"SOTA: LAPD ({fa_lbl})", OI_PURPLE),
            (f"PPL_{fam_a}", f"Baseline: Perplexity ({fa_lbl})", OI_PURPLE),
        ]
        for k, lbl, col in specs:
            if k in pdata and np.isfinite(pdata[k].get("auroc", float("nan"))):
                a = float(pdata[k]["auroc"])
                ci = pdata[k].get("auroc_ci95", [a, a])
                lo = float(ci[0]) if np.isfinite(ci[0]) else a
                hi = float(ci[1]) if np.isfinite(ci[1]) else a
                panel_a_rows.append((lbl, a, max(0.0, a - lo), max(0.0, hi - a), col))
    elif verdicts:
        # Fallback if only verdicts JSON is supplied without analysis JSON
        v_obj = (
            verdicts["pairs"][primary_pair]["verdict"]
            if "pairs" in verdicts and primary_pair in verdicts["pairs"]
            else verdicts.get("verdict", {})
        )
        t1 = v_obj.get("tier1_S_C3a", {})
        t2 = v_obj.get("tier2_S_C1", {})
        ctrls = v_obj.get("controls_gate", {})
        for lbl, val, col in [
            (r"Tier 1: $S_{C3a}$ (Doc-KS-Lift)", t1.get("gate_auroc"), OI_BLUE),
            (r"Tier 2: $S_{C1}$ (Orth. Procrustes)", t2.get("gate_auroc"), OI_GREEN),
            (r"Ctrl: Final-Layer Logit-Cov ($K_{U,h_L}$)", ctrls.get("ku_hL_cka_auroc"), OI_ORANGE),
            (r"Ctrl: Static Unembedding ($J=I$)", ctrls.get("j_eq_i_auroc"), OI_VERMILION),
            (r"Ctrl: Static $H$-Space Procrustes", ctrls.get("h_space_auroc"), OI_ORANGE),
            (r"Null: Shuffled Procrustes ($R_{\mathrm{shuf}}$)", t2.get("null_auroc"), OI_BLACK),
        ]:
            if val is not None and np.isfinite(val):
                panel_a_rows.append((lbl, float(val), 0.0, 0.0, col))

    # Gather Panel B (Iso-PPL ESL-vs-AI Residualized AUROC) & Panel C (LRT -log10(p))
    iso_rows: List[Tuple[str, float, float, float, float, float, str]] = []
    iso_specs = [
        ("S_C3a_doc_ks_lift", r"Tier 1: $S_{C3a}$", OI_BLUE),
        ("S_C1_orth", r"Tier 2: $S_{C1}$", OI_GREEN),
        ("K_U_h_L_logit_cov", r"Logit-Cov ($K_{U,h_L}$)", OI_ORANGE),
        ("K_U_h_ell_J_eq_I", r"Static $U$ ($J=I$)", OI_VERMILION),
        ("H_space_procrustes", r"Static $H$-Space", OI_SKY),
        ("S_C1_rshuf", r"Null ($R_{\mathrm{shuf}}$)", OI_BLACK),
    ]
    if analysis and primary_pair in analysis.get("pairs", {}):
        riso = analysis["pairs"][primary_pair].get("residualization_iso_ppl", {})
        rfg = analysis["pairs"][primary_pair].get("residualization_full_gate", {})
        src = riso if riso else rfg
        use_iso_keys = bool(riso)
        for k, lbl, col in iso_specs:
            if k not in src:
                continue
            r = src[k]
            auc_key = "iso_resid_auroc" if use_iso_keys else "full_gate_resid_auroc"
            ci_key = "iso_resid_auroc_ci95" if use_iso_keys else "full_gate_resid_auroc_ci95"
            p_key = "iso_lrt_p" if use_iso_keys else "full_gate_lrt_p"
            nlp_key = "iso_neg_log10_p" if use_iso_keys else "full_gate_neg_log10_p"
            a = float(r.get(auc_key, float("nan")))
            if not np.isfinite(a):
                continue
            ci = r.get(ci_key, [a, a])
            lo = float(ci[0]) if (len(ci) == 2 and np.isfinite(ci[0])) else a
            hi = float(ci[1]) if (len(ci) == 2 and np.isfinite(ci[1])) else a
            pval = float(r.get(p_key, 1.0))
            nlp = float(r.get(nlp_key, -math.log10(max(pval, 1e-300))))
            iso_rows.append((lbl, a, max(0.0, a - lo), max(0.0, hi - a), nlp, pval, col))
    elif verdicts:
        v_obj = (
            verdicts["pairs"][primary_pair]["verdict"]
            if "pairs" in verdicts and primary_pair in verdicts["pairs"]
            else verdicts.get("verdict", {})
        )
        for key, lbl, col in (("tier1_S_C3a", r"Tier 1: $S_{C3a}$", OI_BLUE), ("tier2_S_C1", r"Tier 2: $S_{C1}$", OI_GREEN)):
            t = v_obj.get(key, {})
            if "iso_resid_auroc" in t and np.isfinite(t["iso_resid_auroc"]):
                pv = float(t.get("iso_lrt_p", 1.0))
                iso_rows.append((lbl, float(t["iso_resid_auroc"]), 0.0, 0.0, -math.log10(max(pv, 1e-300)), pv, col))

    if not panel_a_rows:
        raise ValueError("No leaderboard data available for Fig 3.")

    fig = plt.figure(figsize=(13.8, 7.2))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.28, 1.0], height_ratios=[1.0, 1.0], wspace=0.40, hspace=0.46)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    pair_inline = _pretty_pair_inline(primary_pair)

    # --- Panel A: Frozen Gate AUROC Leaderboard ---
    ya = np.arange(len(panel_a_rows))[::-1]
    aucs = [r[1] for r in panel_a_rows]
    err_lo = [r[2] for r in panel_a_rows]
    err_hi = [r[3] for r in panel_a_rows]
    cols = [r[4] for r in panel_a_rows]

    ax_a.grid(axis="x", linestyle="--", alpha=0.28, color="#888888", zorder=0)
    ax_a.barh(ya, aucs, color=cols, alpha=0.90, height=0.68, edgecolor="#FFFFFF", linewidth=0.5, zorder=3)
    if any(e > 0 for e in err_lo + err_hi):
        ax_a.errorbar(aucs, ya, xerr=[err_lo, err_hi], fmt="none", ecolor=OI_BLACK, elinewidth=1.05, capsize=2.4, zorder=4)
    ax_a.axvline(0.50, color=OI_BLACK, linestyle=":", linewidth=1.0, zorder=2)
    ax_a.axvline(0.72, color=OI_VERMILION, linestyle="--", linewidth=1.2, zorder=2)

    for yi, a, hi in zip(ya, aucs, err_hi):
        ax_a.text(min(a + hi + 0.014, 1.03), yi, f"{a:.3f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#1A1A1A", bbox=LABEL_HALO, zorder=6)

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([r[0] for r in panel_a_rows], fontsize=8.4)
    ax_a.set_xlim(0.35, 1.13)
    ax_a.set_xlabel("Frozen Out-of-Sample Gate AUROC (95% Cluster-Bootstrap CI)")
    ax_a.set_title(f"A. Stage-0 Gate Leaderboard ({pair_inline})", pad=38)

    cat_handles = [
        mpatches.Patch(color=OI_BLUE, label="Tier 1"),
        mpatches.Patch(color=OI_GREEN, label="Tier 2"),
        mpatches.Patch(color=OI_ORANGE, label="Controls"),
        mpatches.Patch(color=OI_BLACK, label="Null"),
        mpatches.Patch(color=OI_PURPLE, label="Late-2026 SOTA"),
        plt.Line2D([0], [0], color=OI_VERMILION, linestyle="--", lw=1.2, label="Gate 1 (0.72)"),
    ]
    ax_a.legend(
        handles=cat_handles,
        loc="lower center",
        bbox_to_anchor=(0.48, 1.01),
        ncol=3,
        frameon=False,
        fontsize=7.9,
        columnspacing=0.9,
        handlelength=1.2,
    )

    # --- Panel B: Iso-PPL ESL-vs-AI Residualized AUROC ---
    if iso_rows:
        yb = np.arange(len(iso_rows))[::-1]
        r_aucs = [r[1] for r in iso_rows]
        r_lo = [r[2] for r in iso_rows]
        r_hi = [r[3] for r in iso_rows]
        r_cols = [r[6] for r in iso_rows]

        ax_b.grid(axis="x", linestyle="--", alpha=0.28, color="#888888", zorder=0)
        ax_b.barh(yb, r_aucs, color=r_cols, alpha=0.90, height=0.62, edgecolor="#FFFFFF", linewidth=0.5, zorder=3)
        if any(e > 0 for e in r_lo + r_hi):
            ax_b.errorbar(r_aucs, yb, xerr=[r_lo, r_hi], fmt="none", ecolor=OI_BLACK, elinewidth=1.0, capsize=2.2, zorder=4)
        ax_b.axvline(0.50, color=OI_BLACK, linestyle=":", linewidth=1.0, zorder=2)
        ax_b.axvline(0.58, color=OI_VERMILION, linestyle="--", linewidth=1.2, label="Gate 2 Floor (0.58)", zorder=2)

        for yi, a, hi in zip(yb, r_aucs, r_hi):
            ax_b.text(min(a + hi + 0.015, 1.02), yi, f"{a:.3f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#1A1A1A", bbox=LABEL_HALO, zorder=6)

        ax_b.set_yticks(yb)
        ax_b.set_yticklabels([r[0] for r in iso_rows], fontsize=8.4)
        ax_b.set_xlim(0.35, 1.13)
        ax_b.set_xlabel("Spline-Residualized AUROC (Scalar Stack Removed)")
        ax_b.set_title("B. Iso-PPL ESL-vs-AI Residualized AUROC", pad=22)
        ax_b.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.9, edgecolor="#CCCCCC", fontsize=7.8)

        # --- Panel C: Nested Logistic LRT -log10(p) ---
        nlps = [r[4] for r in iso_rows]
        pvals = [r[5] for r in iso_rows]
        ax_c.grid(axis="x", linestyle="--", alpha=0.28, color="#888888", zorder=0)
        ax_c.barh(yb, nlps, color=r_cols, alpha=0.90, height=0.62, edgecolor="#FFFFFF", linewidth=0.5, zorder=3)
        ax_c.axvline(2.0, color=OI_VERMILION, linestyle="--", linewidth=1.2, label=r"Gate 2 ($p < 0.01$)", zorder=4)

        max_nlp = max(max(nlps), 3.0)
        ax_c.set_xlim(0.0, max_nlp * 1.42)
        for yi, v, pv in zip(yb, nlps, pvals):
            p_str = f"{pv:.1e}" if pv < 1e-3 else f"{pv:.3f}"
            ax_c.text(v + max_nlp * 0.025, yi, f"{v:.2f} (p={p_str})", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#1A1A1A", bbox=LABEL_HALO, zorder=6)

        ax_c.set_yticks(yb)
        ax_c.set_yticklabels([r[0] for r in iso_rows], fontsize=8.4)
        ax_c.set_xlabel(r"Nested Logistic LRT $-\log_{10}(p)$")
        ax_c.set_title("C. Iso-PPL Nested Logistic LRT Significance", pad=16)
        ax_c.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", framealpha=0.9, edgecolor="#CCCCCC", fontsize=7.8)
    else:
        ax_b.axis("off")
        ax_c.axis("off")

    return _save_png_and_svg(fig, out_dir, "fig3_stage0_killgate_and_isoppl")


def plot_fig4_esl_fpr_and_strata(
    analysis: Dict[str, Any],
    primary_pair: str,
    fam_a: str,
    out_dir: Path,
) -> List[Path]:
    """Fig 4: Zero-peeking native 1% FPR transfer -> realized ESL FPR + per-stratum AI AUROC."""
    pdata = analysis["pairs"][primary_pair]["methods"]
    pick_specs = [
        ("S_C3a_doc_ks_lift", r"$S_{C3a}$"),
        ("S_C1_orth", r"$S_{C1}$"),
        ("K_U_h_L_logit_cov", r"$K_{U,h_L}$"),
        ("K_U_h_ell_J_eq_I", r"$J=I$"),
        ("H_space_procrustes", r"$H$-Space"),
        (f"Binoculars_{fam_a}", "Binoculars"),
        (f"FastDetectGPT_{fam_a}", "Fast-Detect"),
        (f"DivEye_{fam_a}", "DivEye"),
        (f"PPL_{fam_a}", "Perplexity"),
    ]
    pick = [(k, lbl) for k, lbl in pick_specs if k in pdata]
    if not pick:
        raise ValueError("No matching detector methods found in analysis JSON for Fig 4.")

    n = len(pick)
    fig_w = max(12.6, 1.05 * n + 4.8)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_w, 5.25), gridspec_kw={"wspace": 0.24})

    x = np.arange(n, dtype=np.float64)
    xlabels = [lbl for _, lbl in pick]
    pair_inline = _pretty_pair_inline(primary_pair)

    # --- Panel A: Native-Calibrated 1% FPR Transfer -> Realized ESL FPR ---
    fpr_nat = [pdata[k].get("ood_fpr_native_at_dev1pct", float("nan")) * 100.0 for k, _ in pick]
    fpr_esl = [pdata[k].get("ood_fpr_esl_at_dev1pct", float("nan")) * 100.0 for k, _ in pick]
    fpr_nat_clean = [v if np.isfinite(v) else 0.0 for v in fpr_nat]
    fpr_esl_clean = [v if np.isfinite(v) else 0.0 for v in fpr_esl]

    w1 = 0.34
    ax1.grid(axis="y", linestyle="--", alpha=0.28, color="#888888", zorder=0)
    bn = ax1.bar(x - w1 / 2.0, fpr_nat_clean, width=w1, color=OI_BLUE, edgecolor="#FFFFFF", linewidth=0.5, label="Realized Native Human FPR (%)", zorder=3)
    be = ax1.bar(x + w1 / 2.0, fpr_esl_clean, width=w1, color=OI_VERMILION, edgecolor="#FFFFFF", linewidth=0.5, label="Realized ESL Human FPR (%)", zorder=3)
    ax1.axhline(1.0, color=OI_GREEN, linestyle="--", linewidth=1.2, label="Calibrated Target (1.0%)", zorder=4)
    ax1.axhline(3.0, color=OI_BLACK, linestyle=":", linewidth=1.3, label="K5 ESL Fairness Cap (3.0%)", zorder=4)

    max_fpr = max(max(fpr_nat_clean, default=0.0), max(fpr_esl_clean, default=0.0), 4.0)
    ax1.set_ylim(0.0, max_fpr * 1.26)
    for bar, v in zip(bn, fpr_nat):
        if np.isfinite(v):
            ax1.text(bar.get_x() + bar.get_width() / 2.0, v + max_fpr * 0.022, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1A1A1A", bbox=LABEL_HALO, zorder=6)
    for bar, v in zip(be, fpr_esl):
        if np.isfinite(v):
            ax1.text(bar.get_x() + bar.get_width() / 2.0, v + max_fpr * 0.022, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1A1A1A", bbox=LABEL_HALO, zorder=6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, rotation=24, ha="right", fontsize=8.4)
    ax1.set_ylabel("Realized False Positive Rate (%)")
    ax1.set_title(f"A. Native 1% Threshold Transfer ({pair_inline})", pad=42)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.9,
        columnspacing=1.0,
        handlelength=1.4,
    )

    # --- Panel B: Per-Stratum AI AUROC (Clean, Paraphrased, Frontier/Chat vs ESL Human) ---
    s_clean = [pdata[k].get("strata", {}).get("clean_ai_vs_esl_hum", float("nan")) for k, _ in pick]
    s_para = [pdata[k].get("strata", {}).get("paraphrase_ai_vs_esl_hum", float("nan")) for k, _ in pick]
    s_front = [pdata[k].get("strata", {}).get("frontier_chat_ai_vs_esl_hum", float("nan")) for k, _ in pick]

    w2 = 0.25
    ax2.grid(axis="y", linestyle="--", alpha=0.28, color="#888888", zorder=0)
    sc = ax2.bar(x - w2, [v if np.isfinite(v) else 0.0 for v in s_clean], width=w2, color=OI_SKY, edgecolor="#FFFFFF", linewidth=0.5, label="Clean AI vs. ESL", zorder=3)
    sp = ax2.bar(x, [v if np.isfinite(v) else 0.0 for v in s_para], width=w2, color=OI_ORANGE, edgecolor="#FFFFFF", linewidth=0.5, label="Paraphrased AI vs. ESL", zorder=3)
    sf = ax2.bar(x + w2, [v if np.isfinite(v) else 0.0 for v in s_front], width=w2, color=OI_PURPLE, edgecolor="#FFFFFF", linewidth=0.5, label="Frontier/Chat AI vs. ESL", zorder=3)
    ax2.axhline(0.50, color=OI_BLACK, linestyle=":", linewidth=1.1, label="Chance (0.50)", zorder=4)

    for bars, vals in ((sc, s_clean), (sp, s_para), (sf, s_front)):
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.015,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                    color="#1A1A1A",
                    rotation=90 if n >= 8 else 0,
                    bbox=LABEL_HALO,
                    zorder=6,
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, rotation=24, ha="right", fontsize=8.4)
    ax2.set_ylim(0.30, 1.12 if n >= 8 else 1.07)
    ax2.set_ylabel("AUROC vs. ESL Human Essays")
    ax2.set_title("B. Per-Stratum AI Detection vs. ESL Human", pad=42)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=7.9,
        columnspacing=1.0,
        handlelength=1.4,
    )

    return _save_png_and_svg(fig, out_dir, "fig4_esl_fpr_and_strata")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate Okabe-Ito 300 DPI PNG + SVG publication figures for ORTHOGAUGE v1.1."
    )
    ap.add_argument("--manifests-dir", default="results/manifests", help="Directory with live JSON manifests.")
    ap.add_argument("--out-dir", default="paper/figures", help="Directory for output PNG (300 DPI) and SVG figures.")
    ap.add_argument(
        "--analysis-json",
        "--synth-json",
        dest="analysis_json",
        default=None,
        help="Optional output JSON from analyze_stage0_results.py (triggers Figs 3 and 4).",
    )
    ap.add_argument(
        "--verdicts-json",
        default=None,
        help="Optional Stage-0 Kill-Gate verdicts JSON (triggers Fig 3 and augments Fig 1/2 if present).",
    )
    ap.add_argument("--primary-pair", default=None, help="Primary pair key for Figs 3-4 (auto-detected if omitted).")
    ap.add_argument("--fam-a", default=None, help="Override family A short prefix (auto-detected if omitted).")
    ap.add_argument("--fam-b", default=None, help="Override family B short prefix (auto-detected if omitted).")
    args = ap.parse_args()

    manifests_dir = Path(args.manifests_dir)
    out_dir = Path(args.out_dir)

    analysis = json.loads(Path(args.analysis_json).read_text(encoding="utf-8")) if args.analysis_json else None
    verdicts = json.loads(Path(args.verdicts_json).read_text(encoding="utf-8")) if args.verdicts_json else None

    created: List[Path] = []

    # Fig 1: Always generated from live alignment manifests when available
    align_records = load_alignment_records(manifests_dir, verdicts=verdicts)
    if align_records:
        created.extend(plot_fig1_cross_family_geometry(align_records, out_dir))
    else:
        print(f"Skipping Fig 1: no alignment manifests found in {manifests_dir}")

    # Fig 2: Always generated from live j_*_metrics.json manifests when available
    vjp_records = load_vjp_and_j_records(manifests_dir)
    if vjp_records:
        created.extend(plot_fig2_theorem2_vjp_verification(vjp_records, out_dir))
    else:
        print(f"Skipping Fig 2: no j_*_metrics.json manifests found in {manifests_dir}")

    # Fig 3: Triggered automatically when --analysis-json or --verdicts-json is provided
    if analysis is not None or verdicts is not None:
        primary_pair, auto_fa, auto_fb = _select_primary_pair(analysis, verdicts, args.primary_pair)
        fam_a = args.fam_a or auto_fa
        fam_b = args.fam_b or auto_fb
        created.extend(
            plot_fig3_stage0_killgate_and_isoppl(analysis, verdicts, primary_pair, fam_a, fam_b, out_dir)
        )
        # Fig 4: Triggered automatically when --analysis-json is provided
        if analysis is not None:
            created.extend(plot_fig4_esl_fpr_and_strata(analysis, primary_pair, fam_a, out_dir))

    print(f"Generated {len(created)} publication figure file(s) in {out_dir}:")
    for p in created:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
