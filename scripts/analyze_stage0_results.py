"""Stage-5 Statistical Synthesis, Deep Confound Audit & GFM Table Exporter for ORTHOGAUGE.

Supports BOTH small 3-family triangle parquets (`stage0_3family_scores_600.parquet`, per-pair
`stage0_pair_*_scores_600.parquet`, `stage0_t4_scores_600.parquet`) AND 7B pair parquets
(`stage0_scores_600.parquet`, `stage1_*`), merging multiple per-pair parquets passed via
repeatable `--scores-parquet` or `--scores-dir` directory scan.

Produces publication-grade statistical analysis:
  - 10,000-resample cluster-bootstrap 95 pct CIs (exact cluster-level Mann-Whitney U vectorization,
    configurable via `--n-boot`, grouped by `group_id`)
  - Paired DeLong tests + Holm-Bonferroni family-wise adjusted p-values
  - Cubic-spline residualized AUROC (with cluster-bootstrap 95 pct CI) + nested Logistic LRT
    on BOTH the full frozen gate fold AND the Iso-Perplexity ESL-vs-AI matched slice
  - Zero-peeking native-calibrated 1 pct FPR threshold transfer -> realized Native & ESL FPR
  - Per-stratum AI AUROC breakdown (`clean_ai`, `paraphrase_ai`, `frontier_chat_ai` vs all/ESL/native human)
  - Exports JSON summary + companion SHA-256 manifest AND optional clean GFM Markdown tables
    (`--out-tables-md`) with zero unescaped pipes or bare percent hazards.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import pandas as pd

from orthogauge.data import assert_group_disjoint_splits, write_sha256_manifest
from orthogauge.stats import (
    cluster_bootstrap_ci,
    compute_auroc,
    compute_pauroc,
    compute_tpr_at_fpr,
    cubic_spline_residualize,
    holm_bonferroni,
    nested_logistic_lrt,
    paired_delong_test,
)


KNOWN_PAIR_FAMILIES: Dict[str, Tuple[str, str]] = {
    "q3b_olmo1b": ("q3b", "olmo1b"),
    "q3b_smol": ("q3b", "smol"),
    "olmo1b_smol": ("olmo1b", "smol"),
    "smol_olmo1b": ("smol", "olmo1b"),
    "smol_q3b": ("smol", "q3b"),
    "qwen7b_olmo7b": ("qwen", "olmo"),
    "qwen_olmo": ("qwen", "olmo"),
    "qwen7b_mistral7b": ("qwen", "mistral"),
    "olmo7b_mistral7b": ("olmo", "mistral"),
}

PAIR_PRETTY_NAMES: Dict[str, str] = {
    "q3b_olmo1b": "Qwen2.5-3B vs OLMo-2-1B",
    "q3b_smol": "Qwen2.5-3B vs SmolLM2-1.7B",
    "olmo1b_smol": "OLMo-2-1B vs SmolLM2-1.7B",
    "smol_olmo1b": "SmolLM2-1.7B vs OLMo-2-1B",
    "smol_q3b": "SmolLM2-1.7B vs Qwen2.5-3B",
    "qwen7b_olmo7b": "Qwen2.5-7B vs OLMo-2-7B",
    "qwen_olmo": "Qwen2.5-7B vs OLMo-2-7B",
    "qwen7b_mistral7b": "Qwen2.5-7B vs Mistral-7B",
    "olmo7b_mistral7b": "OLMo-2-7B vs Mistral-7B",
}

UNPREFIXED_PAIR_COLUMNS = {
    "s_c1",
    "s_c1_ab",
    "s_c1_ba",
    "s_c1_whitened",
    "s_c1_rshuf",
    "s_c1_unproj",
    "s_c1_single_tok",
    "s_c3b_local_gram",
    "s_c3a",
    "s_c3a_shuf",
    "s_c3a_vs_hL",
    "ks_cka",
    "ku_hl_cka",
    "ku_hL_cka",
    "ks_shuf_cka",
    "h_space_cos",
    "n_valid_spans",
    "n_single_tok_spans",
    "fertility_ratio",
    "is_iso_ppl_esl_vs_ai",
    "is_iso_ppl",
}

METADATA_COLUMNS = {
    "doc_id",
    "group_id",
    "split",
    "label",
    "pilot_stratum",
    "corpus",
    "domain",
    "model",
    "strategy",
    "attack",
    "cefr",
    "text",
}


def orient_from_dev(y_dev: np.ndarray, s_dev: np.ndarray) -> int:
    auc = compute_auroc(y_dev, s_dev)
    return 1 if (not np.isfinite(auc) or auc >= 0.5) else -1


def exact_cluster_bootstrap_auroc_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: Sequence[Any],
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261204,
) -> Dict[str, float]:
    """Exact cluster-bootstrap 95 pct CI for AUROC via cluster-level Mann-Whitney U matrix.

    Mathematically identical to resampling clusters with replacement and calling
    `roc_auc_score` on every replicate, while executing 10,000 resamples in milliseconds.
    Falls back to `cluster_bootstrap_ci` if cluster cardinality exceeds dense matrix budget.
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups)
    mask = np.isfinite(s)
    y, s, g = y[mask], s[mask], g[mask]

    point = compute_auroc(y, s)
    if not np.isfinite(point) or len(y) < 4 or n_boot <= 0:
        return {"point": float(point), "ci_low": float("nan"), "ci_high": float("nan")}

    _, inv = np.unique(g, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    pos_mask = y == 1
    neg_mask = y == 0
    if not np.any(pos_mask) or not np.any(neg_mask):
        return {"point": float(point), "ci_low": float("nan"), "ci_high": float("nan")}

    pos_clusters = np.unique(inv[pos_mask])
    neg_clusters = np.unique(inv[neg_mask])
    k_pos = len(pos_clusters)
    k_neg = len(neg_clusters)

    # Dense cluster-pair concordance matrix is tiny for Stage-0 (<= 400 clusters)
    if k_pos * k_neg > 4_000_000:
        return cluster_bootstrap_ci(y, s, g, compute_auroc, n_boot=n_boot, alpha=alpha, seed=seed)

    pos_c_to_col = np.full(n_clusters, -1, dtype=np.int64)
    pos_c_to_col[pos_clusters] = np.arange(k_pos, dtype=np.int64)
    neg_c_to_col = np.full(n_clusters, -1, dtype=np.int64)
    neg_c_to_col[neg_clusters] = np.arange(k_neg, dtype=np.int64)

    s_pos = s[pos_mask]
    s_neg = s[neg_mask]
    c_pos = pos_c_to_col[inv[pos_mask]]
    c_neg = neg_c_to_col[inv[neg_mask]]

    cnt_pos = np.bincount(c_pos, minlength=k_pos).astype(np.float64)
    cnt_neg = np.bincount(c_neg, minlength=k_neg).astype(np.float64)

    # Build exact cluster-by-cluster concordance sum matrix A[cp, cn]
    # A[cp, cn] = sum_{p in cp, n in cn} (1_{s_p > s_n} + 0.5 * 1_{s_p == s_n})
    psi = (s_pos[:, None] > s_neg[None, :]).astype(np.float64) + 0.5 * (
        s_pos[:, None] == s_neg[None, :]
    ).astype(np.float64)

    # Aggregate rows by pos cluster, then columns by neg cluster
    a_tmp = np.zeros((k_pos, len(s_neg)), dtype=np.float64)
    np.add.at(a_tmp, c_pos, psi)
    a_mat = np.zeros((k_pos, k_neg), dtype=np.float64)
    np.add.at(a_mat.T, c_neg, a_tmp.T)

    rng = np.random.default_rng(seed)
    probs = np.full(n_clusters, 1.0 / n_clusters, dtype=np.float64)
    chunk_size = min(2500, n_boot)
    boot_vals: List[np.ndarray] = []
    remaining = n_boot
    while remaining > 0:
        bs = min(chunk_size, remaining)
        w = rng.multinomial(n_clusters, probs, size=bs).astype(np.float64)
        w_pos = w[:, pos_clusters]  # [bs, k_pos]
        w_neg = w[:, neg_clusters]  # [bs, k_neg]
        tot_pos = w_pos @ cnt_pos
        tot_neg = w_neg @ cnt_neg
        denom = tot_pos * tot_neg
        valid = denom > 0.0
        if np.any(valid):
            num = np.einsum("bi,ij,bj->b", w_pos[valid], a_mat, w_neg[valid], optimize=True)
            boot_vals.append(num / denom[valid])
        remaining -= bs

    if not boot_vals:
        return {"point": float(point), "ci_low": float("nan"), "ci_high": float("nan")}

    all_vals = np.concatenate(boot_vals)
    lo = float(np.quantile(all_vals, alpha / 2.0))
    hi = float(np.quantile(all_vals, 1.0 - alpha / 2.0))
    return {"point": float(point), "ci_low": lo, "ci_high": hi}


def _neg_log10_p(p_val: float) -> float:
    if not np.isfinite(p_val):
        return float("nan")
    return float(-math.log10(max(float(p_val), 1e-300)))


def _detect_scalar_families(df: pd.DataFrame) -> List[str]:
    fams: List[str] = []
    for col in df.columns:
        if "__" in col:
            continue
        if col.endswith("_neg_nll"):
            fams.append(col[: -len("_neg_nll")])
    return sorted(set(fams))


def _resolve_pair_families(df: pd.DataFrame, pair_tag: str) -> Optional[Tuple[str, str]]:
    scalar_fams = set(_detect_scalar_families(df))
    if pair_tag in KNOWN_PAIR_FAMILIES:
        fa, fb = KNOWN_PAIR_FAMILIES[pair_tag]
        if fa in scalar_fams and fb in scalar_fams:
            return fa, fb
        # Check alternate 7B naming (e.g. qwen7b vs qwen)
        alt_a = fa.replace("7b", "") if fa.endswith("7b") else f"{fa}7b"
        alt_b = fb.replace("7b", "") if fb.endswith("7b") else f"{fb}7b"
        ra = fa if fa in scalar_fams else (alt_a if alt_a in scalar_fams else fa)
        rb = fb if fb in scalar_fams else (alt_b if alt_b in scalar_fams else fb)
        return ra, rb

    # Dynamic split against known scalar family prefixes
    for fa in sorted(scalar_fams, key=len, reverse=True):
        prefix = f"{fa}_"
        if pair_tag.startswith(prefix):
            fb = pair_tag[len(prefix) :]
            if fb in scalar_fams:
                return fa, fb
    return None


def _detect_unprefixed_pair(df: pd.DataFrame) -> Optional[Tuple[str, str, str]]:
    if "s_c1" not in df.columns and "s_c3a" not in df.columns:
        return None
    fams = _detect_scalar_families(df)
    fam_set = set(fams)
    if {"qwen", "olmo"} <= fam_set:
        return "qwen7b_olmo7b", "qwen", "olmo"
    if {"qwen7b", "olmo7b"} <= fam_set:
        return "qwen7b_olmo7b", "qwen7b", "olmo7b"
    if {"smol", "q3b"} <= fam_set:
        return "smol_q3b", "smol", "q3b"
    if {"q3b", "olmo1b"} <= fam_set:
        return "q3b_olmo1b", "q3b", "olmo1b"
    if {"smol", "olmo1b"} <= fam_set:
        return "smol_olmo1b", "smol", "olmo1b"
    if len(fams) >= 2:
        return f"{fams[0]}_{fams[1]}", fams[0], fams[1]
    return None


def discover_pairs(df: pd.DataFrame) -> List[Tuple[str, str, str, str]]:
    """Return list of `(pair_key, col_prefix_tag, fam_a, fam_b)` discovered in DataFrame."""
    found: List[Tuple[str, str, str, str]] = []
    seen_keys: set[str] = set()

    # 1. Prefixed pair columns `<ptag>__s_c1` or `<ptag>__s_c3a`
    prefixed_tags: List[str] = []
    for col in df.columns:
        m = re.match(r"^([A-Za-z0-9_]+)__(?:s_c1|s_c3a)$", col)
        if m and m.group(1) not in prefixed_tags:
            prefixed_tags.append(m.group(1))

    for ptag in prefixed_tags:
        resolved = _resolve_pair_families(df, ptag)
        if resolved is None:
            continue
        fa, fb = resolved
        if ptag not in seen_keys:
            found.append((ptag, ptag, fa, fb))
            seen_keys.add(ptag)

    # 2. Unprefixed pair columns (`s_c1` / `s_c3a`)
    unp = _detect_unprefixed_pair(df)
    if unp is not None:
        pkey, fa, fb = unp
        if pkey not in seen_keys:
            found.append((pkey, "", fa, fb))
            seen_keys.add(pkey)

    return found


def _canonical_row_keys(df: pd.DataFrame) -> pd.Series:
    if "doc_id" in df.columns and df["doc_id"].nunique(dropna=False) == len(df):
        return df["doc_id"].astype(str)
    parts = [df["group_id"].astype(str), df["split"].astype(str), df["label"].astype(str)]
    if "pilot_stratum" in df.columns:
        parts.append(df["pilot_stratum"].astype(str))
    if "text" in df.columns:
        # Prefix+length fingerprint distinguishes paired rows sharing group_id
        parts.append(df["text"].astype(str).str.slice(0, 80) + ":" + df["text"].astype(str).str.len().astype(str))
    key = parts[0]
    for p in parts[1:]:
        key = key + "||" + p
    if key.nunique(dropna=False) < len(df):
        # Disambiguate any exact duplicates deterministically by occurrence rank
        occ = key.groupby(key).cumcount().astype(str)
        key = key + "#" + occ
    return key


def _prefix_unprefixed_pair_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert unprefixed pair columns (`s_c1`, `is_iso_ppl_esl_vs_ai`, ...) to `<pair>__<col>` before merge."""
    unp = _detect_unprefixed_pair(df)
    if unp is None:
        return df
    pkey, _, _ = unp
    rename_map: Dict[str, str] = {}
    for col in df.columns:
        if col in UNPREFIXED_PAIR_COLUMNS:
            target = "is_iso_ppl" if col in ("is_iso_ppl_esl_vs_ai", "is_iso_ppl") else col
            new_name = f"{pkey}__{target}"
            if new_name not in df.columns:
                rename_map[col] = new_name
    return df.rename(columns=rename_map) if rename_map else df


def load_and_group_parquets(paths: Sequence[Path]) -> List[Tuple[List[str], pd.DataFrame]]:
    """Load one or more scored parquets, merging those with identical document keys cleanly.

    Returns a list of `(source_names, merged_df)` groups. Multiple per-pair parquets sharing the
    same 600-doc pilot keys are merged into one wide DataFrame without clobbering unprefixed columns.
    Parquets with disjoint document sets (e.g. pilot vs full spine) are kept in separate groups.
    """
    groups: List[Dict[str, Any]] = []
    for p in paths:
        df = pd.read_parquet(p).reset_index(drop=True)
        if "split" not in df.columns or "label" not in df.columns or "group_id" not in df.columns:
            continue
        assert_group_disjoint_splits(df, split_col="split", group_col="group_id")
        keys = _canonical_row_keys(df)
        key_set = frozenset(keys.tolist())

        matched_grp = None
        for grp in groups:
            if grp["n_rows"] == len(df) and grp["key_set"] == key_set:
                matched_grp = grp
                break

        if matched_grp is None:
            groups.append(
                {
                    "sources": [p.name],
                    "n_rows": len(df),
                    "key_set": key_set,
                    "keys": keys,
                    "df": df,
                }
            )
        else:
            # Prefix any unprefixed pair columns in both base and incoming frames so nothing collides
            base_df = _prefix_unprefixed_pair_columns(matched_grp["df"])
            inc_df = _prefix_unprefixed_pair_columns(df)
            inc_df = inc_df.copy()
            inc_df["__og_merge_key__"] = keys.to_numpy()
            order_df = pd.DataFrame({"__og_merge_key__": matched_grp["keys"].to_numpy()})
            aligned = order_df.merge(inc_df, on="__og_merge_key__", how="left", sort=False)
            new_cols = [c for c in aligned.columns if c != "__og_merge_key__" and c not in base_df.columns]
            if new_cols:
                base_df = pd.concat([base_df.reset_index(drop=True), aligned[new_cols].reset_index(drop=True)], axis=1)
            matched_grp["df"] = base_df
            matched_grp["sources"].append(p.name)

    return [(g["sources"], g["df"]) for g in groups]


def _get_or_build_iso_ppl_mask(
    df: pd.DataFrame,
    px: str,
    fam_a: str,
    fam_b: str,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Use stored Iso-PPL mask if present; otherwise build exact 1-to-1 ESL-vs-AI log-PPL match on gate."""
    for cand in (f"{px}is_iso_ppl", f"{px}is_iso_ppl_esl_vs_ai", "is_iso_ppl_esl_vs_ai", "is_iso_ppl"):
        if cand in df.columns:
            mask = df[cand].to_numpy(dtype=bool)
            gate = (df["split"] == "gate").to_numpy()
            iso_g = mask & gate
            return mask, {
                "source_column": cand,
                "n_gate_docs": int(iso_g.sum()),
                "n_gate_human": int(((df["label"].to_numpy() == 0) & iso_g).sum()),
                "n_gate_ai": int(((df["label"].to_numpy() == 1) & iso_g).sum()),
            }

    gate = (df["split"] == "gate").to_numpy()
    strat = df["pilot_stratum"].to_numpy() if "pilot_stratum" in df.columns else np.full(len(df), "")
    esl_idx = np.where(gate & (df["label"].to_numpy() == 0) & (strat == "esl_human"))[0].tolist()
    if len(esl_idx) < 10:
        esl_idx = np.where(gate & (df["label"].to_numpy() == 0))[0].tolist()
    ai_idx = np.where(gate & (df["label"].to_numpy() == 1))[0].tolist()

    def _get_ppl(fam: str) -> Optional[np.ndarray]:
        if f"{fam}_ppl" in df.columns:
            return df[f"{fam}_ppl"].to_numpy(dtype=np.float64)
        if f"{fam}_neg_nll" in df.columns:
            return np.exp(np.clip(-df[f"{fam}_neg_nll"].to_numpy(dtype=np.float64), -20.0, 20.0))
        return None

    ppl_a = _get_ppl(fam_a)
    ppl_b = _get_ppl(fam_b)
    if ppl_a is None or ppl_b is None or not esl_idx or not ai_idx:
        return np.zeros(len(df), dtype=bool), {"source_column": "unavailable", "n_gate_docs": 0, "n_gate_human": 0, "n_gate_ai": 0}

    la = np.log(np.clip(ppl_a, 1e-3, 1e6))
    lb = np.log(np.clip(ppl_b, 1e-3, 1e6))

    cands = []
    for hi in esl_idx:
        if not (np.isfinite(la[hi]) and np.isfinite(lb[hi])):
            continue
        for mi in ai_idx:
            if not (np.isfinite(la[mi]) and np.isfinite(lb[mi])):
                continue
            cost = abs(float(la[hi] - la[mi])) + abs(float(lb[hi] - lb[mi]))
            cands.append((cost, abs(float(ppl_a[hi] - ppl_a[mi])), abs(float(ppl_b[hi] - ppl_b[mi])), hi, mi))
    cands.sort(key=lambda x: x[0])

    used_h, used_m, da_l, db_l = set(), set(), [], []
    iso = np.zeros(len(df), dtype=bool)
    max_pairs = min(65, len(esl_idx), len(ai_idx))
    for _, da, db, hi, mi in cands:
        if hi in used_h or mi in used_m:
            continue
        used_h.add(hi)
        used_m.add(mi)
        iso[hi] = True
        iso[mi] = True
        da_l.append(da)
        db_l.append(db)
        if len(used_h) >= max_pairs:
            break

    return iso, {
        "source_column": "reconstructed_greedy_log_ppl",
        "n_pairs": len(used_h),
        "n_gate_docs": int((iso & gate).sum()),
        "n_gate_human": int(((df["label"].to_numpy() == 0) & iso & gate).sum()),
        "n_gate_ai": int(((df["label"].to_numpy() == 1) & iso & gate).sum()),
        "median_abs_dppl_a": float(np.median(da_l)) if da_l else float("nan"),
        "median_abs_dppl_b": float(np.median(db_l)) if db_l else float("nan"),
    }


def analyze_pair(
    df: pd.DataFrame,
    pair_key: str,
    col_prefix_tag: str,
    fam_a: str,
    fam_b: str,
    *,
    n_boot: int = 10000,
    seed: int = 20261204,
) -> Dict[str, Any]:
    dev = (df["split"] == "dev").to_numpy()
    gate = (df["split"] == "gate").to_numpy()
    y_dev = df.loc[dev, "label"].to_numpy(dtype=np.int64)
    y_gate = df.loc[gate, "label"].to_numpy(dtype=np.int64)
    g_gate = df.loc[gate, "group_id"].to_numpy()
    strat_dev = (
        df.loc[dev, "pilot_stratum"].to_numpy()
        if "pilot_stratum" in df.columns
        else np.full(int(dev.sum()), "")
    )
    strat_gate = (
        df.loc[gate, "pilot_stratum"].to_numpy()
        if "pilot_stratum" in df.columns
        else np.full(int(gate.sum()), "")
    )

    iso_full, iso_meta = _get_or_build_iso_ppl_mask(df, f"{col_prefix_tag}__" if col_prefix_tag else "", fam_a, fam_b)
    iso_gate = iso_full[gate]
    has_iso = int(iso_gate.sum()) >= 10 and len(np.unique(y_gate[iso_gate])) == 2

    def _col(name: str) -> Tuple[np.ndarray, np.ndarray, int]:
        sd = df.loc[dev, name].to_numpy(dtype=np.float64)
        sg = df.loc[gate, name].to_numpy(dtype=np.float64)
        sgn = orient_from_dev(y_dev, sd)
        return sgn * sd, sgn * sg, sgn

    px = f"{col_prefix_tag}__" if col_prefix_tag else ""
    methods: Dict[str, Tuple[str, str]] = {
        "S_C3a_doc_ks_lift": (f"{px}s_c3a", "ORTHOGAUGE Tier 1"),
        "S_C3a_vs_hL": (f"{px}s_c3a_vs_hL", "ORTHOGAUGE Tier 1"),
        "S_C1_orth": (f"{px}s_c1", "ORTHOGAUGE Tier 2"),
        "S_C1_whitened": (f"{px}s_c1_whitened", "ORTHOGAUGE Tier 2"),
        "S_C1_single_tok": (f"{px}s_c1_single_tok", "ORTHOGAUGE Tier 2"),
        "S_C1_unproj": (f"{px}s_c1_unproj", "ORTHOGAUGE Ablation"),
        "S_C3b_local_gram": (f"{px}s_c3b_local_gram", "ORTHOGAUGE Tier 2"),
        "K_S_raw_cka": (f"{px}ks_cka", "ORTHOGAUGE Raw"),
        "K_U_h_L_logit_cov": (f"{px}ku_hL_cka", "Control"),
        "K_U_h_ell_J_eq_I": (f"{px}ku_hl_cka", "Control"),
        "H_space_procrustes": (f"{px}h_space_cos", "Control"),
        "S_C1_rshuf": (f"{px}s_c1_rshuf", "Null"),
        "K_S_shuf_null": (f"{px}ks_shuf_cka", "Null"),
        "S_C3a_shuf_null": (f"{px}s_c3a_shuf", "Null"),
        f"Binoculars_{fam_a}": (f"{fam_a}_binoculars", "SOTA Baseline"),
        f"Binoculars_{fam_b}": (f"{fam_b}_binoculars", "SOTA Baseline"),
        f"FastDetectGPT_{fam_a}": (f"{fam_a}_fast_detectgpt", "SOTA Baseline"),
        f"FastDetectGPT_{fam_b}": (f"{fam_b}_fast_detectgpt", "SOTA Baseline"),
        f"DivEye_{fam_a}": (f"{fam_a}_diveye", "SOTA Baseline"),
        f"DivEye_{fam_b}": (f"{fam_b}_diveye", "SOTA Baseline"),
        f"LAPD_{fam_a}": (f"{fam_a}_lapd", "SOTA Baseline"),
        f"LAPD_{fam_b}": (f"{fam_b}_lapd", "SOTA Baseline"),
        f"IRM_{fam_a}": (f"{fam_a}_irm", "SOTA Baseline"),
        f"IRM_{fam_b}": (f"{fam_b}_irm", "SOTA Baseline"),
        f"Lastde_{fam_a}": (f"{fam_a}_lastde", "SOTA Baseline"),
        f"Lastde_{fam_b}": (f"{fam_b}_lastde", "SOTA Baseline"),
        f"LEF_{fam_a}": (f"{fam_a}_local_entropy_fluct", "SOTA Baseline"),
        f"LEF_{fam_b}": (f"{fam_b}_local_entropy_fluct", "SOTA Baseline"),
        f"PPL_{fam_a}": (f"{fam_a}_neg_nll", "Baseline"),
        f"PPL_{fam_b}": (f"{fam_b}_neg_nll", "Baseline"),
        f"JNorm_{fam_a}": (f"{fam_a}_j_norm_perp", "Control"),
        f"JNorm_{fam_b}": (f"{fam_b}_j_norm_perp", "Control"),
        f"PHD_{fam_a}": (f"{fam_a}_phd", "Geometric Baseline"),
        f"PHD_{fam_b}": (f"{fam_b}_phd", "Geometric Baseline"),
    }

    oriented_gate: Dict[str, np.ndarray] = {}
    oriented_dev: Dict[str, np.ndarray] = {}
    summary_rows: Dict[str, Dict[str, Any]] = {}

    nat_hum_dev = strat_dev == "native_human"
    esl_hum_gate = strat_gate == "esl_human"
    nat_hum_gate = strat_gate == "native_human"
    ai_gate = y_gate == 1

    for idx_m, (label, (cname, category)) in enumerate(methods.items()):
        if cname not in df.columns:
            continue
        sd, sg, sgn = _col(cname)
        oriented_dev[label] = sd
        oriented_gate[label] = sg

        auc_ci = exact_cluster_bootstrap_auroc_ci(
            y_gate, sg, g_gate, n_boot=n_boot, seed=seed + idx_m
        )
        tpr1, _ = compute_tpr_at_fpr(y_gate, sg, 0.01)
        pauc = compute_pauroc(y_gate, sg, 0.01)
        iso_auc = compute_auroc(y_gate[iso_gate], sg[iso_gate]) if has_iso else float("nan")

        # Zero-peeking native-human 1 pct FPR threshold calibration -> realized native, ESL FPR & AI TPR
        nat_dev_scores = sd[nat_hum_dev & np.isfinite(sd)]
        tau_nat = (
            float(np.quantile(nat_dev_scores, 0.99, method="higher"))
            if len(nat_dev_scores)
            else float("nan")
        )
        nat_g_vals = sg[nat_hum_gate & np.isfinite(sg)]
        esl_g_vals = sg[esl_hum_gate & np.isfinite(sg)]
        ai_g_vals = sg[ai_gate & np.isfinite(sg)]
        fpr_nat_ood = float(np.mean(nat_g_vals >= tau_nat)) if (np.isfinite(tau_nat) and len(nat_g_vals)) else float("nan")
        fpr_esl_ood = float(np.mean(esl_g_vals >= tau_nat)) if (np.isfinite(tau_nat) and len(esl_g_vals)) else float("nan")
        tpr_ai_ood = float(np.mean(ai_g_vals >= tau_nat)) if (np.isfinite(tau_nat) and len(ai_g_vals)) else float("nan")

        # Per-stratum AI AUROC vs all gate human, ESL human, and native human
        stratum_auroc: Dict[str, float] = {}
        for st in ("clean_ai", "paraphrase_ai", "frontier_chat_ai"):
            m_all = (y_gate == 0) | (strat_gate == st)
            m_esl = esl_hum_gate | (strat_gate == st)
            m_nat = nat_hum_gate | (strat_gate == st)
            stratum_auroc[f"{st}_vs_all_hum"] = compute_auroc(y_gate[m_all], sg[m_all])
            stratum_auroc[f"{st}_vs_esl_hum"] = compute_auroc(y_gate[m_esl], sg[m_esl])
            stratum_auroc[f"{st}_vs_native_hum"] = compute_auroc(y_gate[m_nat], sg[m_nat])

        summary_rows[label] = {
            "category": category,
            "source_column": cname,
            "dev_sign": int(sgn),
            "auroc": float(auc_ci["point"]),
            "auroc_ci95": [float(auc_ci["ci_low"]), float(auc_ci["ci_high"])],
            "tpr_1pct_fpr": float(tpr1),
            "pauroc_1pct": float(pauc),
            "iso_esl_vs_ai_auroc": float(iso_auc),
            "tau_native_dev_1pct": float(tau_nat),
            "ood_fpr_native_at_dev1pct": float(fpr_nat_ood),
            "ood_fpr_esl_at_dev1pct": float(fpr_esl_ood),
            "ood_tpr_ai_at_dev1pct": float(tpr_ai_ood),
            "k5_esl_fairness_pass": bool(np.isfinite(fpr_esl_ood) and fpr_esl_ood <= 0.03),
            "strata": stratum_auroc,
        }

    # Paired DeLong tests for primary ORTHOGAUGE signals vs mandatory controls & SOTA baselines
    delong_pairs = [
        ("S_C3a_doc_ks_lift", "S_C3a_shuf_null"),
        ("S_C3a_doc_ks_lift", "K_S_shuf_null"),
        ("S_C3a_doc_ks_lift", "K_U_h_L_logit_cov"),
        ("S_C3a_doc_ks_lift", "K_U_h_ell_J_eq_I"),
        ("S_C3a_doc_ks_lift", "H_space_procrustes"),
        ("S_C1_orth", "S_C1_rshuf"),
        ("S_C1_orth", "K_U_h_L_logit_cov"),
        ("S_C1_orth", "K_U_h_ell_J_eq_I"),
        ("S_C1_orth", "H_space_procrustes"),
        ("S_C1_whitened", "S_C1_orth"),
        ("S_C3a_doc_ks_lift", f"Binoculars_{fam_a}"),
        ("S_C3a_doc_ks_lift", f"Binoculars_{fam_b}"),
        ("S_C3a_doc_ks_lift", f"FastDetectGPT_{fam_a}"),
        ("S_C3a_doc_ks_lift", f"DivEye_{fam_a}"),
        ("S_C3a_doc_ks_lift", f"LAPD_{fam_a}"),
        ("S_C1_orth", f"Binoculars_{fam_a}"),
        ("S_C1_orth", f"Binoculars_{fam_b}"),
        ("S_C1_orth", f"FastDetectGPT_{fam_a}"),
        ("S_C1_orth", f"DivEye_{fam_a}"),
        ("S_C1_orth", f"LAPD_{fam_a}"),
    ]
    delong_results: List[Dict[str, Any]] = []
    raw_ps: List[float] = []
    for m1, m2 in delong_pairs:
        if m1 in oriented_gate and m2 in oriented_gate:
            r = paired_delong_test(y_gate, oriented_gate[m1], oriented_gate[m2])
            delong_results.append({"m1": m1, "m2": m2, **r})
            raw_ps.append(r["p_value"])
    if raw_ps:
        adj_ps = holm_bonferroni(raw_ps)
        for rec, ap in zip(delong_results, adj_ps):
            rec["p_holm"] = float(ap)

    # Scalar baseline stack for cubic-spline residualization & nested Logistic LRT
    preferred_scalar_keys = [
        f"PPL_{fam_a}",
        f"PPL_{fam_b}",
        f"Binoculars_{fam_a}",
        f"Binoculars_{fam_b}",
        f"FastDetectGPT_{fam_a}",
        f"FastDetectGPT_{fam_b}",
        f"DivEye_{fam_a}",
        f"DivEye_{fam_b}",
        f"LAPD_{fam_a}",
        f"LAPD_{fam_b}",
    ]
    scalar_keys = [k for k in preferred_scalar_keys if k in oriented_dev and k in oriented_gate]
    if len(scalar_keys) < 6:
        for extra_k in (f"Lastde_{fam_a}", f"Lastde_{fam_b}", f"LEF_{fam_a}", f"LEF_{fam_b}"):
            if extra_k in oriented_dev and extra_k in oriented_gate and extra_k not in scalar_keys:
                scalar_keys.append(extra_k)

    resid_full_gate: Dict[str, Dict[str, Any]] = {}
    resid_iso_ppl: Dict[str, Dict[str, Any]] = {}
    if scalar_keys:
        z_dev = np.column_stack([oriented_dev[k] for k in scalar_keys])
        z_gate = np.column_stack([oriented_gate[k] for k in scalar_keys])
        z_all = np.vstack([z_dev, z_gate])
        fit_mask = np.concatenate([np.ones(len(y_dev), dtype=bool), np.zeros(len(y_gate), dtype=bool)])

        resid_targets = (
            "S_C3a_doc_ks_lift",
            "S_C3a_vs_hL",
            "S_C1_orth",
            "S_C1_whitened",
            "S_C1_single_tok",
            "S_C1_unproj",
            "S_C3b_local_gram",
            "K_U_h_L_logit_cov",
            "K_U_h_ell_J_eq_I",
            "H_space_procrustes",
            "S_C1_rshuf",
            "K_S_shuf_null",
            "S_C3a_shuf_null",
        )
        for idx_t, target in enumerate(resid_targets):
            if target not in oriented_gate:
                continue
            s_all = np.concatenate([oriented_dev[target], oriented_gate[target]])
            r_all = cubic_spline_residualize(s_all, z_all, fit_mask=fit_mask)
            r_gate = r_all[len(y_dev) :]

            fg_ci = exact_cluster_bootstrap_auroc_ci(
                y_gate, r_gate, g_gate, n_boot=n_boot, seed=seed + 1000 + idx_t
            )
            fg_lrt = nested_logistic_lrt(y_gate, z_gate, oriented_gate[target])
            resid_full_gate[target] = {
                "full_gate_resid_auroc": float(fg_ci["point"]),
                "full_gate_resid_auroc_ci95": [float(fg_ci["ci_low"]), float(fg_ci["ci_high"])],
                "full_gate_lrt_stat": float(fg_lrt["lrt_stat"]),
                "full_gate_lrt_p": float(fg_lrt["p_value"]),
                "full_gate_neg_log10_p": _neg_log10_p(fg_lrt["p_value"]),
                "n_docs": int(fg_lrt["n"]),
            }

            if has_iso:
                iso_raw_ci = exact_cluster_bootstrap_auroc_ci(
                    y_gate[iso_gate],
                    oriented_gate[target][iso_gate],
                    g_gate[iso_gate],
                    n_boot=n_boot,
                    seed=seed + 2000 + idx_t,
                )
                iso_res_ci = exact_cluster_bootstrap_auroc_ci(
                    y_gate[iso_gate],
                    r_gate[iso_gate],
                    g_gate[iso_gate],
                    n_boot=n_boot,
                    seed=seed + 3000 + idx_t,
                )
                iso_lrt = nested_logistic_lrt(
                    y_gate[iso_gate], z_gate[iso_gate], oriented_gate[target][iso_gate]
                )
                resid_iso_ppl[target] = {
                    "iso_raw_auroc": float(iso_raw_ci["point"]),
                    "iso_raw_auroc_ci95": [float(iso_raw_ci["ci_low"]), float(iso_raw_ci["ci_high"])],
                    "iso_resid_auroc": float(iso_res_ci["point"]),
                    "iso_resid_auroc_ci95": [float(iso_res_ci["ci_low"]), float(iso_res_ci["ci_high"])],
                    "iso_lrt_stat": float(iso_lrt["lrt_stat"]),
                    "iso_lrt_p": float(iso_lrt["p_value"]),
                    "iso_neg_log10_p": _neg_log10_p(iso_lrt["p_value"]),
                    "n_docs": int(iso_lrt["n"]),
                }

    return {
        "pair_tag": pair_key,
        "pair_label": PAIR_PRETTY_NAMES.get(pair_key, f"{fam_a} vs {fam_b}"),
        "fam_a": fam_a,
        "fam_b": fam_b,
        "n_dev": int(dev.sum()),
        "n_gate": int(gate.sum()),
        "n_boot": int(n_boot),
        "scalar_covariates": scalar_keys,
        "iso_ppl_slice": iso_meta,
        "methods": summary_rows,
        "delong_tests": delong_results,
        "residualization_full_gate": resid_full_gate,
        "residualization_iso_ppl": resid_iso_ppl,
    }


def _md_cell(val: Any) -> str:
    """Escape pipes and prevent bare percent characters in GFM Markdown table cells."""
    s = str(val).replace("|", "\\|").replace("%", " pct").replace("\n", " ")
    return s.strip()


def _fmt_f(v: float, digits: int = 3) -> str:
    if v is None or not np.isfinite(v):
        return "--"
    return f"{float(v):.{digits}f}"


def _fmt_pct_val(v: float, digits: int = 1) -> str:
    if v is None or not np.isfinite(v):
        return "--"
    return f"{float(v) * 100.0:.{digits}f}"


def _fmt_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "--"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _fmt_ci(ci: Sequence[float], digits: int = 3) -> str:
    if len(ci) != 2 or not (np.isfinite(ci[0]) and np.isfinite(ci[1])):
        return "--"
    return f"[{float(ci[0]):.{digits}f}, {float(ci[1]):.{digits}f}]"


def _render_gfm_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    hdr = "| " + " | ".join(_md_cell(h) for h in headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(_md_cell(c) for c in row) + " |" for row in rows]
    return "\n".join([hdr, sep, *body])


def render_markdown_tables(analysis: Dict[str, Any]) -> str:
    """Render clean GFM Markdown tables with zero unescaped pipes and zero bare percent signs."""
    lines: List[str] = [
        "# ORTHOGAUGE Stage-0 Statistical Synthesis Tables",
        "",
        f"- Bootstrap resamples: `{analysis.get('n_boot', 0)}` (cluster-grouped by `group_id`)",
        f"- Source parquets: `{', '.join(analysis.get('source_parquets', []))}`",
        "",
    ]

    for pkey, pdata in analysis.get("pairs", {}).items():
        plabel = _md_cell(pdata.get("pair_label", pkey))
        lines.extend(
            [
                f"## Pair: {plabel} (`{pkey}`)",
                "",
                f"Dev docs: `{pdata.get('n_dev', 0)}`, Frozen Gate docs: `{pdata.get('n_gate', 0)}`, "
                f"Iso-PPL ESL-vs-AI Gate docs: `{pdata.get('iso_ppl_slice', {}).get('n_gate_docs', 0)}`.",
                "",
            ]
        )

        # Table 1: Main Leaderboard
        lines.append("### Table 1: Frozen Gate Leaderboard (95 pct Cluster-Bootstrap CI)")
        lines.append("")
        t1_rows = []
        for mname, m in pdata.get("methods", {}).items():
            t1_rows.append(
                [
                    f"`{mname}`",
                    m.get("category", ""),
                    f"{m.get('dev_sign', 1):+d}",
                    _fmt_f(m.get("auroc", float("nan"))),
                    _fmt_ci(m.get("auroc_ci95", [float("nan"), float("nan")])),
                    _fmt_pct_val(m.get("tpr_1pct_fpr", float("nan"))),
                    _fmt_f(m.get("pauroc_1pct", float("nan"))),
                    _fmt_f(m.get("iso_esl_vs_ai_auroc", float("nan"))),
                ]
            )
        lines.append(
            _render_gfm_table(
                [
                    "Method",
                    "Category",
                    "Dev Sign",
                    "Gate AUROC",
                    "95 pct CI",
                    "TPR at 1 pct FPR (pct)",
                    "pAUROC (0 to 0.01)",
                    "Iso-PPL AUROC",
                ],
                t1_rows,
            )
        )
        lines.append("")

        # Table 2: Paired DeLong Tests + Holm-Bonferroni
        d_tests = pdata.get("delong_tests", [])
        if d_tests:
            lines.append("### Table 2: Paired DeLong Tests (Holm-Bonferroni Adjusted)")
            lines.append("")
            t2_rows = [
                [
                    f"`{r['m1']}`",
                    f"`{r['m2']}`",
                    _fmt_f(r.get("auc1", float("nan"))),
                    _fmt_f(r.get("auc2", float("nan"))),
                    f"{r['diff']:+.3f}" if np.isfinite(r.get("diff", float("nan"))) else "--",
                    _fmt_f(r.get("z", float("nan")), 2),
                    _fmt_p(r.get("p_value", float("nan"))),
                    _fmt_p(r.get("p_holm", float("nan"))),
                ]
                for r in d_tests
            ]
            lines.append(
                _render_gfm_table(
                    ["Signal", "Comparator", "AUROC 1", "AUROC 2", "Delta AUROC", "DeLong z", "Raw p", "Holm-Adj p"],
                    t2_rows,
                )
            )
            lines.append("")

        # Table 3: Full-Gate and Iso-PPL Residualization + Nested LRT
        rfg = pdata.get("residualization_full_gate", {})
        riso = pdata.get("residualization_iso_ppl", {})
        if rfg:
            lines.append("### Table 3: Cubic-Spline Residualization and Nested Logistic LRT")
            lines.append("")
            t3_rows = []
            for tgt, fg in rfg.items():
                iso = riso.get(tgt, {})
                t3_rows.append(
                    [
                        f"`{tgt}`",
                        f"{_fmt_f(fg.get('full_gate_resid_auroc', float('nan')))} {_fmt_ci(fg.get('full_gate_resid_auroc_ci95', []))}",
                        _fmt_f(fg.get("full_gate_lrt_stat", float("nan")), 2),
                        _fmt_p(fg.get("full_gate_lrt_p", float("nan"))),
                        _fmt_f(iso.get("iso_raw_auroc", float("nan"))),
                        f"{_fmt_f(iso.get('iso_resid_auroc', float('nan')))} {_fmt_ci(iso.get('iso_resid_auroc_ci95', []))}",
                        _fmt_f(iso.get("iso_lrt_stat", float("nan")), 2),
                        _fmt_p(iso.get("iso_lrt_p", float("nan"))),
                    ]
                )
            lines.append(
                _render_gfm_table(
                    [
                        "Method",
                        "Full-Gate Resid AUROC (95 pct CI)",
                        "Full-Gate LRT chi2",
                        "Full-Gate LRT p",
                        "Iso-PPL Raw AUROC",
                        "Iso-PPL Resid AUROC (95 pct CI)",
                        "Iso-PPL LRT chi2",
                        "Iso-PPL LRT p",
                    ],
                    t3_rows,
                )
            )
            lines.append("")

        # Table 4: ESL Fairness Transfer & Per-Stratum Breakdown
        lines.append("### Table 4: Native 1 pct FPR Threshold Transfer (ESL Fairness) and Per-Stratum AI AUROC")
        lines.append("")
        t4_rows = []
        for mname, m in pdata.get("methods", {}).items():
            st = m.get("strata", {})
            k5_txt = "PASS" if m.get("k5_esl_fairness_pass") else "FAIL"
            if not np.isfinite(m.get("ood_fpr_esl_at_dev1pct", float("nan"))):
                k5_txt = "--"
            t4_rows.append(
                [
                    f"`{mname}`",
                    _fmt_pct_val(m.get("ood_fpr_native_at_dev1pct", float("nan"))),
                    _fmt_pct_val(m.get("ood_fpr_esl_at_dev1pct", float("nan"))),
                    k5_txt,
                    _fmt_f(st.get("clean_ai_vs_all_hum", float("nan"))),
                    _fmt_f(st.get("clean_ai_vs_esl_hum", float("nan"))),
                    _fmt_f(st.get("paraphrase_ai_vs_all_hum", float("nan"))),
                    _fmt_f(st.get("paraphrase_ai_vs_esl_hum", float("nan"))),
                    _fmt_f(st.get("frontier_chat_ai_vs_all_hum", float("nan"))),
                    _fmt_f(st.get("frontier_chat_ai_vs_esl_hum", float("nan"))),
                ]
            )
        lines.append(
            _render_gfm_table(
                [
                    "Method",
                    "Native FPR (pct)",
                    "ESL FPR (pct)",
                    "K5 ESL Cap (le 3 pct)",
                    "Clean AI vs All",
                    "Clean AI vs ESL",
                    "Paraphrase AI vs All",
                    "Paraphrase AI vs ESL",
                    "Frontier Chat vs All",
                    "Frontier Chat vs ESL",
                ],
                t4_rows,
            )
        )
        lines.append("")

    md = "\n".join(lines).rstrip() + "\n"
    if "%" in md:
        raise ValueError("Generated Markdown contains bare percent character")
    return md


def _collect_parquet_paths(
    explicit_paths: Optional[Sequence[str]],
    scores_dir: Optional[str],
) -> List[Path]:
    out: List[Path] = []
    seen: set[Path] = set()
    for raw in explicit_paths or []:
        p = Path(raw).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Scores parquet not found: {raw}")
        if p not in seen:
            out.append(p)
            seen.add(p)
    if scores_dir:
        d = Path(scores_dir).resolve()
        if not d.is_dir():
            raise FileNotFoundError(f"Scores directory not found: {scores_dir}")
        for p in sorted(d.glob("*.parquet")):
            if p in seen:
                continue
            # Peek schema only (lightweight) to skip raw pilot/spine parquets without scores
            cols = set(pd.read_parquet(p, columns=None).columns) if p.stat().st_size < 20_000_000 else set()
            if {"split", "label", "group_id"} <= cols and any(
                c == "s_c1" or c == "s_c3a" or c.endswith("__s_c1") or c.endswith("__s_c3a") for c in cols
            ):
                out.append(p)
                seen.add(p)
    if not out:
        raise ValueError("No scored parquet files found; pass --scores-parquet and/or --scores-dir.")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage-5 Statistical Synthesis & Deep Confound Audit for ORTHOGAUGE."
    )
    ap.add_argument(
        "--scores-parquet",
        action="extend",
        nargs="+",
        default=[],
        help="One or more scored parquet files (repeatable; merges shared-row per-pair parquets).",
    )
    ap.add_argument(
        "--scores-dir",
        default=None,
        help="Optional directory to scan for scored *.parquet files.",
    )
    ap.add_argument("--out-json", required=True, help="Output JSON path (e.g. results/manifests/stage0_analysis.json).")
    ap.add_argument(
        "--out-tables-md",
        default=None,
        help="Optional output path for clean GFM Markdown tables (zero unescaped pipes or bare percent hazards).",
    )
    ap.add_argument("--n-boot", type=int, default=10000, help="Cluster-bootstrap resamples (default: 10000).")
    ap.add_argument("--seed", type=int, default=20261204, help="Deterministic bootstrap RNG seed.")
    args = ap.parse_args()

    parquet_paths = _collect_parquet_paths(args.scores_parquet, args.scores_dir)
    grouped = load_and_group_parquets(parquet_paths)
    if not grouped:
        raise ValueError("No valid scored parquet tables containing split/label/group_id were loaded.")

    out: Dict[str, Any] = {
        "source_parquet": parquet_paths[0].name,
        "source_parquets": [p.name for p in parquet_paths],
        "n_docs": int(grouped[0][1].shape[0]),
        "n_boot": int(args.n_boot),
        "seed": int(args.seed),
        "pairs": {},
    }

    for src_names, df in grouped:
        discovered = discover_pairs(df)
        for pkey, col_prefix_tag, fa, fb in discovered:
            pair_result = analyze_pair(
                df,
                pkey,
                col_prefix_tag,
                fa,
                fb,
                n_boot=args.n_boot,
                seed=args.seed,
            )
            pair_result["source_parquets"] = src_names
            out["pairs"][pkey] = pair_result

    if not out["pairs"]:
        raise ValueError("No cross-family pairs (`s_c1` / `<pair>__s_c1`) discovered in provided parquets.")

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    manifest_files: List[Path] = [out_path]
    if args.out_tables_md:
        md_path = Path(args.out_tables_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown_tables(out), encoding="utf-8")
        if md_path.parent.resolve() == out_path.parent.resolve():
            manifest_files.append(md_path)
        print(f"Wrote {md_path}")

    manifest_path = out_path.with_name(f"{out_path.stem}_manifest.json")
    write_sha256_manifest(
        manifest_files,
        manifest_path,
        extra_meta={"stage": "statistical_synthesis", "n_boot": int(args.n_boot), "pairs": list(out["pairs"].keys())},
    )
    print(f"Wrote {out_path} ({len(out['pairs'])} pair(s), n_boot={args.n_boot}) and {manifest_path}")


if __name__ == "__main__":
    main()
