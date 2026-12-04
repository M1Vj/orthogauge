"""Statistical inference, confound residualization, and P1-5 hardened Stage-0 Kill-Gate evaluator.

Includes:
- Exact AUROC, TPR@1%FPR, pAUROC@[0, 0.01]
- Paired DeLong test (two-sided p-value for correlated ROC curves)
- 10,000-resample cluster bootstrap CIs
- Cubic-spline residualization r_J = S - f_hat(Z) against scalar baselines
- Nested Logistic Likelihood-Ratio Test (chi^2, df=1)
- Holm-Bonferroni multiple-testing correction
- P1-5 Hardened Stage-0 Kill-Gate (200-doc dev-sign/norm + 400-doc frozen gate,
  AND semantics on Gate 2, K_{U,h_L} + shuffled-probe null for S_C3a, per-tier pivot).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def compute_tpr_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> Tuple[float, float]:
    """Return (TPR@target_fpr, threshold_tau) calibrated on human (y==0) scores."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    hum = s[y == 0]
    ai = s[y == 1]
    if len(hum) == 0 or len(ai) == 0:
        return float("nan"), float("nan")
    tau = float(np.quantile(hum, 1.0 - target_fpr, method="higher"))
    tpr = float(np.mean(ai >= tau))
    return tpr, tau


def compute_pauroc(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.01) -> float:
    """Normalized McClish-free partial AUROC over [0, max_fpr] divided by max_fpr."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(s)
    y, s = y[mask], s[mask]
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    # Interpolate TPR at exact max_fpr
    tpr_at_max = float(np.interp(max_fpr, fpr, tpr))
    keep = fpr <= max_fpr
    xs = np.concatenate([fpr[keep], [max_fpr]])
    ys = np.concatenate([tpr[keep], [tpr_at_max]])
    area = float(np.trapezoid(ys, xs))
    return area / float(max_fpr)


def paired_delong_test(
    y_true: np.ndarray,
    scores_1: np.ndarray,
    scores_2: np.ndarray,
) -> Dict[str, float]:
    """Exact paired DeLong test (DeLong et al. 1988; Sun & Xu 2014) for two correlated AUROCs."""
    y = np.asarray(y_true, dtype=np.int64)
    s1 = np.asarray(scores_1, dtype=np.float64)
    s2 = np.asarray(scores_2, dtype=np.float64)
    mask = np.isfinite(s1) & np.isfinite(s2)
    y, s1, s2 = y[mask], s1[mask], s2[mask]

    pos = y == 1
    neg = y == 0
    m = int(pos.sum())
    n = int(neg.sum())
    if m < 2 or n < 2:
        return {"auc1": float("nan"), "auc2": float("nan"), "diff": float("nan"), "z": float("nan"), "p_value": 1.0}

    def _structural(s: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        x = s[pos][:, None]  # [m, 1]
        z = s[neg][None, :]  # [1, n]
        psi = (x > z).astype(np.float64) + 0.5 * (x == z).astype(np.float64)
        v10 = psi.mean(axis=1)  # [m]
        v01 = psi.mean(axis=0)  # [n]
        return float(v10.mean()), v10, v01

    auc1, v10_1, v01_1 = _structural(s1)
    auc2, v10_2, v01_2 = _structural(s2)

    s10 = np.cov(np.vstack([v10_1, v10_2]), ddof=1)
    s01 = np.cov(np.vstack([v01_1, v01_2]), ddof=1)
    cov = s10 / m + s01 / n
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    diff = auc1 - auc2
    if var_diff <= 1e-15:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = diff / np.sqrt(var_diff)
        p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return {"auc1": auc1, "auc2": auc2, "diff": diff, "z": float(z_stat), "p_value": p_val}


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: Sequence[Any],
    metric_fn,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261204,
) -> Dict[str, float]:
    """Cluster-bootstrap confidence interval grouped by source_id/group_id."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups)
    uniq = np.unique(g)
    g_to_idx = [np.where(g == u)[0] for u in uniq]
    point = float(metric_fn(y, s))
    rng = np.random.default_rng(seed)
    vals: List[float] = []
    for _ in range(n_boot):
        draw = rng.integers(0, len(g_to_idx), size=len(g_to_idx))
        idx = np.concatenate([g_to_idx[d] for d in draw])
        v = float(metric_fn(y[idx], s[idx]))
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan")}
    lo = float(np.quantile(vals, alpha / 2.0))
    hi = float(np.quantile(vals, 1.0 - alpha / 2.0))
    return {"point": point, "ci_low": lo, "ci_high": hi}


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Exact Holm-Bonferroni adjusted p-values preserving input order."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def cubic_spline_residualize(
    target_score: np.ndarray,
    covariates: np.ndarray,
    *,
    fit_mask: Optional[np.ndarray] = None,
    n_knots: int = 5,
    alpha: float = 1.0,
) -> np.ndarray:
    """Compute cubic-spline residual r_J = S - f_hat(Z) removing nonlinear scalar baseline effects."""
    s = np.asarray(target_score, dtype=np.float64)
    z = np.asarray(covariates, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]

    finite = np.isfinite(s) & np.all(np.isfinite(z), axis=1)
    if fit_mask is None:
        train_idx = finite
    else:
        train_idx = finite & np.asarray(fit_mask, dtype=bool)

    out = np.full_like(s, np.nan, dtype=np.float64)
    if int(train_idx.sum()) < max(12, n_knots + 2):
        return out

    pipe = make_pipeline(
        StandardScaler(),
        SplineTransformer(n_knots=n_knots, degree=3, include_bias=False),
        Ridge(alpha=alpha),
    )
    pipe.fit(z[train_idx], s[train_idx])
    out[finite] = s[finite] - pipe.predict(z[finite])
    return out


def _fit_logistic_nll(X: np.ndarray, y: np.ndarray, l2_reg: float = 1e-4) -> float:
    """Fit unpenalized/weakly-regularized logistic regression via L-BFGS and return exact log-loss sum."""
    n, p = X.shape
    Xd = np.column_stack([np.ones(n, dtype=np.float64), X])

    def _loss_and_grad(w: np.ndarray) -> Tuple[float, np.ndarray]:
        z = np.clip(Xd @ w, -30.0, 30.0)
        # Stable log(1 + exp(z)) - y*z
        nll = np.sum(np.logaddexp(0.0, z) - y * z)
        reg = 0.5 * l2_reg * np.sum(w[1:] ** 2)
        prob = 1.0 / (1.0 + np.exp(-z))
        grad = Xd.T @ (prob - y)
        grad[1:] += l2_reg * w[1:]
        return float(nll + reg), grad

    res = minimize(_loss_and_grad, np.zeros(p + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
    # Evaluate exact unregularized negative log-likelihood at optimum
    z = np.clip(Xd @ res.x, -30.0, 30.0)
    return float(np.sum(np.logaddexp(0.0, z) - y * z))


def nested_logistic_lrt(
    y_true: np.ndarray,
    base_covariates: np.ndarray,
    candidate_score: np.ndarray,
) -> Dict[str, float]:
    """Exact nested Logistic Likelihood-Ratio Test (chi^2, df=1) for adding candidate_score."""
    y = np.asarray(y_true, dtype=np.float64)
    z = np.asarray(base_covariates, dtype=np.float64)
    s = np.asarray(candidate_score, dtype=np.float64)
    if z.ndim == 1:
        z = z[:, None]
    mask = np.isfinite(s) & np.all(np.isfinite(z), axis=1)
    y, z, s = y[mask], z[mask], s[mask]
    if len(np.unique(y)) < 2 or len(y) < 10:
        return {"lrt_stat": 0.0, "p_value": 1.0, "n": int(len(y))}

    sc_z = StandardScaler().fit_transform(z)
    sc_s = StandardScaler().fit_transform(s[:, None])
    nll0 = _fit_logistic_nll(sc_z, y)
    nll1 = _fit_logistic_nll(np.column_stack([sc_z, sc_s]), y)
    lrt = max(0.0, 2.0 * (nll0 - nll1))
    p_val = float(stats.chi2.sf(lrt, df=1))
    return {"lrt_stat": float(lrt), "p_value": p_val, "n": int(len(y))}


@dataclass(frozen=True)
class Stage0Thresholds:
    min_auroc: float = 0.72
    min_lift_vs_null: float = 0.15
    min_lift_vs_logit_cov: float = 0.03
    min_iso_resid_auroc: float = 0.58
    max_iso_lrt_p: float = 0.01
    min_lift_vs_controls_auroc: float = 0.03
    min_lift_vs_controls_tpr_pp: float = 3.0


def evaluate_stage0_kill_gate(
    *,
    y_dev: np.ndarray,
    y_gate: np.ndarray,
    iso_mask_gate: np.ndarray,
    # Primary candidate tiers (raw scores on dev & frozen gate)
    s_c1_dev: np.ndarray,
    s_c1_gate: np.ndarray,
    s_c3a_dev: np.ndarray,
    s_c3a_gate: np.ndarray,
    # Mandatory nulls & controls on dev & gate
    s_c1_rshuf_gate: np.ndarray,
    s_c3a_shuf_gate: np.ndarray,
    ku_hL_cka_dev: np.ndarray,
    ku_hL_cka_gate: np.ndarray,
    j_eq_i_dev: np.ndarray,
    j_eq_i_gate: np.ndarray,
    h_space_dev: np.ndarray,
    h_space_gate: np.ndarray,
    # Scalar baseline matrix for Gate 2 residualization & nested LRT
    scalar_stack_dev: np.ndarray,
    scalar_stack_gate: np.ndarray,
    # Numerical gate inputs
    vjp_rel_err_fp32: float,
    vjp_rel_err_bf16: float,
    cross_family_j_cka: float,
    thresholds: Stage0Thresholds = Stage0Thresholds(),
) -> Dict[str, Any]:
    """P1-5 Hardened Stage-0 Kill-Gate Evaluator.

    - Fits independent H1 (+1) / H3 (-1) sign orientation and human-only standardization
      STRICTLY on the 200-doc `dev` fold.
    - Evaluates ALL gates strictly out-of-sample on the 400-doc frozen `gate` fold.
    - Enforces Gate 2 `AUROC >= 0.58 AND nested LRT p < 1e-2` (zero `or` loophole!).
    - Tests `S_C3a` against BOTH word-label-shuffled `K_S^{B,pi}` (>= +0.15) AND
      `Final-Layer Logit-Cov CKA` (`K_{U, h_L}`, >= +0.03).
    - Emits explicit per-tier pivot decision:
      `PROCEED_FULL`, `PIVOT_TIER1_ONLY`, `PIVOT_TIER2_ONLY`, or `HALT_H2_NULL`.
    """
    numerical_pass = (
        (vjp_rel_err_fp32 < 1e-4)
        and (vjp_rel_err_bf16 < 1e-2)
        and (cross_family_j_cka >= 0.70)
    )

    def _freeze_sign(y_d: np.ndarray, s_d: np.ndarray) -> Tuple[int, float, float]:
        auc_pos = compute_auroc(y_d, s_d)
        sign = 1 if (not np.isfinite(auc_pos) or auc_pos >= 0.5) else -1
        hum = s_d[(y_d == 0) & np.isfinite(s_d)] * sign
        mu = float(np.mean(hum)) if len(hum) else 0.0
        sd = float(np.std(hum)) if len(hum) and np.std(hum) > 1e-12 else 1.0
        return sign, mu, sd

    # Orient controls on dev fold fairly (best sign on dev, frozen on gate)
    sign_hL, _, _ = _freeze_sign(y_dev, ku_hL_cka_dev)
    sign_ji, _, _ = _freeze_sign(y_dev, j_eq_i_dev)
    sign_hs, _, _ = _freeze_sign(y_dev, h_space_dev)

    auc_hL = compute_auroc(y_gate, sign_hL * ku_hL_cka_gate)
    auc_ji = compute_auroc(y_gate, sign_ji * j_eq_i_gate)
    auc_hs = compute_auroc(y_gate, sign_hs * h_space_gate)
    tpr_ji, _ = compute_tpr_at_fpr(y_gate, sign_ji * j_eq_i_gate, 0.01)
    tpr_hs, _ = compute_tpr_at_fpr(y_gate, sign_hs * h_space_gate, 0.01)

    def _eval_tier(
        name: str,
        s_dev: np.ndarray,
        s_gate: np.ndarray,
        null_gate: np.ndarray,
        require_logit_cov_lift: bool,
    ) -> Dict[str, Any]:
        sign, mu_h, sd_h = _freeze_sign(y_dev, s_dev)
        oriented_dev = sign * s_dev
        oriented_gate = sign * s_gate
        oriented_null = sign * null_gate

        raw_auc = compute_auroc(y_gate, oriented_gate)
        null_auc = compute_auroc(y_gate, oriented_null)
        tpr_1pct, _ = compute_tpr_at_fpr(y_gate, oriented_gate, 0.01)

        # Gate 1
        g1_raw = bool(np.isfinite(raw_auc) and raw_auc >= thresholds.min_auroc)
        g1_null = bool(np.isfinite(raw_auc) and np.isfinite(null_auc) and (raw_auc - null_auc) >= thresholds.min_lift_vs_null)
        g1_hL = (
            bool(np.isfinite(raw_auc) and np.isfinite(auc_hL) and (raw_auc - auc_hL) >= thresholds.min_lift_vs_logit_cov)
            if require_logit_cov_lift
            else True
        )
        gate1_pass = g1_raw and g1_null and g1_hL

        # Gate 2: Iso-perplexity residualization (fit spline on dev, evaluate strictly on gate iso slice!)
        s_all = np.concatenate([oriented_dev, oriented_gate])
        z_all = np.vstack([scalar_stack_dev, scalar_stack_gate])
        fit_mask = np.concatenate([np.ones(len(oriented_dev), dtype=bool), np.zeros(len(oriented_gate), dtype=bool)])
        r_all = cubic_spline_residualize(s_all, z_all, fit_mask=fit_mask)
        r_gate = r_all[len(oriented_dev) :]

        iso = np.asarray(iso_mask_gate, dtype=bool)
        if int(iso.sum()) >= 10 and len(np.unique(y_gate[iso])) == 2:
            iso_resid_auc = compute_auroc(y_gate[iso], r_gate[iso])
            lrt_res = nested_logistic_lrt(y_gate[iso], scalar_stack_gate[iso], oriented_gate[iso])
        else:
            iso_resid_auc = compute_auroc(y_gate, r_gate)
            lrt_res = nested_logistic_lrt(y_gate, scalar_stack_gate, oriented_gate)

        # P1-5 strict AND semantics
        gate2_pass = bool(
            np.isfinite(iso_resid_auc)
            and iso_resid_auc >= thresholds.min_iso_resid_auroc
            and lrt_res["p_value"] < thresholds.max_iso_lrt_p
        )

        # Gate 3: Beat BOTH J=I AND Static H-Space Procrustes
        beats_ji = (
            (raw_auc - auc_ji >= thresholds.min_lift_vs_controls_auroc)
            or ((tpr_1pct - tpr_ji) * 100.0 >= thresholds.min_lift_vs_controls_tpr_pp)
        )
        beats_hs = (
            (raw_auc - auc_hs >= thresholds.min_lift_vs_controls_auroc)
            or ((tpr_1pct - tpr_hs) * 100.0 >= thresholds.min_lift_vs_controls_tpr_pp)
        )
        gate3_pass = bool(beats_ji and beats_hs)

        tier_pass = bool(numerical_pass and gate1_pass and gate2_pass and gate3_pass)
        return {
            "tier": name,
            "frozen_sign": int(sign),
            "hypothesis_direction": "H1 (AI > Human)" if sign > 0 else "H3 (Human > AI)",
            "dev_human_mean": mu_h,
            "dev_human_std": sd_h,
            "gate_auroc": float(raw_auc),
            "gate_tpr_1pct": float(tpr_1pct),
            "null_auroc": float(null_auc),
            "lift_vs_null": float(raw_auc - null_auc),
            "logit_cov_hL_auroc": float(auc_hL),
            "lift_vs_logit_cov_hL": float(raw_auc - auc_hL),
            "iso_resid_auroc": float(iso_resid_auc),
            "iso_lrt_stat": float(lrt_res["lrt_stat"]),
            "iso_lrt_p": float(lrt_res["p_value"]),
            "j_eq_i_auroc": float(auc_ji),
            "h_space_auroc": float(auc_hs),
            "gate1_pass": gate1_pass,
            "gate2_pass": gate2_pass,
            "gate3_pass": gate3_pass,
            "pass": tier_pass,
        }

    t1 = _eval_tier("tier1_doc_ks_lift_S_C3a", s_c3a_dev, s_c3a_gate, s_c3a_shuf_gate, require_logit_cov_lift=True)
    t2 = _eval_tier("tier2_procrustes_delta_j_S_C1", s_c1_dev, s_c1_gate, s_c1_rshuf_gate, require_logit_cov_lift=False)

    if not numerical_pass:
        decision = "HALT_NUMERICAL_FAIL"
    elif t1["pass"] and t2["pass"]:
        decision = "PROCEED_FULL"
    elif t1["pass"] and not t2["pass"]:
        decision = "PIVOT_TIER1_ONLY"
    elif t2["pass"] and not t1["pass"]:
        decision = "PIVOT_TIER2_ONLY"
    else:
        decision = "HALT_H2_NULL"

    return {
        "decision": decision,
        "numerical_gate": {
            "pass": numerical_pass,
            "vjp_rel_err_fp32": float(vjp_rel_err_fp32),
            "vjp_rel_err_bf16": float(vjp_rel_err_bf16),
            "cross_family_j_cka": float(cross_family_j_cka),
        },
        "controls_gate": {
            "ku_hL_cka_auroc": float(auc_hL),
            "j_eq_i_auroc": float(auc_ji),
            "h_space_auroc": float(auc_hs),
            "j_eq_i_tpr_1pct": float(tpr_ji),
            "h_space_tpr_1pct": float(tpr_hs),
        },
        "tier1_S_C3a": t1,
        "tier2_S_C1": t2,
    }
