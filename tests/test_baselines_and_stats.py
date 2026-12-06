"""Synthetic unit and regression tests for ORTHOGAUGE baselines, statistical inference,
SHA-256 manifest generation, and manifest CLI verification.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from orthogauge.baselines import (
    estimate_phd_intrinsic_dim,
    extract_token_stats_from_logits,
    score_cpd,
    score_dual_base_instruct_baselines,
    score_single_model_baselines,
)
from orthogauge.data import sha256_file, write_sha256_manifest
from orthogauge.stats import (
    Stage0Thresholds,
    cluster_bootstrap_ci,
    compute_auroc,
    compute_pauroc,
    compute_tpr_at_fpr,
    cubic_spline_residualize,
    evaluate_stage0_kill_gate,
    holm_bonferroni,
    nested_logistic_lrt,
    paired_delong_test,
)


SINGLE_BASELINE_KEYS = (
    "neg_nll",
    "ppl",
    "neg_log_rank",
    "lrr",
    "fast_detectgpt",
    "diveye",
    "lastde",
    "local_entropy_fluct",
)


def _load_verify_manifests_module():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "verify_manifests.py"
    spec = importlib.util.spec_from_file_location("verify_manifests", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Baselines: token extraction, single-model, dual-model, CPD, PHD
# ---------------------------------------------------------------------------


def test_extract_token_stats_exact_values_and_ranks():
    # T = 4 tokens -> 3 shifted predictions over V = 5 vocabulary items
    logits = torch.tensor(
        [
            [
                [3.0, 1.0, 2.0, 0.0, -1.0],   # predicts tok 1: ranks are [1, 3, 2, 4, 5]
                [2.0, 2.0, 1.0, 0.0, -1.0],   # tie at top (idx 0 & 1 both rank 1)
                [50.0, -50.0, -50.0, -50.0, -50.0],  # near-degenerate -> tests var_lp >= 1e-8 clamp
                [0.0, 0.0, 0.0, 0.0, 0.0],    # unused final position
            ]
        ],
        dtype=torch.float32,
    )
    input_ids = torch.tensor([[0, 2, 1, 0]], dtype=torch.long)

    st = extract_token_stats_from_logits(logits, input_ids)
    assert set(st.keys()) == {"tok_lp", "entropy", "mean_lp", "var_lp", "log_ranks"}
    for tensor in st.values():
        assert tensor.shape == (3,)
        assert tensor.dtype == torch.float32
        assert tensor.device.type == "cpu"

    # Reference log-softmax on shifted positions
    lp_ref = F.log_softmax(logits[0, :-1, :], dim=-1)
    p_ref = torch.exp(lp_ref)
    expected_tok_lp = lp_ref[torch.arange(3), input_ids[0, 1:]]
    expected_entropy = -(p_ref * lp_ref).sum(dim=-1)

    assert torch.allclose(st["tok_lp"], expected_tok_lp, atol=1e-6)
    assert torch.allclose(st["entropy"], expected_entropy, atol=1e-6)
    assert torch.allclose(st["mean_lp"], -expected_entropy, atol=1e-6)
    assert bool((st["var_lp"] >= 1e-8).all().item())

    # Exact ranks: pos0 target=2 (logit 2.0, only idx 0 > 2.0 => rank 2),
    # pos1 target=1 (logit 2.0, none strictly > 2.0 => rank 1),
    # pos2 target=0 (logit 50.0 => rank 1)
    expected_ranks = torch.tensor([2.0, 1.0, 1.0], dtype=torch.float32)
    assert torch.allclose(torch.exp(st["log_ranks"]), expected_ranks, atol=1e-5)


def test_single_model_baselines_sign_direction_and_formulas():
    torch.manual_seed(2026)
    t_len, vocab = 65, 40

    # AI-like: peaked, smooth logits where realized tokens are consistently top-1
    ai_logits = torch.randn(1, t_len, vocab) * 0.25
    ai_ids = torch.zeros((1, t_len), dtype=torch.long)
    for pos in range(t_len - 1):
        tok = pos % vocab
        ai_ids[0, pos + 1] = tok
        ai_logits[0, pos, tok] = 4.5

    # Human-like: fluctuating entropy + jagged surprisals + non-top-1 realized tokens
    hum_logits = torch.randn(1, t_len, vocab) * 0.5
    hum_ids = torch.zeros((1, t_len), dtype=torch.long)
    for pos in range(t_len - 1):
        scale = 3.5 if (pos % 4 < 2) else 0.3
        hum_logits[0, pos] *= scale
        # Pick low-probability / varying rank tokens
        tok = (pos * 7 + 3) % vocab
        hum_ids[0, pos + 1] = tok
        if pos % 3 == 0:
            hum_logits[0, pos, (tok + 1) % vocab] = 5.0
            hum_logits[0, pos, tok] = -2.0

    ai_stats = extract_token_stats_from_logits(ai_logits, ai_ids)
    hum_stats = extract_token_stats_from_logits(hum_logits, hum_ids)
    ai_scores = score_single_model_baselines(ai_stats)
    hum_scores = score_single_model_baselines(hum_stats)

    assert set(ai_scores.keys()) == set(SINGLE_BASELINE_KEYS)
    assert set(hum_scores.keys()) == set(SINGLE_BASELINE_KEYS)
    for k in SINGLE_BASELINE_KEYS:
        assert math.isfinite(ai_scores[k]), f"AI {k} not finite"
        assert math.isfinite(hum_scores[k]), f"Human {k} not finite"

    # Formula consistency checks
    assert math.isclose(ai_scores["ppl"], math.exp(min(-ai_scores["neg_nll"], 50.0)), rel_tol=1e-9)
    assert math.isclose(
        hum_scores["lrr"],
        hum_scores["neg_nll"] / max(-hum_scores["neg_log_rank"], 1e-6),
        rel_tol=1e-9,
    )

    # Higher => more AI-like across standardized scalar detectors; lower PPL => more AI-like
    assert ai_scores["neg_nll"] > hum_scores["neg_nll"]
    assert ai_scores["ppl"] < hum_scores["ppl"]
    assert ai_scores["neg_log_rank"] > hum_scores["neg_log_rank"]
    assert ai_scores["fast_detectgpt"] > hum_scores["fast_detectgpt"]
    assert ai_scores["diveye"] > hum_scores["diveye"]
    assert ai_scores["lastde"] > hum_scores["lastde"]
    assert ai_scores["local_entropy_fluct"] > hum_scores["local_entropy_fluct"]


def test_single_model_baselines_short_sequence_and_extreme_edge_cases():
    # T = 1 (0 shifted tokens) and T = 2 (1 shifted token < 2) must return all NaNs
    for t_len in (1, 2):
        logits = torch.randn(1, t_len, 10)
        ids = torch.zeros((1, t_len), dtype=torch.long)
        scores = score_single_model_baselines(extract_token_stats_from_logits(logits, ids))
        for k in SINGLE_BASELINE_KEYS:
            assert math.isnan(scores[k]), f"Expected NaN for {k} at T={t_len}, got {scores[k]}"

    # Boundary T = 3 (n = 2): s_diff_std = 0.0 and local_entropy_fluct hits fallback branch (n < rw)
    logits_t3 = torch.tensor(
        [[[2.0, 0.0, -1.0, -2.0], [0.5, 1.5, -0.5, -1.0], [0.0, 0.0, 0.0, 0.0]]],
        dtype=torch.float32,
    )
    ids_t3 = torch.tensor([[0, 1, 2]], dtype=torch.long)
    scores_t3 = score_single_model_baselines(extract_token_stats_from_logits(logits_t3, ids_t3))
    for k in SINGLE_BASELINE_KEYS:
        assert math.isfinite(scores_t3[k]), f"Expected finite {k} at T=3"

    # Constant uniform logits (mean_lr == 0.0) & extreme NLL cap (ppl capped at exp(50.0))
    uniform_logits = torch.zeros((1, 10, 8), dtype=torch.float32)
    ids_10 = torch.zeros((1, 10), dtype=torch.long)
    u_scores = score_single_model_baselines(extract_token_stats_from_logits(uniform_logits, ids_10))
    for k in SINGLE_BASELINE_KEYS:
        assert math.isfinite(u_scores[k])

    extreme_logits = torch.zeros((1, 8, 4), dtype=torch.float32)
    extreme_logits[:, :, 0] = 100.0
    extreme_ids = torch.ones((1, 8), dtype=torch.long)  # target idx 1 has log_prob ~ -100
    ext_scores = score_single_model_baselines(extract_token_stats_from_logits(extreme_logits, extreme_ids))
    assert math.isclose(ext_scores["ppl"], math.exp(50.0), rel_tol=1e-9)


def test_dual_base_instruct_baselines_identities_and_preferences():
    torch.manual_seed(101)
    t_len, vocab = 32, 24
    logits_base = torch.randn(1, t_len, vocab)
    input_ids = torch.randint(0, vocab, (1, t_len))

    # Identical Base and Instruct logits => IRM == 0, LAPD == 0, binoculars == -raw_ratio
    same = score_dual_base_instruct_baselines(logits_base, logits_base.clone(), input_ids)
    assert set(same.keys()) == {"binoculars", "binoculars_raw_ratio", "irm", "lapd"}
    assert abs(same["irm"]) < 1e-6
    assert abs(same["lapd"]) < 1e-6
    assert math.isclose(same["binoculars"], -same["binoculars_raw_ratio"], rel_tol=1e-9)

    # Boost Instruct logits on realized target tokens => positive IRM and higher Binoculars/LAPD
    logits_inst = logits_base.clone()
    for pos in range(t_len - 1):
        target = int(input_ids[0, pos + 1].item())
        logits_inst[0, pos, target] += 2.5

    shifted = score_dual_base_instruct_baselines(logits_base, logits_inst, input_ids)
    assert shifted["irm"] > 1.0
    assert shifted["binoculars"] > same["binoculars"]
    assert shifted["lapd"] > 0.0

    # Independent closed-form verification of IRM, Binoculars, and LAPD
    lb = logits_base[0, :-1, :].to(torch.float32)
    li = logits_inst[0, :-1, :].to(torch.float32)
    targets = input_ids[0, 1:].to(torch.long)
    log_pb = F.log_softmax(lb, dim=-1)
    log_pi = F.log_softmax(li, dim=-1)
    pb = torch.exp(log_pb)

    nll_i = -log_pi.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    nll_b = -log_pb.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    x_ent = -(pb * log_pi).sum(dim=-1)
    kl = (pb * (log_pb - log_pi)).sum(dim=-1)
    irm_tok = nll_b - nll_i
    lapd_tok = irm_tok + kl

    assert math.isclose(shifted["binoculars_raw_ratio"], float(nll_i.mean() / x_ent.mean()), rel_tol=1e-6)
    assert math.isclose(shifted["irm"], float(irm_tok.mean()), rel_tol=1e-6)
    assert math.isclose(shifted["lapd"], float(lapd_tok.mean() / max(float(lapd_tok.std()), 1e-6)), rel_tol=1e-6)


def test_score_cpd_suffix_alignment_and_short_edge_cases():
    full = torch.tensor([-3.0, -2.5, -1.0, -1.2, -0.8], dtype=torch.float32)
    pert = torch.tensor([-2.0, -2.2, -1.8], dtype=torch.float32)
    # Shared suffix of length 3: [-1.0, -1.2, -0.8] - [-2.0, -2.2, -1.8] = [1.0, 1.0, 1.0]
    assert math.isclose(score_cpd(full, pert), 1.0, rel_tol=1e-6)
    assert math.isnan(score_cpd(torch.tensor([-1.0]), pert))
    assert math.isnan(score_cpd(full, torch.tensor([])))


def test_estimate_phd_intrinsic_dim_manifolds_and_edge_cases():
    torch.manual_seed(2026)
    ambient_d = 32
    n_pts = 200

    # Smooth 2D linear manifold embedded orthogonally in R^32
    q2, _ = torch.linalg.qr(torch.randn(ambient_d, 2, dtype=torch.float64))
    h_2d = torch.rand(n_pts, 2, dtype=torch.float64) @ q2.T
    dim_2d = estimate_phd_intrinsic_dim(h_2d, k=10)

    # Smooth 8D linear manifold embedded orthogonally in R^32
    q8, _ = torch.linalg.qr(torch.randn(ambient_d, 8, dtype=torch.float64))
    h_8d = torch.rand(n_pts, 8, dtype=torch.float64) @ q8.T
    dim_8d = estimate_phd_intrinsic_dim(h_8d, k=10)

    assert 1.3 < dim_2d < 3.2, f"Expected ~2D estimate, got {dim_2d}"
    assert 5.0 < dim_8d < 11.0, f"Expected ~8D estimate, got {dim_8d}"
    assert dim_8d > dim_2d + 2.5

    # Edge cases: too few points (n <= 3 -> k_eff < 2) and identical/collapsed hidden states
    assert math.isnan(estimate_phd_intrinsic_dim(torch.randn(3, 8), k=8))
    assert math.isnan(estimate_phd_intrinsic_dim(torch.ones(20, 8), k=6))


# ---------------------------------------------------------------------------
# 2. Stats: AUROC, TPR@FPR, pAUROC, DeLong, Holm-Bonferroni, Bootstrap, Spline, LRT
# ---------------------------------------------------------------------------


def test_auroc_tpr_at_fpr_and_pauroc():
    y = np.array([0] * 100 + [1] * 100)
    hum_scores = np.linspace(0.0, 0.99, 100)
    ai_perfect = np.linspace(1.5, 2.5, 100)
    s_perfect = np.concatenate([hum_scores, ai_perfect])

    assert compute_auroc(y, s_perfect) == 1.0
    assert compute_auroc(y, -s_perfect) == 0.0

    tpr_1pct, tau = compute_tpr_at_fpr(y, s_perfect, target_fpr=0.01)
    assert tpr_1pct == 1.0
    assert math.isclose(tau, float(np.quantile(hum_scores, 0.99, method="higher")))
    assert float(np.mean(hum_scores >= tau)) <= 0.02

    # Partial AUROC: 1.0 for perfect separator; equals full AUROC when max_fpr=1.0
    assert math.isclose(compute_pauroc(y, s_perfect, max_fpr=0.01), 1.0, rel_tol=1e-9)

    rng = np.random.default_rng(17)
    s_mixed = np.concatenate([rng.normal(0.0, 1.0, 100), rng.normal(1.2, 1.0, 100)])
    assert math.isclose(
        compute_pauroc(y, s_mixed, max_fpr=1.0),
        compute_auroc(y, s_mixed),
        rel_tol=1e-9,
    )

    # Early-FPR advantage: detector A separates top AI tail cleanly while detector B does not
    s_early_good = np.concatenate([np.linspace(0, 1, 100), np.concatenate([np.full(50, 0.2), np.linspace(1.1, 2.0, 50)])])
    s_early_poor = np.concatenate([np.linspace(0, 1, 100), np.full(100, 0.95)])
    assert compute_pauroc(y, s_early_good, max_fpr=0.05) > compute_pauroc(y, s_early_poor, max_fpr=0.05)

    # NaN filtering and degenerate single-class guards
    s_with_nan = s_perfect.copy()
    s_with_nan[0] = np.nan
    s_with_nan[-1] = np.inf
    assert compute_auroc(y, s_with_nan) == 1.0
    assert math.isnan(compute_auroc(np.zeros(10, dtype=int), np.arange(10, dtype=float)))
    assert math.isnan(compute_pauroc(np.ones(10, dtype=int), np.arange(10, dtype=float)))
    tpr_nan, tau_nan = compute_tpr_at_fpr(np.zeros(10, dtype=int), np.arange(10, dtype=float))
    assert math.isnan(tpr_nan) and math.isnan(tau_nan)


def test_paired_delong_test_properties_and_edge_cases():
    rng = np.random.default_rng(42)
    y = np.array([0] * 120 + [1] * 120)
    s_strong = y * 2.0 + rng.normal(0.0, 1.0, size=len(y))
    s_weak = y * 0.3 + rng.normal(0.0, 1.0, size=len(y))

    # Identical scores => zero diff, p = 1.0
    res_same = paired_delong_test(y, s_strong, s_strong)
    assert math.isclose(res_same["auc1"], compute_auroc(y, s_strong), rel_tol=1e-12)
    assert res_same["diff"] == 0.0
    assert res_same["z"] == 0.0
    assert res_same["p_value"] == 1.0

    # Strong vs weak => statistically significant positive difference
    res_sw = paired_delong_test(y, s_strong, s_weak)
    res_ws = paired_delong_test(y, s_weak, s_strong)
    assert res_sw["diff"] > 0.25
    assert res_sw["z"] > 4.0
    assert res_sw["p_value"] < 1e-4

    # Exact anti-symmetry under swapping scores_1 <-> scores_2
    assert math.isclose(res_sw["diff"], -res_ws["diff"], rel_tol=1e-12)
    assert math.isclose(res_sw["z"], -res_ws["z"], rel_tol=1e-12)
    assert math.isclose(res_sw["p_value"], res_ws["p_value"], rel_tol=1e-12)

    # Joint NaN masking & small-sample guard (m < 2 or n < 2)
    s1_nan = s_strong.copy()
    s1_nan[5] = np.nan
    res_nan = paired_delong_test(y, s1_nan, s_weak)
    assert math.isfinite(res_nan["p_value"]) and res_nan["p_value"] < 1e-4

    res_tiny = paired_delong_test(np.array([0, 1, 1]), np.array([0.1, 0.8, 0.9]), np.array([0.2, 0.3, 0.4]))
    assert res_tiny["p_value"] == 1.0 and math.isnan(res_tiny["z"])


def test_holm_bonferroni_exact_step_down_and_edges():
    # Canonical worked example: sorted [0.005, 0.01, 0.03, 0.04] * [4, 3, 2, 1] = [0.02, 0.03, 0.06, 0.04]
    # Running max enforces monotonicity => [0.02, 0.03, 0.06, 0.06]; mapped back => [0.03, 0.06, 0.06, 0.02]
    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    expected = [0.03, 0.06, 0.06, 0.02]
    assert len(adj) == len(expected)
    for got, exp in zip(adj, expected):
        assert math.isclose(got, exp, rel_tol=1e-12)

    # Edge cases: empty, single element, upper clamp at 1.0
    assert holm_bonferroni([]) == []
    assert holm_bonferroni([0.042]) == [0.042]
    assert holm_bonferroni([0.6, 0.8]) == [1.0, 1.0]


def test_cluster_bootstrap_ci_reproducibility_and_edge_cases():
    rng = np.random.default_rng(99)
    n_groups = 60
    groups = np.repeat(np.arange(n_groups), 4)
    y = np.tile([0, 0, 1, 1], n_groups)
    scores = y * 1.4 + rng.normal(0.0, 1.0, size=len(y))

    ci1 = cluster_bootstrap_ci(y, scores, groups, compute_auroc, n_boot=300, alpha=0.05, seed=12345)
    ci2 = cluster_bootstrap_ci(y, scores, groups, compute_auroc, n_boot=300, alpha=0.05, seed=12345)
    assert ci1 == ci2
    assert math.isclose(ci1["point"], compute_auroc(y, scores), rel_tol=1e-12)
    assert 0.5 < ci1["ci_low"] <= ci1["point"] <= ci1["ci_high"] <= 1.0

    # Metric returning NaN everywhere yields NaN bounds cleanly
    ci_nan = cluster_bootstrap_ci(y, scores, groups, lambda _y, _s: float("nan"), n_boot=50, seed=1)
    assert math.isnan(ci_nan["point"]) and math.isnan(ci_nan["ci_low"]) and math.isnan(ci_nan["ci_high"])


def test_cubic_spline_residualize_removes_nonlinear_confound_and_preserves_signal():
    rng = np.random.default_rng(2026)
    n = 300
    z = rng.uniform(-2.0, 2.0, size=n)
    y = np.array([0] * 150 + [1] * 150)

    # Pure nonlinear confound: S = 0.6 * z^3 - 1.2 * z + small noise
    s_confound = 0.6 * (z ** 3) - 1.2 * z + rng.normal(0.0, 0.15, size=n)
    r_confound = cubic_spline_residualize(s_confound, z)
    assert np.all(np.isfinite(r_confound))
    # Default Ridge(alpha=1.0) removes >85% of nonlinear confound variance
    assert float(np.var(r_confound)) < 0.15 * float(np.var(s_confound))
    # Weakly regularized spline recovers near-noise floor
    r_confound_tight = cubic_spline_residualize(s_confound, z, alpha=1e-2)
    assert float(np.std(r_confound_tight)) < 0.25 * float(np.std(s_confound))

    # Nonlinear confound + independent true signal Y, fit strictly on dev mask
    fit_mask = np.zeros(n, dtype=bool)
    fit_mask[:75] = True
    fit_mask[150:225] = True
    s_signal = 0.8 * (z ** 3) - 0.5 * (z ** 2) + 1.5 * y + rng.normal(0.0, 0.35, size=n)
    s_signal[10] = np.nan  # verify NaN preservation

    r_signal = cubic_spline_residualize(s_signal, z, fit_mask=fit_mask)
    assert math.isnan(r_signal[10])
    test_mask = ~fit_mask
    assert compute_auroc(y[test_mask], r_signal[test_mask]) > 0.93

    # Insufficient training rows (< 12) returns all-NaN cleanly
    r_small = cubic_spline_residualize(s_confound[:8], z[:8])
    assert np.all(np.isnan(r_small))


def test_nested_logistic_lrt_signal_noise_and_collinearity():
    rng = np.random.default_rng(777)
    n = 300
    z = rng.normal(size=(n, 2))
    y = (0.7 * z[:, 0] + rng.normal(size=n) > 0.0).astype(int)

    # Independent strong candidate => large chi^2 stat, tiny p-value
    s_informative = 1.8 * y + rng.normal(0.0, 0.8, size=n)
    res_sig = nested_logistic_lrt(y, z, s_informative)
    assert res_sig["n"] == n
    assert res_sig["lrt_stat"] > 30.0
    assert res_sig["p_value"] < 1e-6

    # Pure independent noise => non-significant
    s_noise = rng.normal(size=n)
    res_noise = nested_logistic_lrt(y, z, s_noise)
    assert res_noise["lrt_stat"] >= 0.0
    assert res_noise["p_value"] > 0.05

    # Perfectly collinear candidate (2.0 * z[:, 0]) => near-zero LRT gain
    res_collinear = nested_logistic_lrt(y, z, 2.0 * z[:, 0])
    assert res_collinear["lrt_stat"] < 1e-3
    assert res_collinear["p_value"] > 0.95

    # 1D base_covariates + NaN masking + tiny sample guard
    z_1d = z[:, 0].copy()
    z_1d[0] = np.nan
    res_1d = nested_logistic_lrt(y, z_1d, s_informative)
    assert res_1d["n"] == n - 1 and res_1d["p_value"] < 1e-6

    res_tiny = nested_logistic_lrt(np.array([0, 1, 0, 1]), np.arange(4, dtype=float), np.arange(4, dtype=float))
    assert res_tiny["lrt_stat"] == 0.0 and res_tiny["p_value"] == 1.0


def test_stage0_kill_gate_numerical_fail_and_tier2_pivot():
    rng = np.random.default_rng(314)
    n_dev, n_gate = 120, 240
    y_dev = np.array([0] * 60 + [1] * 60)
    y_gate = np.array([0] * 120 + [1] * 120)
    iso_mask = np.ones(n_gate, dtype=bool)
    z_dev = rng.normal(size=(n_dev, 3))
    z_gate = rng.normal(size=(n_gate, 3))
    noise_dev = rng.normal(size=n_dev)
    noise_gate = rng.normal(size=n_gate)
    strong_dev = 1.8 * y_dev + rng.normal(scale=0.7, size=n_dev)
    strong_gate = 1.8 * y_gate + rng.normal(scale=0.7, size=n_gate)

    # Numerical gate failure overrides passing detection tiers
    res_num = evaluate_stage0_kill_gate(
        y_dev=y_dev, y_gate=y_gate, iso_mask_gate=iso_mask,
        s_c1_dev=strong_dev, s_c1_gate=strong_gate,
        s_c3a_dev=strong_dev, s_c3a_gate=strong_gate,
        s_c1_rshuf_gate=noise_gate, s_c3a_shuf_gate=noise_gate,
        ku_hL_cka_dev=noise_dev, ku_hL_cka_gate=noise_gate,
        j_eq_i_dev=noise_dev, j_eq_i_gate=noise_gate,
        h_space_dev=noise_dev, h_space_gate=noise_gate,
        scalar_stack_dev=z_dev, scalar_stack_gate=z_gate,
        vjp_rel_err_fp32=2e-4, vjp_rel_err_bf16=1e-3, cross_family_j_cka=0.85,
        thresholds=Stage0Thresholds(),
    )
    assert res_num["decision"] == "HALT_NUMERICAL_FAIL"
    assert not res_num["numerical_gate"]["pass"]

    # Tier 2 passes while Tier 1 fails -> PIVOT_TIER2_ONLY
    res_t2 = evaluate_stage0_kill_gate(
        y_dev=y_dev, y_gate=y_gate, iso_mask_gate=iso_mask,
        s_c1_dev=strong_dev, s_c1_gate=strong_gate,
        s_c3a_dev=noise_dev, s_c3a_gate=noise_gate,
        s_c1_rshuf_gate=noise_gate, s_c3a_shuf_gate=noise_gate,
        ku_hL_cka_dev=noise_dev, ku_hL_cka_gate=noise_gate,
        j_eq_i_dev=noise_dev, j_eq_i_gate=noise_gate,
        h_space_dev=noise_dev, h_space_gate=noise_gate,
        scalar_stack_dev=z_dev, scalar_stack_gate=z_gate,
        vjp_rel_err_fp32=1e-6, vjp_rel_err_bf16=1e-3, cross_family_j_cka=0.85,
    )
    assert res_t2["decision"] == "PIVOT_TIER2_ONLY"
    assert res_t2["tier2_S_C1"]["pass"] and not res_t2["tier1_S_C3a"]["pass"]


# ---------------------------------------------------------------------------
# 3. SHA-256 Manifest Generation & CLI Verification
# ---------------------------------------------------------------------------


def test_write_sha256_manifest_and_cli_verifier(tmp_path):
    vm = _load_verify_manifests_module()
    manifests_dir = tmp_path / "results" / "manifests"
    artifacts_dir = tmp_path / "artifacts_tmp" / "atomic_j"
    manifests_dir.mkdir(parents=True)
    artifacts_dir.mkdir(parents=True)

    metrics_file = manifests_dir / "toy_metrics.json"
    metrics_file.write_text('{"auroc": 0.85}\n', encoding="utf-8")
    tensor_file = artifacts_dir / "toy_j.pt"
    tensor_file.write_bytes(b"synthetic-tensor-payload-bytes")
    missing_file = tmp_path / "does_not_exist.json"

    manifest_path = manifests_dir / "toy_manifest.json"
    payload = write_sha256_manifest(
        [metrics_file, tensor_file, missing_file],
        manifest_path,
        extra_meta={"tag": "toy_run"},
    )
    assert len(payload["files"]) == 2
    assert payload["metadata"] == {"tag": "toy_run"}
    assert payload["files"][0]["sha256"] == sha256_file(metrics_file)
    assert payload["files"][1]["sha256"] == hashlib.sha256(b"synthetic-tensor-payload-bytes").hexdigest()

    # 1. All files present (committed + artifacts_tmp) -> pass
    rep_ok = vm.verify_manifests(manifests_dir, tmp_path / "artifacts_tmp", repo_root=tmp_path)
    assert rep_ok["ok"] is True
    assert rep_ok["counts"]["VERIFIED_COMMITTED"] == 1
    assert rep_ok["counts"]["VERIFIED_ARTIFACTS_TMP"] == 1

    # 2. Clean CI checkout (no artifacts_tmp) -> .pt reported as EXTERNAL_ABSENT, still exits 0 unless --strict-all
    rep_ci = vm.verify_manifests(manifests_dir, tmp_path / "no_artifacts_tmp", repo_root=tmp_path)
    assert rep_ci["ok"] is True
    assert rep_ci["counts"]["VERIFIED_COMMITTED"] == 1
    assert rep_ci["counts"]["EXTERNAL_ABSENT"] == 1

    rep_strict = vm.verify_manifests(
        manifests_dir, tmp_path / "no_artifacts_tmp", strict_all=True, repo_root=tmp_path
    )
    assert rep_strict["ok"] is False
    assert rep_strict["counts"]["MISSING_COMMITTED"] == 1

    # 3. Tampered file -> hash mismatch -> fails non-zero
    metrics_file.write_text('{"auroc": 0.99}\n', encoding="utf-8")
    rep_bad_hash = vm.verify_manifests(manifests_dir, tmp_path / "artifacts_tmp", repo_root=tmp_path)
    assert rep_bad_hash["ok"] is False
    assert rep_bad_hash["counts"]["MISMATCH"] == 1
    assert vm.main(["--manifests-dir", str(manifests_dir), "--artifacts-dir", str(tmp_path / "artifacts_tmp")]) == 1

    # Restore valid metrics file, then test malformed manifest -> fails non-zero
    metrics_file.write_text('{"auroc": 0.85}\n', encoding="utf-8")
    bad_manifest = manifests_dir / "broken_manifest.json"
    bad_manifest.write_text("{not-valid-json", encoding="utf-8")
    rep_malformed = vm.verify_manifests(manifests_dir, tmp_path / "artifacts_tmp", repo_root=tmp_path)
    assert rep_malformed["ok"] is False
    assert rep_malformed["counts"]["MALFORMED"] == 1

    # Path traversal in manifest -> rejected as MALFORMED
    bad_manifest.write_text(
        json.dumps({"files": [{"path": "../escape.json", "bytes": 1, "sha256": "0" * 64}]}),
        encoding="utf-8",
    )
    rep_traversal = vm.verify_manifests(manifests_dir, tmp_path / "artifacts_tmp", repo_root=tmp_path)
    assert rep_traversal["ok"] is False
    assert rep_traversal["counts"]["MALFORMED"] == 1
