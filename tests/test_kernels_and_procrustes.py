"""P0-3 & P1-1 unit tests: exact cosine kernel formula, GL(d) vs O(d) invariance,
debiased CKA, symmetrized rectangular Procrustes, eta>=0.1 floor, and rho_op.
"""

from __future__ import annotations

import numpy as np
import torch

from orthogauge.kernels import compute_word_centered_cosine_kernel, debiased_cka, score_doc_ks_suite
from orthogauge.procrustes import (
    fit_procrustes_map,
    score_local_gram_cka,
    score_nl_j_decomp,
    score_procrustes_delta_j,
)


def test_kernel_exact_equivalence_without_matrix_sqrt():
    """Verify fast O(N*T*d) kernel equals explicit G = V_bar @ Sigma_tilde @ V_bar^T to machine precision."""
    torch.manual_seed(11)
    n, t, d = 48, 30, 64
    v = torch.randn(n, d, dtype=torch.float64)
    h = torch.randn(t, d, dtype=torch.float64)
    beta = 0.05

    k_fast = compute_word_centered_cosine_kernel(v, h, beta=beta, deflate_top1_pc=True)

    # Explicit reference construction
    v_bar = v - v.mean(dim=0, keepdim=True)
    h_c = h - h.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(h_c, full_matrices=False)
    e1 = vh[0]
    h_perp1 = h_c - torch.outer(h_c @ e1, e1)
    sigma = (h_perp1.T @ h_perp1) / (t - 1)
    sigma_tilde = (1.0 - beta) * sigma + beta * (torch.trace(sigma) / d) * torch.eye(d, dtype=torch.float64)
    g_ref = v_bar @ sigma_tilde @ v_bar.T
    diag = torch.sqrt(torch.diagonal(g_ref))
    k_ref = (g_ref / torch.outer(diag, diag)).numpy()

    assert np.max(np.abs(k_fast - k_ref)) < 1e-13


def test_kernel_gl_vs_orthogonal_invariance():
    """P0-3: Strictly GL(d)-invariant at beta=0 (no PC deflation); O(d)-invariant at beta=0.05 + PC deflation."""
    torch.manual_seed(22)
    n, t, d = 40, 24, 32
    v = torch.randn(n, d, dtype=torch.float64)
    h = torch.randn(t, d, dtype=torch.float64)

    # Random invertible non-orthogonal M in GL(d)
    m = torch.randn(d, d, dtype=torch.float64) + 3.0 * torch.eye(d, dtype=torch.float64)
    m_inv_t = torch.linalg.inv(m).T
    # Under h -> h M^T (i.e. column vector M h), dual vector transforms as v -> v M^{-1} (M^{-T} v)
    h_gl = h @ m.T
    v_gl = v @ m_inv_t.T  # so v_gl @ h_gl.T == v @ h.T identically!

    # 1. At beta=0, deflate_top1_pc=False: strictly GL(d)-invariant!
    k0_orig = compute_word_centered_cosine_kernel(v, h, beta=0.0, deflate_top1_pc=False)
    k0_gl = compute_word_centered_cosine_kernel(v_gl, h_gl, beta=0.0, deflate_top1_pc=False)
    assert np.max(np.abs(k0_orig - k0_gl)) < 1e-12

    # 2. At beta=0.05, deflate_top1_pc=True: strictly O(d)-invariant!
    q, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
    h_orth = h @ q.T
    v_orth = v @ q.T
    k1_orig = compute_word_centered_cosine_kernel(v, h, beta=0.05, deflate_top1_pc=True)
    k1_orth = compute_word_centered_cosine_kernel(v_orth, h_orth, beta=0.05, deflate_top1_pc=True)
    assert np.max(np.abs(k1_orig - k1_orth)) < 1e-12

    # 3. Confirm GL(d) breaks at beta=0.05 + Euclidean PC deflation (matches Reviewer D P0-3!)
    k1_gl = compute_word_centered_cosine_kernel(v_gl, h_gl, beta=0.05, deflate_top1_pc=True)
    assert np.max(np.abs(k1_orig - k1_gl)) > 0.01


def test_debiased_cka_and_doc_ks_suite():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(64, 16))
    k = x @ x.T
    assert abs(debiased_cka(k, 2.5 * k) - 1.0) < 1e-10

    y = rng.normal(size=(64, 16))
    l = y @ y.T
    assert abs(debiased_cka(k, l)) < 0.25

    torch.manual_seed(9)
    n, t, da, db = 48, 24, 32, 40
    va = torch.randn(n, da)
    vb = torch.randn(n, db)
    ua = torch.randn(n, da)
    ub = torch.randn(n, db)
    res = score_doc_ks_suite(
        v_a=va, v_b=vb, u_a=ua, u_b=ub,
        h_ell_a=torch.randn(t, da), h_ell_b=torch.randn(t, db),
        h_L_a=torch.randn(t, da), h_L_b=torch.randn(t, db),
    )
    for key in ("ks_cka", "ku_hl_cka", "ku_hL_cka", "s_c3a", "s_c3a_vs_hL", "ks_shuf_cka", "s_c3a_shuf"):
        assert np.isfinite(res[key]), f"Non-finite {key}"


def test_procrustes_symmetry_eta_floor_and_nl_j_decomp():
    """P1-1: Symmetrized S_C1 for rectangular d_A != d_B, default eta=1.0, eta>=0.1 floor, rho_op."""
    torch.manual_seed(33)
    da, db = 48, 64
    xa = torch.randn(200, da)
    # Embed xa orthogonally into R^{64}
    q_true, _ = torch.linalg.qr(torch.randn(db, da))
    yb = xa @ q_true.T + 0.01 * torch.randn(200, db)

    pmap_ab = fit_procrustes_map(xa, yb)  # default eta=1.0
    assert pmap_ab.eta == 1.0 and pmap_ab.method == "orthogonal"
    pmap_ba = fit_procrustes_map(yb, xa)

    # Whitened map must enforce eta >= 0.1 floor
    pmap_w = fit_procrustes_map(xa, yb, eta=0.001, eta_floor=0.1)
    assert pmap_w.eta == 0.1 and pmap_w.method == "whitened"

    # Symmetrized S_C1 must be strictly symmetric under swapping A <-> B
    ga = torch.randn(16, da)
    gb = torch.randn(16, db)
    res_ab = score_procrustes_delta_j(ga, gb, pmap_ab)
    res_ba = score_procrustes_delta_j(gb, ga, pmap_ba)
    assert abs(res_ab["s_c1"] - res_ba["s_c1"]) < 1e-5
    # Verify individual directions can differ when d_A != d_B
    assert abs(res_ab["s_c1_ab"] - res_ab["s_c1_ba"]) > 1e-4

    # Local-Gram-CKA
    lg = score_local_gram_cka(ga, ga @ q_true.T)
    assert abs(lg - 1.0) < 1e-5

    # NL-J-Decomp explicit rho_op
    j_ref = torch.eye(da) + 0.2 * torch.randn(da, da)
    u_t = torch.randn(12, da)
    u_null = torch.randn(da)
    g_diag = u_t @ j_ref
    g_null_diag = (u_null.unsqueeze(0) @ j_ref).expand(12, da)
    sc2 = score_nl_j_decomp(g_diag, u_t, j_ref, g_null_diag, u_null)
    assert abs(sc2["s_c2_raw"] - 1.0) < 1e-5
    assert abs(sc2["rho_op_mean"] - 1.0) < 1e-5
    assert abs(sc2["s_c2"]) < 1e-5  # Perfect cancellation when contextual J == reference J!
