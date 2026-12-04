"""P1-1: Orthogonal & shrinkage-whitened Procrustes maps, symmetrized S_C1, S_C2 (NL-J-Decomp),
and rotation-free Local-Gram-CKA (S_C3b).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from orthogauge.kernels import debiased_cka


@dataclass(frozen=True)
class ProcrustesMap:
    """Bidirectional linear map between two observer spaces R^{d_A} <-> R^{d_B}."""

    w_a_to_b: torch.Tensor  # [d_B, d_A]
    w_b_to_a: torch.Tensor  # [d_A, d_B]
    eta: float
    method: str  # "orthogonal", "whitened", or "shuffled"


def _sym_matrix_power(mat: torch.Tensor, power: float, eps: float = 1e-8) -> torch.Tensor:
    """Symmetric matrix power via eigendecomposition in float64."""
    eigvals, eigvecs = torch.linalg.eigh(mat.to(torch.float64))
    eigvals = torch.clamp(eigvals, min=eps)
    return (eigvecs * (eigvals ** power).unsqueeze(0)) @ eigvecs.transpose(0, 1)


def fit_procrustes_map(
    x_a: torch.Tensor,
    y_b: torch.Tensor,
    *,
    eta: float = 1.0,
    eta_floor: float = 0.1,
    shuffle_seed: Optional[int] = None,
) -> ProcrustesMap:
    """Fit orthogonal (default eta=1.0) or shrinkage-whitened Procrustes map (P1-1).

    Args:
        x_a: Anchor matrix for Model A, shape [N_anchors, d_A].
        y_b: Anchor matrix for Model B, shape [N_anchors, d_B].
        eta: Shrinkage weight toward isotropic covariance.
            eta == 1.0 gives exact plain orthogonal Procrustes R_{A->B} (P1-1 default).
            eta < 1.0 enforces floor eta >= eta_floor (0.1) to prevent whitening blow-up.
        shuffle_seed: If provided, randomly permute rows of y_b to construct null map R^{shuf}.
    """
    if x_a.shape[0] != y_b.shape[0]:
        raise ValueError(f"Anchor row mismatch: {x_a.shape[0]} vs {y_b.shape[0]}")

    x64 = x_a.to(torch.float64)
    y64 = y_b.to(torch.float64)
    if shuffle_seed is not None:
        gen = torch.Generator(device=y64.device)
        gen.manual_seed(int(shuffle_seed))
        perm = torch.randperm(y64.shape[0], generator=gen, device=y64.device)
        y64 = y64[perm]

    # Column-center over anchor words F
    xc = x64 - x64.mean(dim=0, keepdim=True)
    yc = y64 - y64.mean(dim=0, keepdim=True)
    n_anchors, d_a = xc.shape
    d_b = yc.shape[1]

    if eta >= 1.0 - 1e-12:
        # Plain orthogonal Procrustes (zero hyperparameters)
        cross = yc.transpose(0, 1) @ xc  # [d_B, d_A]
        u, _, vh = torch.linalg.svd(cross, full_matrices=False)
        r_ab = u @ vh  # [d_B, d_A]
        r_ba = r_ab.transpose(0, 1)  # [d_A, d_B]
        method = "shuffled" if shuffle_seed is not None else "orthogonal"
        return ProcrustesMap(
            w_a_to_b=r_ab.to(torch.float32),
            w_b_to_a=r_ba.to(torch.float32),
            eta=1.0,
            method=method,
        )

    eff_eta = max(float(eta), float(eta_floor))
    s_a = (xc.transpose(0, 1) @ xc) / float(n_anchors)
    s_b = (yc.transpose(0, 1) @ yc) / float(n_anchors)
    eye_a = torch.eye(d_a, dtype=torch.float64, device=xc.device)
    eye_b = torch.eye(d_b, dtype=torch.float64, device=yc.device)
    c_a = (1.0 - eff_eta) * s_a + eff_eta * (torch.trace(s_a) / float(d_a)) * eye_a
    c_b = (1.0 - eff_eta) * s_b + eff_eta * (torch.trace(s_b) / float(d_b)) * eye_b

    c_a_inv_sqrt = _sym_matrix_power(c_a, -0.5)
    c_a_sqrt = _sym_matrix_power(c_a, 0.5)
    c_b_inv_sqrt = _sym_matrix_power(c_b, -0.5)
    c_b_sqrt = _sym_matrix_power(c_b, 0.5)

    xw = xc @ c_a_inv_sqrt
    yw = yc @ c_b_inv_sqrt
    cross = yw.transpose(0, 1) @ xw  # [d_B, d_A]
    u, _, vh = torch.linalg.svd(cross, full_matrices=False)
    r_ab = u @ vh  # [d_B, d_A]

    w_ab = c_b_sqrt @ r_ab @ c_a_inv_sqrt
    w_ba = c_a_sqrt @ r_ab.transpose(0, 1) @ c_b_inv_sqrt
    method = "shuffled" if shuffle_seed is not None else "whitened"
    return ProcrustesMap(
        w_a_to_b=w_ab.to(torch.float32),
        w_b_to_a=w_ba.to(torch.float32),
        eta=eff_eta,
        method=method,
    )


def evaluate_procrustes_transfer_cosine(
    pmap: ProcrustesMap,
    x_a_val: torch.Tensor,
    y_b_val: torch.Tensor,
) -> Dict[str, float]:
    """Measure held-out anchor transfer cosine (both directions and symmetrized)."""
    xa = x_a_val.to(torch.float32)
    yb = y_b_val.to(torch.float32)
    xa = xa - xa.mean(dim=0, keepdim=True)
    yb = yb - yb.mean(dim=0, keepdim=True)

    pred_b = xa @ pmap.w_a_to_b.to(xa.device).transpose(0, 1)
    pred_a = yb @ pmap.w_b_to_a.to(yb.device).transpose(0, 1)
    cos_ab = torch.nn.functional.cosine_similarity(pred_b, yb, dim=-1).mean().item()
    cos_ba = torch.nn.functional.cosine_similarity(xa, pred_a, dim=-1).mean().item()
    return {
        "cos_a_to_b": float(cos_ab),
        "cos_b_to_a": float(cos_ba),
        "cos_sym": float(0.5 * (cos_ab + cos_ba)),
    }


def score_procrustes_delta_j(
    g_a_perp: torch.Tensor,
    g_b_perp: torch.Tensor,
    pmap: ProcrustesMap,
    *,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """P1-1 Symmetrized S_C1 (`Procrustes-DeltaJ`) score over M synchronized spans.

    S_C1(x) = (1 / 2M) sum_m [ cos(W_{A->B} g_{A,m}^perp, g_{B,m}^perp)
                              + cos(g_{A,m}^perp, W_{B->A} g_{B,m}^perp) ]
    Filters out degenerate near-zero residual spans (||g^perp|| < eps).
    """
    if g_a_perp.shape[0] == 0 or g_b_perp.shape[0] == 0:
        return {"s_c1": float("nan"), "s_c1_ab": float("nan"), "s_c1_ba": float("nan"), "n_valid_spans": 0}

    ga = g_a_perp.to(torch.float32)
    gb = g_b_perp.to(torch.float32)
    w_ab = pmap.w_a_to_b.to(device=ga.device, dtype=torch.float32)
    w_ba = pmap.w_b_to_a.to(device=gb.device, dtype=torch.float32)

    na = ga.norm(dim=-1)
    nb = gb.norm(dim=-1)
    valid = (na > eps) & (nb > eps)
    if not bool(valid.any().item()):
        return {"s_c1": float("nan"), "s_c1_ab": float("nan"), "s_c1_ba": float("nan"), "n_valid_spans": 0}

    ga_v = ga[valid]
    gb_v = gb[valid]
    mapped_b = ga_v @ w_ab.transpose(0, 1)
    mapped_a = gb_v @ w_ba.transpose(0, 1)

    cos_ab = torch.nn.functional.cosine_similarity(mapped_b, gb_v, dim=-1, eps=eps)
    cos_ba = torch.nn.functional.cosine_similarity(ga_v, mapped_a, dim=-1, eps=eps)
    s_ab = float(cos_ab.mean().item())
    s_ba = float(cos_ba.mean().item())
    return {
        "s_c1": float(0.5 * (s_ab + s_ba)),
        "s_c1_ab": s_ab,
        "s_c1_ba": s_ba,
        "n_valid_spans": int(valid.sum().item()),
    }


def score_local_gram_cka(
    g_a_perp: torch.Tensor,
    g_b_perp: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> float:
    """Rotation-free Local-Gram-CKA (S_C3b): dCKA of within-document M x M span cosine kernels."""
    if g_a_perp.shape[0] < 4 or g_b_perp.shape[0] < 4:
        return float("nan")
    ga = g_a_perp.to(torch.float64)
    gb = g_b_perp.to(torch.float64)
    ga = ga - ga.mean(dim=0, keepdim=True)
    gb = gb - gb.mean(dim=0, keepdim=True)
    ga_n = ga / torch.clamp(ga.norm(dim=-1, keepdim=True), min=eps)
    gb_n = gb / torch.clamp(gb.norm(dim=-1, keepdim=True), min=eps)
    ka = (ga_n @ ga_n.transpose(0, 1)).cpu().numpy()
    kb = (gb_n @ gb_n.transpose(0, 1)).cpu().numpy()
    return float(debiased_cka(ka, kb))


def score_nl_j_decomp(
    g_diag: torch.Tensor,
    u_targets: torch.Tensor,
    j_ell_ref: torch.Tensor,
    g_null_diag: torch.Tensor,
    u_null: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Single-model NL-J-Decomp (S_C2) with explicit P1-1 rho_op(x, t) operator typicality control.

    delta_g_t = g_diag_t - u_{x_{t+1}} = (J_{ell->L}^{diag}(x; t) - I)^T u_{x_{t+1}}
    delta_v_t = (J_ell^{ref} - I)^T u_{x_{t+1}}
    rho_op(x, t) = cos((J_{ell->L}^{diag}(x; t) - I)^T u_null, (J_ell^{ref} - I)^T u_null)
    S_C2(x) = mean_t [ cos(delta_g_t, delta_v_t) - rho_op(x, t) ]
    """
    g = g_diag.to(torch.float32)
    u = u_targets.to(device=g.device, dtype=torch.float32)
    j = j_ell_ref.to(device=g.device, dtype=torch.float32)
    g_null = g_null_diag.to(device=g.device, dtype=torch.float32)
    un = u_null.to(device=g.device, dtype=torch.float32).reshape(1, -1)

    delta_g = g - u
    delta_v = (u @ j) - u
    cos_tok = torch.nn.functional.cosine_similarity(delta_g, delta_v, dim=-1, eps=eps)

    delta_g_null = g_null - un
    delta_v_null = (un @ j) - un
    rho_op = torch.nn.functional.cosine_similarity(delta_g_null, delta_v_null, dim=-1, eps=eps)

    return {
        "s_c2": float((cos_tok - rho_op).mean().item()),
        "s_c2_raw": float(cos_tok.mean().item()),
        "rho_op_mean": float(rho_op.mean().item()),
    }
