"""P0-3: Exact word-centered cosine kernel K_S, debiased CKA, Doc-KS-Lift (S_C3a),
mandatory Final-Layer Logit-Cov CKA control (K_{U, h_L}), and word-label-shuffled null K_S^{B,pi}.

Invariance guarantee (verified by unit tests):
- At beta=0 and deflate_top1_pc=False: strictly GL(d)-invariant.
- At beta>0 (default beta=0.05) and/or deflate_top1_pc=True: strictly O(d)-orthogonal-invariant.
Computed in O(N*T*d + N^2*T) via (V_bar H_{perp 1}^T)(H_{perp 1} V_bar^T) without any O(d^3) matrix sqrt!
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch


def debiased_cka(k_mat: np.ndarray, l_mat: np.ndarray, eps: float = 1e-12) -> float:
    """Exact unbiased HSIC-based debiased CKA (Song et al. 2012; Murphy & Brostow 2026 Eq. 4).

    Independent kernels score 0 in expectation; proportional similarity matrices score 1.
    """
    k = np.asarray(k_mat, dtype=np.float64)
    l = np.asarray(l_mat, dtype=np.float64)
    if k.shape != l.shape or k.ndim != 2 or k.shape[0] != k.shape[1]:
        raise ValueError(f"Expected matching square matrices, got {k.shape} and {l.shape}")
    n = k.shape[0]
    if n < 4:
        return float("nan")

    kt = k.copy()
    lt = l.copy()
    np.fill_diagonal(kt, 0.0)
    np.fill_diagonal(lt, 0.0)

    def _hsic_u(a: np.ndarray, b: np.ndarray) -> float:
        sum_a = a.sum()
        sum_b = b.sum()
        row_a = a.sum(axis=1)
        row_b = b.sum(axis=1)
        tr_ab = float(np.sum(a * b))  # since symmetric, tr(A B) = sum_{ij} A_{ij} B_{ij}
        term2 = (sum_a * sum_b) / ((n - 1) * (n - 2))
        term3 = (2.0 / (n - 2)) * float(np.dot(row_a, row_b))
        return (tr_ab + term2 - term3) / (n * (n - 3))

    hsic_kl = _hsic_u(kt, lt)
    hsic_kk = _hsic_u(kt, kt)
    hsic_ll = _hsic_u(lt, lt)
    denom = np.sqrt(max(hsic_kk, eps) * max(hsic_ll, eps))
    if denom <= eps:
        return 0.0
    return float(hsic_kl / denom)


def compute_word_centered_cosine_kernel(
    probe_matrix: torch.Tensor,
    hidden_states: torch.Tensor,
    *,
    beta: float = 0.05,
    deflate_top1_pc: bool = True,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute exact P0-3 word-centered cosine kernel K[s, t] = G_{st} / sqrt(G_{ss} G_{tt}).

    Here G = V_bar @ Sigma_tilde_h @ V_bar^T, where:
      - V_bar = V - mean(V, dim=0) (word-centered probe rows, shape [N, d])
      - H_c = H - mean(H, dim=0) (position-centered hidden states, shape [T, d])
      - H_perp1 removes the top-1 principal component of H_c (if deflate_top1_pc=True)
      - Sigma_perp1 = (1 / max(T-1, 1)) * H_perp1^T H_perp1
      - Sigma_tilde_h = (1 - beta) * Sigma_perp1 + beta * (tr(Sigma_perp1) / d) * I

    Computed directly via Z = V_bar @ H_perp1^T (zero O(d^3) matrix square root!).
    """
    v = probe_matrix.to(torch.float64)
    h = hidden_states.to(device=v.device, dtype=torch.float64)
    if v.ndim != 2 or h.ndim != 2 or v.shape[1] != h.shape[1]:
        raise ValueError(f"Shape mismatch: probe_matrix={tuple(v.shape)}, hidden_states={tuple(h.shape)}")

    t_len, d_model = h.shape
    if t_len < 2:
        raise ValueError(f"Need at least 2 token positions for covariance kernel, got {t_len}")

    # 1. Word-center probe rows
    v_bar = v - v.mean(dim=0, keepdim=True)

    # 2. Position-center hidden states & optionally deflate top-1 PC
    h_c = h - h.mean(dim=0, keepdim=True)
    if deflate_top1_pc and t_len >= 2:
        # Thin SVD on [T, d] (T <= 512) is fast and exact
        _, s_vals, vh = torch.linalg.svd(h_c, full_matrices=False)
        if s_vals.numel() > 0 and float(s_vals[0].item()) > 0.0:
            e1 = vh[0]  # [d]
            h_eff = h_c - torch.outer(h_c @ e1, e1)
        else:
            h_eff = h_c
    else:
        h_eff = h_c

    denom_t = float(max(t_len - 1, 1))
    # Z = V_bar @ H_eff^T -> [N, T]; Z Z^T / (T-1) == V_bar @ Sigma_perp1 @ V_bar^T
    z = v_bar @ h_eff.transpose(0, 1)
    gram = ((1.0 - float(beta)) / denom_t) * (z @ z.transpose(0, 1))

    if beta > 0.0:
        trace_sigma = float((h_eff * h_eff).sum().item()) / denom_t
        gram = gram + (float(beta) * trace_sigma / float(d_model)) * (v_bar @ v_bar.transpose(0, 1))

    # 3. Exact cosine normalization: K[s, t] = G_{st} / sqrt(G_{ss} G_{tt})
    diag = torch.clamp(torch.diagonal(gram), min=eps)
    inv_sqrt = torch.rsqrt(diag)
    k_cos = gram * inv_sqrt.unsqueeze(1) * inv_sqrt.unsqueeze(0)
    k_cos = torch.clamp(k_cos, min=-1.0, max=1.0)
    return k_cos.detach().cpu().numpy()


def score_doc_ks_suite(
    *,
    v_a: torch.Tensor,
    v_b: torch.Tensor,
    u_a: torch.Tensor,
    u_b: torch.Tensor,
    h_ell_a: torch.Tensor,
    h_ell_b: torch.Tensor,
    h_L_a: torch.Tensor,
    h_L_b: torch.Tensor,
    beta: float = 0.05,
    deflate_top1_pc: bool = True,
    shuffle_perm: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute Tier-1 Doc-KS-Lift (S_C3a) AND all mandatory P0-3 / P1-5 controls for one doc.

    Returns:
      - ks_cka: dCKA(K_S^A(x), K_S^B(x))
      - ku_hl_cka: dCKA(K_{U, h_ell}^A(x), K_{U, h_ell}^B(x))  (static layer-ell control, J=I)
      - ku_hL_cka: dCKA(K_{U, h_L}^A(x), K_{U, h_L}^B(x))      (P0-3 mandatory Final-Layer Logit-Cov CKA!)
      - s_c3a: ks_cka - ku_hl_cka                              (Primary Doc-KS-Lift)
      - s_c3a_vs_hL: ks_cka - ku_hL_cka                        (P0-3 ablated lift subtracting final-layer logit cov)
      - ks_shuf_cka: dCKA(K_S^A(x), K_S^{B, pi}(x))            (P1-5 word-label-shuffled null)
      - s_c3a_shuf: ks_shuf_cka - dCKA(K_{U, h_ell}^A, K_{U, h_ell}^{B, pi})
    """
    ks_a = compute_word_centered_cosine_kernel(v_a, h_ell_a, beta=beta, deflate_top1_pc=deflate_top1_pc)
    ks_b = compute_word_centered_cosine_kernel(v_b, h_ell_b, beta=beta, deflate_top1_pc=deflate_top1_pc)
    ku_hl_a = compute_word_centered_cosine_kernel(u_a, h_ell_a, beta=beta, deflate_top1_pc=deflate_top1_pc)
    ku_hl_b = compute_word_centered_cosine_kernel(u_b, h_ell_b, beta=beta, deflate_top1_pc=deflate_top1_pc)
    ku_hL_a = compute_word_centered_cosine_kernel(u_a, h_L_a, beta=beta, deflate_top1_pc=deflate_top1_pc)
    ku_hL_b = compute_word_centered_cosine_kernel(u_b, h_L_b, beta=beta, deflate_top1_pc=deflate_top1_pc)

    ks_cka = debiased_cka(ks_a, ks_b)
    ku_hl_cka = debiased_cka(ku_hl_a, ku_hl_b)
    ku_hL_cka = debiased_cka(ku_hL_a, ku_hL_b)

    if shuffle_perm is None:
        rng = np.random.default_rng(20261204)
        shuffle_perm = rng.permutation(ks_b.shape[0])
    idx = np.asarray(shuffle_perm, dtype=np.int64)
    ks_b_pi = ks_b[np.ix_(idx, idx)]
    ku_hl_b_pi = ku_hl_b[np.ix_(idx, idx)]
    ks_shuf_cka = debiased_cka(ks_a, ks_b_pi)
    ku_hl_shuf_cka = debiased_cka(ku_hl_a, ku_hl_b_pi)

    return {
        "ks_cka": float(ks_cka),
        "ku_hl_cka": float(ku_hl_cka),
        "ku_hL_cka": float(ku_hL_cka),
        "s_c3a": float(ks_cka - ku_hl_cka),
        "s_c3a_vs_hL": float(ks_cka - ku_hL_cka),
        "ks_shuf_cka": float(ks_shuf_cka),
        "s_c3a_shuf": float(ks_shuf_cka - ku_hl_shuf_cka),
    }
