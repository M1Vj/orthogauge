"""Mandatory P0-2 unit test: full static span subspace stripping guarantees ||g^perp||_2 < 1e-10
identically under pure skip J = I for k in {1, 2, 3, 4} at realistic width d = 4096.
"""

from __future__ import annotations

import pytest
import torch

from orthogauge.jacobian import strip_static_span_subspace


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_pure_skip_zero_leakage_all_k(k: int):
    """Under pure skip J = I, g^{span} = u_{a_1} and v_{a_j} = u_{a_j}; full-span stripping kills 100%."""
    torch.manual_seed(2026 + k)
    d = 4096
    u_tokens = torch.randn(k, d, dtype=torch.float64)
    u_tokens = u_tokens / u_tokens.norm(dim=-1, keepdim=True)
    # Pure skip: J = I => v_{a_j} = u_{a_j}, and g^{span} = u_{a_1} (only j=1 has diagonal identity!)
    v_tokens = u_tokens.clone()
    g_skip = u_tokens[0].clone()

    g_perp = strip_static_span_subspace(g_skip, u_tokens, v_tokens)
    residual_norm = float(g_perp.norm().item())
    assert residual_norm < 1e-10, f"P0-2 failure at k={k}: ||g_perp||_2 = {residual_norm:.3e} >= 1e-10"

    # Negative check for k >= 2: old buggy 2D span(u_bar, v_bar) leaked > 60% of raw skip vector!
    if k >= 2:
        u_bar = u_tokens.sum(dim=0)
        u_bar_hat = u_bar / u_bar.norm()
        buggy_perp = g_skip - torch.dot(g_skip, u_bar_hat) * u_bar_hat
        assert float(buggy_perp.norm().item()) > 0.60


def test_pure_skip_with_repeated_tokens_and_contextual_retention():
    """Verify rank-deficient repeated tokens inside a span and non-skip contextual component retention."""
    torch.manual_seed(77)
    d = 512
    u0 = torch.randn(d, dtype=torch.float64)
    u1 = torch.randn(d, dtype=torch.float64)
    u_tokens = torch.stack([u0, u0, u1], dim=0)  # repeated token inside span!
    v_tokens = torch.randn(3, d, dtype=torch.float64)

    # Pure linear combination of static u/v vectors must vanish completely
    g_static = 0.7 * u0 - 0.3 * u1 + 0.5 * v_tokens[2]
    assert float(strip_static_span_subspace(g_static, u_tokens, v_tokens).norm().item()) < 1e-12

    # Contextual perturbation strictly outside static span must be preserved with ~100% energy
    g_ctx = torch.randn(d, dtype=torch.float64)
    g_perp = strip_static_span_subspace(g_static + g_ctx, u_tokens, v_tokens)
    assert float(g_perp.norm().item()) > 0.90 * float(g_ctx.norm().item())
