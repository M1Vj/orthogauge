"""Mandatory P0-1 & P1-2 float64 finite-difference verification of Theorem 2
on BOTH Pre-Norm (Qwen2.5/Mistral-style with GQA) and Post-Norm + QK-Norm (OLMo-2-style)
4-layer causal Transformers across spans of lengths k in {1, 2, 3}.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from orthogauge.attention_hook import SpanBlockDetachedAttentionFn, _get_state, repeat_kv, span_block_detached_context
from orthogauge.jacobian import (
    compute_span_pullbacks_bruteforce,
    compute_span_pullbacks_single_pass,
    extract_exact_jacobian,
)
from orthogauge.spans import build_predictor_block_ids, build_same_span_mask


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def _apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Deterministic RoPE on [B, H, T, D] in exact x.dtype (supports float64)."""
    _, _, t_len, head_dim = x.shape
    half = head_dim // 2
    pos = torch.arange(t_len, device=x.device, dtype=x.dtype)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=x.device, dtype=x.dtype) / head_dim))
    angles = torch.outer(pos, inv_freq)  # [T, half]
    cos = torch.cos(angles)[None, None, :, :]
    sin = torch.sin(angles)[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class ToyAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, layer_idx: int, qk_norm: bool):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.num_key_value_groups = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads
        self.scaling = 1.0 / math.sqrt(self.head_dim)
        self.qk_norm = qk_norm

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)
        if qk_norm:
            self.q_norm = RMSNorm(n_heads * self.head_dim)
            self.k_norm = RMSNorm(n_kv_heads * self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = _apply_rope(q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2))
        k = _apply_rope(k.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2))
        v = v.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        k_rep = repeat_kv(k, self.num_key_value_groups)
        v_rep = repeat_kv(v, self.num_key_value_groups)

        st = _get_state()
        if st.active and st.same_span_mask is not None and self.layer_idx >= st.start_layer:
            out, _ = SpanBlockDetachedAttentionFn.apply(
                q, k_rep, v_rep, None, self.scaling, st.same_span_mask
            )
        else:
            scores = torch.matmul(q, k_rep.transpose(-2, -1)) * self.scaling
            causal = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device), diagonal=1)
            scores = scores.masked_fill(causal[None, None, :, :], float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v_rep)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out)


class ToyDecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, layer_idx: int, post_norm: bool, qk_norm: bool):
        super().__init__()
        self.post_norm = post_norm
        self.attn = ToyAttention(d_model, n_heads, n_kv_heads, layer_idx, qk_norm=qk_norm)
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        # SwiGLU MLP
        self.w_gate = nn.Linear(d_model, d_model * 2, bias=False)
        self.w_up = nn.Linear(d_model, d_model * 2, bias=False)
        self.w_down = nn.Linear(d_model * 2, d_model, bias=False)

    def _mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.post_norm:
            # OLMo-2 style post-norm
            x = x + self.norm1(self.attn(x))
            x = x + self.norm2(self._mlp(x))
        else:
            # Qwen2.5 / Mistral style pre-norm
            x = x + self.attn(self.norm1(x))
            x = x + self._mlp(self.norm2(x))
        return x


class ToyCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 64,
        d_model: int = 16,
        n_layers: int = 4,
        n_heads: int = 4,
        n_kv_heads: int = 2,
        post_norm: bool = False,
        qk_norm: bool = False,
        seed: int = 42,
    ):
        super().__init__()
        torch.manual_seed(seed)
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [ToyDecoderLayer(d_model, n_heads, n_kv_heads, i, post_norm=post_norm, qk_norm=qk_norm) for i in range(n_layers)]
        )
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.double()
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        return self.lm_head(h)

    def forward_from_layer(self, h_ell: torch.Tensor, layer_idx: int) -> torch.Tensor:
        h = h_ell
        for layer in self.layers[layer_idx + 1 :]:
            h = layer(h)
        return h  # pre-norm h_L


def _central_finite_difference_pullbacks(
    model: ToyCausalLM,
    input_ids: torch.Tensor,
    token_spans: List[Tuple[int, ...]],
    u_table: torch.Tensor,
    layer_idx: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact ground-truth central finite difference gradient d Phi_{S_m} / d h_{ell, p_m}."""
    with torch.no_grad():
        h = model.embed(input_ids)
        for i in range(layer_idx + 1):
            h = model.layers[i](h)
        h_ell_base = h.clone()

    d_model = h_ell_base.shape[-1]
    fd_grads: List[torch.Tensor] = []

    with torch.no_grad():
        for span in token_spans:
            p_m = span[0] - 1
            pred_pos = [t - 1 for t in span]
            tok_ids = [int(input_ids[0, t].item()) for t in span]
            u_span = u_table[tok_ids]  # [k, d]

            grad_m = torch.zeros(d_model, dtype=torch.float64)
            for j in range(d_model):
                h_plus = h_ell_base.clone()
                h_minus = h_ell_base.clone()
                h_plus[0, p_m, j] += eps
                h_minus[0, p_m, j] -= eps

                h_L_plus = model.forward_from_layer(h_plus, layer_idx)
                h_L_minus = model.forward_from_layer(h_minus, layer_idx)

                phi_plus = (h_L_plus[0, pred_pos] * u_span).sum().item()
                phi_minus = (h_L_minus[0, pred_pos] * u_span).sum().item()
                grad_m[j] = (phi_plus - phi_minus) / (2.0 * eps)
            fd_grads.append(grad_m)

    return torch.stack(fd_grads, dim=0)


@pytest.mark.parametrize(
    "arch_name,post_norm,qk_norm,n_kv_heads",
    [
        ("pre_norm_gqa_qwen_mistral", False, False, 2),
        ("post_norm_qknorm_olmo2", True, True, 4),
    ],
)
def test_theorem2_float64_finite_difference(arch_name: str, post_norm: bool, qk_norm: bool, n_kv_heads: int):
    """P0-1 & P1-2 mandatory test: relative L2 error < 1e-8 across k in {1, 2, 3}."""
    model = ToyCausalLM(
        vocab_size=64,
        d_model=16,
        n_layers=4,
        n_heads=4,
        n_kv_heads=n_kv_heads,
        post_norm=post_norm,
        qk_norm=qk_norm,
        seed=123 if not post_norm else 456,
    )
    torch.manual_seed(99)
    # T = 10 tokens; spans over predicted tokens covering k = 1, 2, 3, 2
    input_ids = torch.randint(0, 64, (1, 10), dtype=torch.long)
    token_spans = [(1,), (2, 3), (4, 5, 6), (7, 8)]  # k in {1, 2, 3, 2}; T-1=9 unused trailing!
    layer_idx = 1  # suffix is layers 2 and 3

    u_table = (model.lm_head.weight * model.norm.weight.unsqueeze(0)).detach().double()
    u_fn = lambda tids: u_table[tids]

    # 1. Exact single-pass Theorem 2 pullback (P0-1 left-shifted predictor spans)
    g_single, _, _ = compute_span_pullbacks_single_pass(model, input_ids, token_spans, u_fn, layer_idx)
    # 2. Exact brute-force per-span autograd
    g_brute = compute_span_pullbacks_bruteforce(model, input_ids, token_spans, u_fn, layer_idx)
    # 3. Exact central finite differences in float64
    g_fd = _central_finite_difference_pullbacks(model, input_ids, token_spans, u_table, layer_idx, eps=1e-6)

    for m, span in enumerate(token_spans):
        rel_err_fd = float((g_single[m] - g_fd[m]).norm().item() / g_fd[m].norm().item())
        rel_err_brute = float((g_single[m] - g_brute[m]).norm().item() / g_brute[m].norm().item())
        assert rel_err_fd < 1e-8, f"[{arch_name}] span {span} (k={len(span)}) FD rel err={rel_err_fd:.3e} >= 1e-8"
        assert rel_err_brute < 1e-12, f"[{arch_name}] span {span} brute rel err={rel_err_brute:.3e} >= 1e-12"

    # 4. Negative check: prove the buggy unshifted literal token-span partition DOES fail badly (> 0.1)!
    seq_len = input_ids.shape[1]
    buggy_block_ids = torch.arange(100, 100 + seq_len, dtype=torch.long)
    for b_idx, span in enumerate(token_spans, start=1):
        for t in span:
            buggy_block_ids[t] = b_idx  # BUGGY unshifted partition!
    buggy_mask = build_same_span_mask(buggy_block_ids)

    captured_ell = []
    captured_L = []
    h1 = model.layers[layer_idx].register_forward_hook(lambda _m, _i, o: (captured_ell.append(o.detach().requires_grad_(True)), captured_ell[-1])[1])
    h2 = model.norm.register_forward_pre_hook(lambda _m, inp: captured_L.append(inp[0]))
    try:
        with torch.enable_grad(), span_block_detached_context(start_layer=layer_idx + 1, same_span_mask=buggy_mask):
            _ = model(input_ids)
            h_ell, h_L = captured_ell[0], captured_L[0]
            phi = sum(
                (h_L[0, t - 1] * u_table[int(input_ids[0, t].item())]).sum()
                for span in token_spans
                for t in span
            )
            g_buggy_all = torch.autograd.grad(phi, h_ell)[0][0]
            g_buggy = torch.stack([g_buggy_all[span[0] - 1] for span in token_spans], dim=0)
    finally:
        h1.remove()
        h2.remove()

    # On multi-token spans (k >= 2), the buggy unshifted partition has large error (> 0.05)
    multi_errs = [
        float((g_buggy[m] - g_fd[m]).norm().item() / g_fd[m].norm().item())
        for m, span in enumerate(token_spans)
        if len(span) >= 2
    ]
    assert max(multi_errs) > 0.05, f"Expected buggy unshifted partition to fail on k>=2, got {multi_errs}"


def test_batched_exact_jacobian_extraction():
    """Verify P0-4 is_grads_batched=True exact J_ell matches brute-force loop."""
    model = ToyCausalLM(vocab_size=32, d_model=12, n_layers=4, n_heads=4, n_kv_heads=2, seed=7)
    torch.manual_seed(7)
    passages = [torch.randint(0, 32, (8,), dtype=torch.long) for _ in range(4)]

    j_batched = extract_exact_jacobian(
        model, passages, layer_idx=1, microbatch_size=2, cotangent_chunk=4, use_batched_grads=True
    )
    j_loop = extract_exact_jacobian(
        model, passages, layer_idx=1, microbatch_size=2, cotangent_chunk=4, use_batched_grads=False
    )
    rel_err = float((j_batched - j_loop).norm().item() / max(j_loop.norm().item(), 1e-12))
    assert rel_err < 1e-6, f"Batched vs loop J_ell mismatch: rel_err={rel_err:.3e}"
