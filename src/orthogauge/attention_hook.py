"""P1-2 & P0-1: Exact single-pass Span-Block-Detached causal attention backend.

Registers a custom attention backend in HuggingFace `ALL_ATTENTION_FUNCTIONS` backed by a
memory-efficient `torch.autograd.Function` that saves only `(q, k, v, attn, same_span_mask)`
and masks `dS`/`attn` to `same_span` in backward (blocking 100% of cross-span K/V gradients
while preserving 100% of query routing gradients `dO/dq` over the entire past prefix).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import threading
from typing import Any, Iterator, Optional, Tuple

import torch
import torch.nn as nn


ORTHOGAUGE_ATTN_NAME = "orthogauge_span_detached"
_STATE = threading.local()


@dataclass
class _SpanDetachState:
    active: bool = False
    start_layer: int = 0
    same_span_mask: Optional[torch.Tensor] = None  # [B, 1, T, T] bool


def _get_state() -> _SpanDetachState:
    st = getattr(_STATE, "span_state", None)
    if st is None:
        st = _SpanDetachState()
        _STATE.span_state = st
    return st


@contextmanager
def span_block_detached_context(
    *,
    start_layer: int,
    same_span_mask: torch.Tensor,
) -> Iterator[None]:
    """Activate Theorem 2 span-block-detached KV backward for all layers >= start_layer."""
    st = _get_state()
    prev = (st.active, st.start_layer, st.same_span_mask)
    st.active = True
    st.start_layer = int(start_layer)
    st.same_span_mask = same_span_mask
    try:
        yield
    finally:
        st.active, st.start_layer, st.same_span_mask = prev


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat GQA key/value heads to match query head count."""
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


class SpanBlockDetachedAttentionFn(torch.autograd.Function):
    """Memory-efficient exact forward + Theorem 2 span-block-detached backward attention.

    Forward:
        S = (q @ k^T) * scaling + causal_or_given_mask
        A = softmax(S, dim=-1)  (computed in fp32, or fp64 if inputs are fp64)
        O = A @ v
    Backward (for same_span_mask M[t, s] in {0, 1}):
        dA = dO @ v^T                          (ALL s, since alpha_{t,s} flows into q_t!)
        dV = (A * M)^T @ dO                    (ONLY same-span s!)
        dS = A * (dA - sum_{s'} A * dA)        (in fp32/fp64)
        dQ = (dS @ k) * scaling                (ALL s, preserving full prefix attention routing!)
        dK = ((dS * M)^T @ q) * scaling        (ONLY same-span s!)
    """

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        scaling: float,
        same_span_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        t_q = q.shape[-2]
        t_k = k.shape[-2]

        scores = torch.matmul(q, k.transpose(-2, -1)) * scaling
        scores_acc = scores.to(acc_dtype)
        if attention_mask is not None:
            mask_slice = attention_mask[:, :, :, :t_k]
            if mask_slice.dtype == torch.bool:
                scores_acc = scores_acc.masked_fill(~mask_slice, float("-inf"))
            else:
                scores_acc = scores_acc + mask_slice.to(acc_dtype)
        elif t_q > 1:
            # Default causal mask when HF omits 4D mask
            causal = torch.triu(
                torch.ones((t_q, t_k), dtype=torch.bool, device=q.device),
                diagonal=1,
            )
            scores_acc = scores_acc.masked_fill(causal[None, None, :, :], float("-inf"))

        attn = torch.softmax(scores_acc, dim=-1).to(q.dtype)
        out = torch.matmul(attn, v)

        same_mask = same_span_mask.to(device=q.device, dtype=torch.bool)
        if same_mask.ndim == 2:
            same_mask = same_mask[None, None, :, :]
        elif same_mask.ndim == 3:
            same_mask = same_mask[:, None, :, :]

        ctx.scaling = float(scaling)
        ctx.save_for_backward(q, k, v, attn, same_mask)
        return out, attn

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
        grad_attn_unused: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], None, None, None]:
        q, k, v, attn, same_mask = ctx.saved_tensors
        scaling = ctx.scaling
        acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32

        # 1. dA across ALL s (including past spans, because alpha_{t,s} depends on q_t)
        dA = torch.matmul(grad_out, v.transpose(-2, -1)).to(acc_dtype)

        # 2. dV masked strictly to same-span s
        attn_same = attn.masked_fill(~same_mask, 0)
        dV = torch.matmul(attn_same.transpose(-2, -1), grad_out)

        # 3. Softmax Jacobian in acc_dtype
        attn_acc = attn.to(acc_dtype)
        dot = (attn_acc * dA).sum(dim=-1, keepdim=True)
        dS_acc = attn_acc * (dA - dot)
        dS = dS_acc.to(q.dtype)

        # 4. dQ across ALL s (100% of past-prefix contextual routing Jacobian)
        dQ = torch.matmul(dS, k) * scaling

        # 5. dK masked strictly to same-span s
        dS_same = dS.masked_fill(~same_mask, 0)
        dK = torch.matmul(dS_same.transpose(-2, -1), q) * scaling

        return dQ, dK, dV, None, None, None


def orthogauge_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """HuggingFace ALL_ATTENTION_FUNCTIONS callback supporting Theorem 2 suffix detaching."""
    st = _get_state()
    layer_idx = getattr(module, "layer_idx", None)
    use_detached = (
        st.active
        and st.same_span_mask is not None
        and (layer_idx is None or layer_idx >= st.start_layer)
    )

    n_rep = int(getattr(module, "num_key_value_groups", 1))
    key_states = repeat_kv(key, n_rep)
    value_states = repeat_kv(value, n_rep)

    if use_detached:
        attn_out, attn_weights = SpanBlockDetachedAttentionFn.apply(
            query,
            key_states,
            value_states,
            attention_mask,
            float(scaling),
            st.same_span_mask,
        )
        return attn_out.transpose(1, 2).contiguous(), attn_weights

    # Fast path for prefix layers <= ell or normal forward passes
    t_q, t_k = query.shape[-2], key_states.shape[-2]
    is_causal = attention_mask is None and t_q > 1 and t_q == t_k
    attn_out = nn.functional.scaled_dot_product_attention(
        query,
        key_states,
        value_states,
        attn_mask=attention_mask[:, :, :, :t_k] if attention_mask is not None else None,
        dropout_p=0.0 if not module.training else dropout,
        is_causal=is_causal,
        scale=scaling,
    )
    return attn_out.transpose(1, 2).contiguous(), None


def register_orthogauge_attention() -> str:
    """Register `orthogauge_span_detached` into HuggingFace ALL_ATTENTION_FUNCTIONS."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if ORTHOGAUGE_ATTN_NAME not in ALL_ATTENTION_FUNCTIONS:
        if hasattr(ALL_ATTENTION_FUNCTIONS, "register"):
            ALL_ATTENTION_FUNCTIONS.register(ORTHOGAUGE_ATTN_NAME, orthogauge_attention_forward)
        else:
            ALL_ATTENTION_FUNCTIONS[ORTHOGAUGE_ATTN_NAME] = orthogauge_attention_forward
    return ORTHOGAUGE_ATTN_NAME
