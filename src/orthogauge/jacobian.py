"""P0-1, P0-2, P0-4: Exact batched offline J_ell extraction, Theorem 2 single-pass span pullback,
brute-force per-span verifier, and QR/SVD full-span static subspace stripping.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from orthogauge.attention_hook import span_block_detached_context
from orthogauge.models import get_decoder_layers, get_final_norm
from orthogauge.spans import build_predictor_block_ids, build_same_span_mask


def _unwrap_hidden(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, (tuple, list)) else output


def _rewrap_hidden(output: Any, new_hidden: torch.Tensor) -> Any:
    if isinstance(output, tuple):
        return (new_hidden,) + output[1:]
    if isinstance(output, list):
        return [new_hidden] + output[1:]
    return new_hidden


def _math_sdpa_context():
    if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        return sdpa_kernel(SDPBackend.MATH)
    return nullcontext()


def extract_exact_jacobian(
    model: nn.Module,
    input_ids_list: Sequence[torch.Tensor],
    layer_idx: int,
    *,
    microbatch_size: int = 16,
    cotangent_chunk: int = 64,
    use_batched_grads: bool = True,
    diagonal_only: bool = False,
    device: Optional[str | torch.device] = None,
) -> torch.Tensor:
    """Compute exact context-averaged Jacobian J_ell in R^{d x d} (P0-4).

    By arXiv:2611.33304v1 Eq. 1:
        J_ell = E_{x, p}[ sum_{p' >= p} d(h_{L, p'}) / d(h_{ell, p}) ]
    Row r of J_ell is the mean over (x, p) of d(sum_{p'} h_{L, p', r}) / d(h_{ell, p}).
    Thus for effective unembedding rows U in R^{K x d}, V = U @ J_ell gives rows v_t^T = u_t^T J_ell.

    Uses `torch.autograd.grad(..., is_grads_batched=True)` in chunks of `cotangent_chunk`
    over passage microbatches of size `microbatch_size` to fit <=35m H100/A100 bursts cleanly.
    """
    layers = get_decoder_layers(model)
    final_norm = get_final_norm(model)
    if device is None:
        device = next(model.parameters()).device

    j_accum: Optional[torch.Tensor] = None
    total_positions = 0

    for mb_start in range(0, len(input_ids_list), microbatch_size):
        mb_tensors = input_ids_list[mb_start : mb_start + microbatch_size]
        # Stack passages of uniform length (standard 128-token WikiText-103 blocks)
        seq_lens = {int(t.numel()) for t in mb_tensors}
        if len(seq_lens) != 1:
            raise ValueError(f"All passages in a microbatch must share length, got {seq_lens}")
        batch_ids = torch.stack([t.to(device=device, dtype=torch.long) for t in mb_tensors], dim=0)
        bsz, seq_len = batch_ids.shape

        captured_h_ell: List[torch.Tensor] = []
        captured_h_L: List[torch.Tensor] = []

        def _hook_ell(_mod: nn.Module, _inp: Any, out: Any) -> Any:
            h = _unwrap_hidden(out)
            h_det = h.detach().requires_grad_(True)
            captured_h_ell.append(h_det)
            return _rewrap_hidden(out, h_det)

        def _hook_pre_norm(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
            captured_h_L.append(inp[0])

        h1 = layers[layer_idx].register_forward_hook(_hook_ell)
        h2 = final_norm.register_forward_pre_hook(_hook_pre_norm)

        diag_ctx = (
            span_block_detached_context(
                start_layer=layer_idx + 1,
                same_span_mask=torch.eye(seq_len, dtype=torch.bool, device=device)[None, None, :, :].expand(
                    bsz, 1, seq_len, seq_len
                ),
            )
            if diagonal_only
            else nullcontext()
        )
        sdpa_ctx = _math_sdpa_context() if (use_batched_grads and not diagonal_only) else nullcontext()

        try:
            with torch.enable_grad(), diag_ctx, sdpa_ctx:
                _ = model(input_ids=batch_ids, use_cache=False)
                if not captured_h_ell or not captured_h_L:
                    raise RuntimeError("Failed to capture intermediate h_ell or final pre-norm h_L")
                h_ell = captured_h_ell[0]
                h_L = captured_h_L[0]
                d_model = int(h_L.shape[-1])
                if j_accum is None:
                    j_accum = torch.zeros((d_model, d_model), dtype=torch.float64, device=device)

                # Sum final pre-norm states over microbatch and sequence positions: [d]
                s_L = h_L.sum(dim=(0, 1))
                eye = torch.eye(d_model, dtype=s_L.dtype, device=device)

                for c_start in range(0, d_model, cotangent_chunk):
                    c_end = min(c_start + cotangent_chunk, d_model)
                    retain = c_end < d_model
                    cotangents = eye[c_start:c_end]  # [C, d]
                    if use_batched_grads:
                        try:
                            grads = torch.autograd.grad(
                                outputs=s_L,
                                inputs=h_ell,
                                grad_outputs=cotangents,
                                retain_graph=retain,
                                is_grads_batched=True,
                            )[0]  # [C, B, T, d]
                            j_accum[c_start:c_end] += grads.to(torch.float64).sum(dim=(1, 2))
                            continue
                        except RuntimeError as exc:
                            print(f"[jacobian] is_grads_batched fallback ({type(exc).__name__}: {str(exc)[:120]})", flush=True)
                            use_batched_grads = False
                    for r in range(c_start, c_end):
                        g_r = torch.autograd.grad(
                            outputs=s_L[r],
                            inputs=h_ell,
                            retain_graph=(r < d_model - 1),
                        )[0]  # [B, T, d]
                        j_accum[r] += g_r.to(torch.float64).sum(dim=(0, 1))
                total_positions += bsz * seq_len
                if (mb_start // microbatch_size) % 4 == 0:
                    print(f"[jacobian] mb={mb_start + bsz}/{len(input_ids_list)} batched={use_batched_grads}", flush=True)
        finally:
            h1.remove()
            h2.remove()

    if j_accum is None or total_positions == 0:
        raise ValueError("Empty input_ids_list provided to extract_exact_jacobian")

    return (j_accum / float(total_positions)).to(torch.float32)


def compute_span_pullbacks_single_pass(
    model: nn.Module,
    input_ids: torch.Tensor,
    token_spans: Sequence[Sequence[int]],
    u_readout_fn: Callable[[torch.Tensor], torch.Tensor],
    layer_idx: int,
    *,
    return_hidden_states: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Theorem 2 (P0-1 + P1-2): Exact span-boundary pullbacks g_m^{span} in ONE suffix backward pass.

    Args:
        model: Causal LM with `orthogauge_span_detached` attention backend enabled.
        input_ids: Tensor of shape [1, T] or [T].
        token_spans: Sequence of M disjoint predicted token index spans S_m = (t_1, ..., t_k),
            each t_j in [1, T-1]. Predictor positions are S_tilde_m = (t_1-1, ..., t_k-1).
        u_readout_fn: Callable mapping 1D token_ids [K] -> effective readout vectors [K, d].
        layer_idx: Intermediate layer index ell (0-indexed; suffix layers are ell+1 .. L-1).
        return_hidden_states: If True, also return detached (h_ell[0], h_L[0]) of shape [T, d].

    Returns:
        (pullbacks [M, d], h_ell_or_None, h_L_or_None)
    """
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    bsz, seq_len = input_ids.shape
    if bsz != 1:
        raise ValueError(f"Expected batch size 1, got {bsz}")
    device = input_ids.device

    if not token_spans:
        empty = torch.empty((0, 0), device=device)
        return empty, None, None

    block_ids = build_predictor_block_ids(seq_len, token_spans, device=device)
    same_span_mask = build_same_span_mask(block_ids)  # [1, 1, T, T]

    layers = get_decoder_layers(model)
    final_norm = get_final_norm(model)
    captured_h_ell: List[torch.Tensor] = []
    captured_h_L: List[torch.Tensor] = []

    def _hook_ell(_mod: nn.Module, _inp: Any, out: Any) -> Any:
        h = _unwrap_hidden(out)
        h_det = h.detach().requires_grad_(True)
        captured_h_ell.append(h_det)
        return _rewrap_hidden(out, h_det)

    def _hook_pre_norm(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
        captured_h_L.append(inp[0])

    h1 = layers[layer_idx].register_forward_hook(_hook_ell)
    h2 = final_norm.register_forward_pre_hook(_hook_pre_norm)

    try:
        with torch.enable_grad(), span_block_detached_context(
            start_layer=layer_idx + 1,
            same_span_mask=same_span_mask,
        ):
            _ = model(input_ids=input_ids, use_cache=False)
            h_ell = captured_h_ell[0]  # [1, T, d]
            h_L = captured_h_L[0]      # [1, T, d]

            # Build scalar objective Phi(x) = sum_{m=1}^M sum_{j=1}^{k_m} u_{a_j}^T h_{L, t_j - 1}
            pred_pos_list: List[int] = []
            target_tok_list: List[int] = []
            boundary_positions: List[int] = []
            for span in token_spans:
                boundary_positions.append(int(span[0]) - 1)
                for t in span:
                    pred_pos_list.append(int(t) - 1)
                    target_tok_list.append(int(input_ids[0, int(t)].item()))

            pred_pos_idx = torch.tensor(pred_pos_list, dtype=torch.long, device=device)
            target_tok_ids = torch.tensor(target_tok_list, dtype=torch.long, device=device)
            u_targets = u_readout_fn(target_tok_ids).to(device=device, dtype=h_L.dtype)  # [N_tot, d]

            phi = (h_L[0, pred_pos_idx] * u_targets).sum()
            grad_h_ell = torch.autograd.grad(phi, h_ell)[0][0]  # [T, d]

            boundary_idx = torch.tensor(boundary_positions, dtype=torch.long, device=device)
            pullbacks = grad_h_ell[boundary_idx].detach()

            if return_hidden_states:
                return pullbacks, h_ell[0].detach(), h_L[0].detach()
            return pullbacks, None, None
    finally:
        h1.remove()
        h2.remove()


def compute_span_pullbacks_bruteforce(
    model: nn.Module,
    input_ids: torch.Tensor,
    token_spans: Sequence[Sequence[int]],
    u_readout_fn: Callable[[torch.Tensor], torch.Tensor],
    layer_idx: int,
) -> torch.Tensor:
    """Reference brute-force per-span autograd pullback (NO attention detaching).

    Used to verify Theorem 2 single-pass pullbacks on real 7B models and toy Transformers.
    """
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    device = input_ids.device
    layers = get_decoder_layers(model)
    final_norm = get_final_norm(model)

    captured_h_ell: List[torch.Tensor] = []
    captured_h_L: List[torch.Tensor] = []

    def _hook_ell(_mod: nn.Module, _inp: Any, out: Any) -> Any:
        h = _unwrap_hidden(out)
        h_det = h.detach().requires_grad_(True)
        captured_h_ell.append(h_det)
        return _rewrap_hidden(out, h_det)

    def _hook_pre_norm(_mod: nn.Module, inp: Tuple[torch.Tensor, ...]) -> None:
        captured_h_L.append(inp[0])

    h1 = layers[layer_idx].register_forward_hook(_hook_ell)
    h2 = final_norm.register_forward_pre_hook(_hook_pre_norm)

    try:
        with torch.enable_grad():
            _ = model(input_ids=input_ids, use_cache=False)
            h_ell = captured_h_ell[0]  # [1, T, d]
            h_L = captured_h_L[0]      # [1, T, d]

            results: List[torch.Tensor] = []
            for idx, span in enumerate(token_spans):
                p_m = int(span[0]) - 1
                pred_pos = torch.tensor([int(t) - 1 for t in span], dtype=torch.long, device=device)
                tok_ids = torch.tensor(
                    [int(input_ids[0, int(t)].item()) for t in span], dtype=torch.long, device=device
                )
                u_span = u_readout_fn(tok_ids).to(device=device, dtype=h_L.dtype)
                phi_m = (h_L[0, pred_pos] * u_span).sum()
                g_all = torch.autograd.grad(phi_m, h_ell, retain_graph=(idx < len(token_spans) - 1))[0]
                results.append(g_all[0, p_m].detach())
            return torch.stack(results, dim=0)
    finally:
        h1.remove()
        h2.remove()


def strip_static_span_subspace(
    g_span: torch.Tensor,
    u_tokens: torch.Tensor,
    v_tokens: torch.Tensor,
    *,
    rtol: float = 1e-10,
) -> torch.Tensor:
    """P0-2: Project contextual pullback orthogonal to the FULL static span subspace.

    S_m = span({u_{a_j}, v_{a_j}}_{j=1}^{k}) with dim <= 2k << d.
    Uses rank-revealing thin SVD (equivalent to pivoted QR on full-rank subsets, and numerically
    exact even when J = I so u_{a_j} == v_{a_j} or when tokens repeat inside a span).
    Guarantees ||g_perp||_2 == 0 identically under pure skip J = I for all k >= 1.

    Args:
        g_span: Pullback vector of shape [d].
        u_tokens: Effective readout vectors for span tokens, shape [k, d].
        v_tokens: Context-averaged J-lens vectors for span tokens, shape [k, d].
    Returns:
        g_perp of shape [d] in g_span.dtype.
    """
    orig_dtype = g_span.dtype
    g64 = g_span.to(torch.float64)
    basis_rows = torch.cat([u_tokens.to(torch.float64), v_tokens.to(torch.float64)], dim=0)  # [2k, d]
    # Transpose to [d, 2k] and compute thin SVD for exact orthonormal basis of column space
    basis_cols = basis_rows.transpose(0, 1)  # [d, 2k]
    u_mat, s_vals, _ = torch.linalg.svd(basis_cols, full_matrices=False)
    if s_vals.numel() == 0 or float(s_vals[0].item()) <= 0.0:
        return g_span.clone()
    keep = s_vals > (rtol * s_vals[0])
    q = u_mat[:, keep]  # [d, r] with orthonormal columns
    proj = q @ (q.transpose(0, 1) @ g64)
    g_perp = g64 - proj
    return g_perp.to(orig_dtype)


def strip_static_span_subspace_batch(
    g_spans: torch.Tensor,
    input_ids_1d: torch.Tensor,
    token_spans: Sequence[Sequence[int]],
    u_readout_fn: Callable[[torch.Tensor], torch.Tensor],
    j_ell: torch.Tensor,
    *,
    rtol: float = 1e-10,
) -> torch.Tensor:
    """Apply P0-2 full static span subspace stripping across all M spans of a document."""
    j32 = j_ell.to(device=g_spans.device, dtype=torch.float32)
    out: List[torch.Tensor] = []
    for m, span in enumerate(token_spans):
        tok_ids = torch.tensor(
            [int(input_ids_1d[int(t)].item()) for t in span],
            dtype=torch.long,
            device=g_spans.device,
        )
        u_toks = u_readout_fn(tok_ids).to(device=g_spans.device, dtype=torch.float32)  # [k, d]
        v_toks = u_toks @ j32  # [k, d], rows are v_t^T = u_t^T J_ell
        out.append(strip_static_span_subspace(g_spans[m], u_toks, v_toks, rtol=rtol))
    return torch.stack(out, dim=0) if out else g_spans.clone()
