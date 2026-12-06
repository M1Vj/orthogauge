"""Minimal synchronized character spans and P0-1 left-shifted predictor-position partitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence, Tuple

import torch


@dataclass(frozen=True)
class SyncSpan:
    """One synchronized UTF-8 character span across two disjoint tokenizers (A, B)."""

    char_start: int
    char_end: int
    # Predicted token indices in [1, T-1] for each model
    tokens_a: Tuple[int, ...]
    tokens_b: Tuple[int, ...]

    @property
    def k_a(self) -> int:
        return len(self.tokens_a)

    @property
    def k_b(self) -> int:
        return len(self.tokens_b)

    @property
    def boundary_pos_a(self) -> int:
        """Left-shifted predictor boundary p_m^A = t_1^A - 1."""
        return self.tokens_a[0] - 1

    @property
    def boundary_pos_b(self) -> int:
        """Left-shifted predictor boundary p_m^B = t_1^B - 1."""
        return self.tokens_b[0] - 1

    @property
    def predictor_positions_a(self) -> Tuple[int, ...]:
        """P0-1 left-shifted predictor-position span S_tilde_m^A = {t_1-1, ..., t_{k_A}-1}."""
        return tuple(t - 1 for t in self.tokens_a)

    @property
    def predictor_positions_b(self) -> Tuple[int, ...]:
        """P0-1 left-shifted predictor-position span S_tilde_m^B = {t_1-1, ..., t_{k_B}-1}."""
        return tuple(t - 1 for t in self.tokens_b)


def tokenize_with_offsets(
    tokenizer: Any,
    text: str,
    *,
    max_length: int = 512,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Tokenize text with exact UTF-8 character offsets and enforce P1-2 max_length cap.

    Ensures contiguous, non-empty character spans for content tokens by normalizing
    SentencePiece/BPE leading-space offset conventions against the source string.
    """
    enc = tokenizer(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    input_ids: List[int] = [int(i) for i in enc["input_ids"]]
    raw_offsets: List[Tuple[int, int]] = [(int(s), int(e)) for s, e in enc["offset_mapping"]]

    # Normalize any leading-space offset gaps (e.g., SentencePiece sometimes starts at char after space)
    norm_offsets: List[Tuple[int, int]] = []
    prev_end = 0
    for idx, (s, e) in enumerate(raw_offsets):
        if idx > 0 and s > prev_end and text[prev_end:s].isspace():
            s = prev_end
        norm_offsets.append((s, e))
        prev_end = max(prev_end, e)
    return input_ids, norm_offsets


def build_synchronized_spans(
    offsets_a: Sequence[Tuple[int, int]],
    offsets_b: Sequence[Tuple[int, int]],
) -> List[SyncSpan]:
    """Partition shared text prefix into minimal synchronized character spans.

    Only spans whose predicted token indices start at >= 1 in BOTH models are included,
    because predicting token t_1 requires a preceding context position p_m = t_1 - 1 >= 0.
    The first span starts at the earliest shared character boundary >= end of token 0 in both models.
    """
    if len(offsets_a) < 2 or len(offsets_b) < 2:
        return []

    # Map char boundary -> earliest token starting at s, latest token ending at e.
    # Preserves leading byte-fallback sub-tokens sharing identical (s, e) on multi-byte UTF-8 chars.
    start_a: dict[int, int] = {}
    end_a: dict[int, int] = {}
    for idx, (s, e) in enumerate(offsets_a):
        if e > s:
            start_a.setdefault(s, idx)
            end_a[e] = idx

    start_b: dict[int, int] = {}
    end_b: dict[int, int] = {}
    for idx, (s, e) in enumerate(offsets_b):
        if e > s:
            start_b.setdefault(s, idx)
            end_b[e] = idx

    # Valid synchronization boundaries: character offsets where BOTH tokenizers have a clean boundary
    max_common_char = min(offsets_a[-1][1], offsets_b[-1][1])
    min_start_char = max(offsets_a[0][1], offsets_b[0][1])

    boundaries = sorted(
        c
        for c in (set(end_a.keys()) & set(end_b.keys()))
        if min_start_char <= c <= max_common_char
    )
    # Require that each interior boundary is also a clean start of the next token in both models
    valid_bounds: List[int] = []
    for c in boundaries:
        if c == max_common_char:
            valid_bounds.append(c)
        elif c in start_a and c in start_b:
            valid_bounds.append(c)

    if len(valid_bounds) < 2:
        return []

    spans: List[SyncSpan] = []
    for c_start, c_end in zip(valid_bounds[:-1], valid_bounds[1:]):
        if c_start not in start_a or c_start not in start_b:
            continue
        if c_end not in end_a or c_end not in end_b:
            continue
        ta_start = start_a[c_start]
        ta_end = end_a[c_end]
        tb_start = start_b[c_start]
        tb_end = end_b[c_end]
        if ta_start < 1 or tb_start < 1 or ta_end < ta_start or tb_end < tb_start:
            continue
        spans.append(
            SyncSpan(
                char_start=c_start,
                char_end=c_end,
                tokens_a=tuple(range(ta_start, ta_end + 1)),
                tokens_b=tuple(range(tb_start, tb_end + 1)),
            )
        )
    return spans


def build_predictor_block_ids(
    seq_len: int,
    token_spans: Sequence[Sequence[int]],
    *,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Build P0-1 left-shifted predictor-position block IDs for Theorem 2.

    Given disjoint predicted token spans S_m = {t_1, ..., t_k} (each t_j in [1, seq_len-1]),
    assigns predictor positions S_tilde_m = {t_1 - 1, ..., t_k - 1} to block ID (m + 1).
    Any unassigned prefix positions and the unused trailing position (seq_len - 1) receive
    unique isolated singleton block IDs so no gradient can ever leak into or out of them.

    Returns:
        block_ids: LongTensor of shape [seq_len] with distinct positive IDs per block.
    """
    block_ids = torch.full((seq_len,), -1, dtype=torch.long, device=device)
    next_block = 1
    for span in token_spans:
        if not span:
            continue
        pred_positions = [int(t) - 1 for t in span]
        if pred_positions != list(range(pred_positions[0], pred_positions[-1] + 1)):
            raise ValueError(f"Span predictor positions must be contiguous: {pred_positions}")
        if pred_positions[0] < 0 or pred_positions[-1] >= seq_len - 1:
            raise ValueError(
                f"Span predictor positions {pred_positions} out of valid range [0, {seq_len - 2}]"
            )
        for p in pred_positions:
            if block_ids[p].item() != -1:
                raise ValueError(f"Overlapping span at predictor position {p}")
            block_ids[p] = next_block
        next_block += 1

    # Isolate all uncovered positions (including unused trailing position T-1) in singleton blocks
    for pos in range(seq_len):
        if block_ids[pos].item() == -1:
            block_ids[pos] = next_block
            next_block += 1

    return block_ids


def build_same_span_mask(block_ids: torch.Tensor) -> torch.Tensor:
    """Convert [T] or [B, T] block IDs into boolean same-span mask [B, 1, T, T]."""
    if block_ids.ndim == 1:
        block_ids = block_ids.unsqueeze(0)
    # [B, 1, T, T]: True iff query t and key s are in the same predictor block
    return (block_ids[:, :, None] == block_ids[:, None, :]).unsqueeze(1)
