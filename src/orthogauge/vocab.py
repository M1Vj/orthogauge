"""Shared single-token vocabulary intersection and deterministic stem-disjoint splits."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Dict, List, Mapping, Sequence, Tuple


LEADING_SPACE_CHARS = ("\u0120", "\u2581", " ")
ASCII_WORD_RE = re.compile(r"^[a-z]{3,}$")


@dataclass(frozen=True)
class VocabSplit:
    anchors: List[str]
    val_words: List[str]
    probes: List[str]
    token_ids: Dict[str, Dict[str, int]]  # family -> word -> token_id


def extract_leading_space_single_tokens(vocab: Mapping[str, int]) -> Dict[str, int]:
    """Extract canonical lowercase ASCII alphabetic (>=3 char) leading-space single tokens.

    Normalizes GPT-2/Qwen/OLMo 'Ġ' (\u0120), SentencePiece/Mistral '▁' (\u2581), or ASCII space ' '.
    """
    out: Dict[str, int] = {}
    for tok, tid in vocab.items():
        if not tok or tok[0] not in LEADING_SPACE_CHARS:
            continue
        word = tok[1:]
        if ASCII_WORD_RE.match(word):
            # Keep lowest token_id deterministically if multiple encodings exist
            if word not in out or tid < out[word]:
                out[word] = int(tid)
    return out


def naive_stem(word: str) -> str:
    """Deterministic lightweight English stemmer for stem-disjoint anchor/val separation."""
    w = word.lower()
    for suf in ("ations", "ation", "ments", "ment", "ities", "ness", "ings", "ing", "ied", "ies", "ers", "est", "ed", "es", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    return w[:6]


def build_shared_vocab_split(
    family_vocabs: Mapping[str, Mapping[str, int]],
    *,
    n_anchors: int = 6000,
    n_val: int = 1000,
    n_probes: int = 512,
    seed: int = 20261204,
) -> VocabSplit:
    """Intersect leading-space single-token vocabularies and split into stem-disjoint sets."""
    family_maps: Dict[str, Dict[str, int]] = {
        fam: extract_leading_space_single_tokens(v) for fam, v in family_vocabs.items()
    }
    common = set.intersection(*(set(m.keys()) for m in family_maps.values()))
    if len(common) < n_anchors + n_val + n_probes:
        raise ValueError(
            f"Shared vocabulary size {len(common)} < required {n_anchors + n_val + n_probes}"
        )

    # Group by stem so anchors and val_words never share a stem
    stem_groups: Dict[str, List[str]] = {}
    for w in sorted(common):
        stem_groups.setdefault(naive_stem(w), []).append(w)

    def _hash_key(stem: str) -> str:
        return hashlib.sha256(f"{seed}:{stem}".encode("utf-8")).hexdigest()

    ordered_stems = sorted(stem_groups.keys(), key=_hash_key)

    anchors: List[str] = []
    val_words: List[str] = []
    probes: List[str] = []

    for st in ordered_stems:
        words = stem_groups[st]
        if len(anchors) < n_anchors:
            take = min(len(words), n_anchors - len(anchors))
            anchors.extend(words[:take])
            # Do not leak remainder of an anchor stem into val_words
        elif len(val_words) < n_val:
            take = min(len(words), n_val - len(val_words))
            val_words.extend(words[:take])
        elif len(probes) < n_probes:
            take = min(len(words), n_probes - len(probes))
            probes.extend(words[:take])
        else:
            break

    # If stem-level skipping left probes short (very rare), fill probes from remaining unused stems
    if len(probes) < n_probes:
        used = set(anchors) | set(val_words) | set(probes)
        remaining = sorted(common - used, key=_hash_key)
        probes.extend(remaining[: n_probes - len(probes)])

    if len(anchors) != n_anchors or len(val_words) != n_val or len(probes) != n_probes:
        raise ValueError(
            f"Could not satisfy split sizes: anchors={len(anchors)}, val={len(val_words)}, probes={len(probes)}"
        )

    selected = set(anchors) | set(val_words) | set(probes)
    token_ids = {
        fam: {w: m[w] for w in selected}
        for fam, m in family_maps.items()
    }
    return VocabSplit(anchors=anchors, val_words=val_words, probes=probes, token_ids=token_ids)
