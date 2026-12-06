"""P1-3, P1-4, P1-5 unit tests: span synchronization, loader guards, group-disjoint splits,
vocabulary intersection, and hardened Stage-0 Kill-Gate evaluator.
"""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from orthogauge.data import (
    apply_wi_locness_edits,
    assert_group_disjoint_splits,
    assign_group_disjoint_splits,
    canonicalize_text,
    load_ellipse_zip,
    stream_detectrl_x_english_test,
)
from orthogauge.spans import build_predictor_block_ids, build_synchronized_spans
from orthogauge.stats import evaluate_stage0_kill_gate
from orthogauge.vocab import build_shared_vocab_split, naive_stem


def test_synchronized_spans_and_predictor_blocks():
    # Text: "The quick brown fox" (len 19)
    # Tokenizer A: ["The", " quick", " bro", "wn", " fox"] -> offsets [(0,3),(3,9),(9,13),(13,15),(15,19)]
    # Tokenizer B: ["The", " qui", "ck", " brown", " fox"] -> offsets [(0,3),(3,7),(7,9),(9,15),(15,19)]
    off_a = [(0, 3), (3, 9), (9, 13), (13, 15), (15, 19)]
    off_b = [(0, 3), (3, 7), (7, 9), (9, 15), (15, 19)]
    spans = build_synchronized_spans(off_a, off_b)
    assert len(spans) == 3
    # Span 0: " quick" -> k_A=1 (tok 1), k_B=2 (toks 1,2)
    assert spans[0].tokens_a == (1,) and spans[0].tokens_b == (1, 2)
    assert spans[0].predictor_positions_a == (0,) and spans[0].predictor_positions_b == (0, 1)
    # Span 1: " brown" -> k_A=2 (toks 2,3), k_B=1 (tok 3)
    assert spans[1].tokens_a == (2, 3) and spans[1].tokens_b == (3,)
    assert spans[1].predictor_positions_a == (1, 2) and spans[1].predictor_positions_b == (2,)
    # Span 2: " fox" -> k_A=1 (tok 4), k_B=1 (tok 4)
    assert spans[2].tokens_a == (4,) and spans[2].tokens_b == (4,)

    # Predictor block IDs on A (seq_len=5): pos 0 -> b1, pos 1,2 -> b2, pos 3 -> b3, trailing pos 4 -> unique b4
    bids_a = build_predictor_block_ids(5, [s.tokens_a for s in spans]).tolist()
    assert bids_a[1] == bids_a[2]
    assert len({bids_a[0], bids_a[1], bids_a[3], bids_a[4]}) == 4


def test_synchronized_spans_multibyte_byte_fallback_preserves_all_subtokens():
    # Multi-byte UTF-8 characters (e.g. em-dash at [3, 4) and 4-byte emoji at [7, 8))
    # where byte-fallback sub-tokens share identical (s, e) character offsets.
    # Tokenizer A splits [3, 4) into 3 byte tokens (1, 2, 3) and [7, 8) into 4 byte tokens (5, 6, 7, 8).
    # Tokenizer B emits 1 token for [3, 4) (1) and 2 byte tokens for [7, 8) (3, 4).
    off_a = [
        (0, 3),
        (3, 4), (3, 4), (3, 4),
        (4, 7),
        (7, 8), (7, 8), (7, 8), (7, 8),
        (8, 11),
    ]
    off_b = [
        (0, 3),
        (3, 4),
        (4, 7),
        (7, 8), (7, 8),
        (8, 11),
    ]
    spans = build_synchronized_spans(off_a, off_b)
    assert [(s.char_start, s.char_end) for s in spans] == [(3, 4), (4, 7), (7, 8), (8, 11)]
    # All leading and trailing byte-fallback sub-tokens are preserved in both tokenizers
    assert spans[0].tokens_a == (1, 2, 3) and spans[0].tokens_b == (1,)
    assert spans[1].tokens_a == (4,) and spans[1].tokens_b == (2,)
    assert spans[2].tokens_a == (5, 6, 7, 8) and spans[2].tokens_b == (3, 4)
    assert spans[3].tokens_a == (9,) and spans[3].tokens_b == (5,)
    assert spans[0].predictor_positions_a == (0, 1, 2)
    assert spans[2].predictor_positions_a == (4, 5, 6, 7)
    assert spans[2].predictor_positions_b == (2, 3)

    bids_a = build_predictor_block_ids(len(off_a), [s.tokens_a for s in spans]).tolist()
    assert bids_a[0] == bids_a[1] == bids_a[2]
    assert bids_a[4] == bids_a[5] == bids_a[6] == bids_a[7]
    assert len({bids_a[0], bids_a[3], bids_a[4], bids_a[8], bids_a[9]}) == 5


def test_p1_3_loader_guards_and_p1_4_disjointness(tmp_path):
    # 1. Canonicalization
    raw = "Sure! Here's your essay:\n\n# Title\n**Hello** \u201cworld\u201d \u2014 it\u2019s *nice*."
    clean = canonicalize_text(raw)
    assert not clean.lower().startswith("sure")
    assert clean == 'Title\nHello "world" - it\'s nice.'

    # 2. W&I+LOCNESS replacement=null guard
    txt = "I goes to the school yesterday."
    edits = [[2, 6, "went"], [10, 13, None], [21, 30, "last week"]]
    edited = apply_wi_locness_edits(txt, edits)
    assert edited == "I went to the school last week."

    # 3. ELLIPSE zip password guard (using plain zip fallback & password path)
    zpath = tmp_path / "ellipse.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("ELLIPSE_Final_github_test.csv", "text_id,full_text,Overall\n1,Sample essay text here.,3.5\n")
    df_ell = load_ellipse_zip(zpath, password=b"ellipse_test")
    assert len(df_ell) == 1 and "full_text" in df_ell.columns

    # 4. DetectRL-X ijson streaming guard (lang=="english", split=="test")
    jpath = tmp_path / "detectrlx_sample.json"
    long_h = " ".join(["human"] * 40)
    long_a = " ".join(["machine"] * 40)
    payload = [
        {"id": 1, "lang": "chinese", "split": "test", "llm": "gpt-4o", "human_written_text": long_h, "llm_generated_text": long_a},
        {"id": 2, "lang": "english", "split": "train", "llm": "gpt-4o", "human_written_text": long_h, "llm_generated_text": long_a},
        {"id": 3, "lang": "english", "split": "test", "llm": "deepseek-v3", "human_written_text": long_h, "llm_generated_text": long_a},
    ]
    jpath.write_text(json.dumps(payload), encoding="utf-8")
    rows = list(stream_detectrl_x_english_test(jpath, strategy="general"))
    assert len(rows) == 1 and rows[0]["model"] == "deepseek-v3"

    # 5. P1-4 group-disjoint split assertion
    df = pd.DataFrame({"group_id": ["g1", "g1", "g2", "g2", "g3", "g3"], "label": [0, 1, 0, 1, 0, 1]})
    df["split"] = assign_group_disjoint_splits(df, dev_fraction=1 / 3)
    assert_group_disjoint_splits(df)
    df_leaky = df.copy()
    df_leaky.loc[0, "split"] = "dev"
    df_leaky.loc[1, "split"] = "gate"
    with pytest.raises(AssertionError, match="P1-4 violation"):
        assert_group_disjoint_splits(df_leaky)


def test_vocab_stem_disjoint_split():
    words = [f"w{chr(97 + (i // 26) % 26)}{chr(97 + i % 26)}{chr(97 + (i // 676) % 26)}" for i in range(60)]
    v1 = {f"\u0120{w}": i for i, w in enumerate(words)}
    v2 = {f"\u2581{w}": i + 10 for i, w in enumerate(words)}
    split = build_shared_vocab_split({"a": v1, "b": v2}, n_anchors=30, n_val=10, n_probes=8, seed=1)
    assert len(split.anchors) == 30 and len(split.val_words) == 10 and len(split.probes) == 8
    anchor_stems = {naive_stem(w) for w in split.anchors}
    val_stems = {naive_stem(w) for w in split.val_words}
    assert anchor_stems.isdisjoint(val_stems)


def test_p1_5_stage0_kill_gate_pass_pivot_and_null():
    rng = np.random.default_rng(2026)
    n_dev, n_gate = 200, 400
    y_dev = np.array([0] * 100 + [1] * 100)
    y_gate = np.array([0] * 200 + [1] * 200)
    iso_mask = np.zeros(n_gate, dtype=bool)
    iso_mask[100:300] = True  # 100 human + 100 AI iso-PPL slice

    # Scalar baselines uninformative on iso-PPL slice
    z_dev = rng.normal(size=(n_dev, 4))
    z_gate = rng.normal(size=(n_gate, 4))
    z_gate[:100, 0] -= 0.5
    z_gate[300:, 0] += 0.5

    # Strong independent H3 (negative sign) Tier 1 AND strong H1 (positive sign) Tier 2
    s_c3a_dev = -1.6 * y_dev + rng.normal(scale=0.8, size=n_dev)
    s_c3a_gate = -1.6 * y_gate + rng.normal(scale=0.8, size=n_gate)
    s_c1_dev = 1.6 * y_dev + rng.normal(scale=0.8, size=n_dev)
    s_c1_gate = 1.6 * y_gate + rng.normal(scale=0.8, size=n_gate)

    noise_dev = rng.normal(size=n_dev)
    noise_gate = rng.normal(size=n_gate)

    # Case A: Both pass (including H3 negative sign frozen on dev!) -> PROCEED_FULL
    res_full = evaluate_stage0_kill_gate(
        y_dev=y_dev, y_gate=y_gate, iso_mask_gate=iso_mask,
        s_c1_dev=s_c1_dev, s_c1_gate=s_c1_gate,
        s_c3a_dev=s_c3a_dev, s_c3a_gate=s_c3a_gate,
        s_c1_rshuf_gate=noise_gate, s_c3a_shuf_gate=noise_gate,
        ku_hL_cka_dev=noise_dev, ku_hL_cka_gate=noise_gate,
        j_eq_i_dev=noise_dev, j_eq_i_gate=noise_gate,
        h_space_dev=noise_dev, h_space_gate=noise_gate,
        scalar_stack_dev=z_dev, scalar_stack_gate=z_gate,
        vjp_rel_err_fp32=1e-6, vjp_rel_err_bf16=1e-3, cross_family_j_cka=0.82,
    )
    assert res_full["decision"] == "PROCEED_FULL"
    assert res_full["tier1_S_C3a"]["frozen_sign"] == -1
    assert res_full["tier2_S_C1"]["frozen_sign"] == 1

    # Case B: Tier 2 fails while Tier 1 passes -> PIVOT_TIER1_ONLY
    res_pivot = evaluate_stage0_kill_gate(
        y_dev=y_dev, y_gate=y_gate, iso_mask_gate=iso_mask,
        s_c1_dev=noise_dev, s_c1_gate=noise_gate,
        s_c3a_dev=s_c3a_dev, s_c3a_gate=s_c3a_gate,
        s_c1_rshuf_gate=noise_gate, s_c3a_shuf_gate=noise_gate,
        ku_hL_cka_dev=noise_dev, ku_hL_cka_gate=noise_gate,
        j_eq_i_dev=noise_dev, j_eq_i_gate=noise_gate,
        h_space_dev=noise_dev, h_space_gate=noise_gate,
        scalar_stack_dev=z_dev, scalar_stack_gate=z_gate,
        vjp_rel_err_fp32=1e-6, vjp_rel_err_bf16=1e-3, cross_family_j_cka=0.82,
    )
    assert res_pivot["decision"] == "PIVOT_TIER1_ONLY"

    # Case C: Tier 1 confounded by Final-Layer Logit-Cov CKA (K_{U, h_L}) -> HALT_H2_NULL
    res_confound = evaluate_stage0_kill_gate(
        y_dev=y_dev, y_gate=y_gate, iso_mask_gate=iso_mask,
        s_c1_dev=noise_dev, s_c1_gate=noise_gate,
        s_c3a_dev=s_c3a_dev, s_c3a_gate=s_c3a_gate,
        s_c1_rshuf_gate=noise_gate, s_c3a_shuf_gate=noise_gate,
        ku_hL_cka_dev=s_c3a_dev, ku_hL_cka_gate=s_c3a_gate,  # Logit-cov matches S_C3a!
        j_eq_i_dev=noise_dev, j_eq_i_gate=noise_gate,
        h_space_dev=noise_dev, h_space_gate=noise_gate,
        scalar_stack_dev=z_dev, scalar_stack_gate=z_gate,
        vjp_rel_err_fp32=1e-6, vjp_rel_err_bf16=1e-3, cross_family_j_cka=0.82,
    )
    assert res_confound["decision"] == "HALT_H2_NULL"
    assert not res_confound["tier1_S_C3a"]["gate1_pass"]
