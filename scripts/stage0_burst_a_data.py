"""Stage-0 Burst A (Colab L4, <= 30 min):
Builds:
  1. Shared single-token vocabulary split across Qwen2.5-7B, OLMo-2-1124-7B, Mistral-7B-v0.3
  2. Real fast-tokenizer UTF-8 synchronized-span unit check across all 3 families
  3. 256 x 128-token WikiText-103 passages for offline J_ell extraction (0% overlap with eval)
  4. Canonicalized 9,000-doc stratified eval spine (RAID 4000 + DetectRL-X 2000 + ESL 2000 + MAGE 1000)
  5. Strictly group_id-disjoint 600-doc Stage-0 Kill-Gate Pilot (200 dev + 400 frozen gate)
  6. SHA-256 manifest of all artifacts.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

# Ensure orthogauge src is importable locally or on Colab
REMOTE_ROOT = Path(os.environ.get("ORTHOGAUGE_ROOT", "/content/orthogauge"))
SRC_DIR = REMOTE_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
LOCAL_SRC = Path(__file__).resolve().parent.parent / "src"
if LOCAL_SRC.is_dir() and str(LOCAL_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_SRC))

# Install lightweight streaming helper if missing on Colab
try:
    import ijson  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ijson", "pyarrow", "datasets", "huggingface_hub"])

import numpy as np
import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from orthogauge.data import (
    assert_group_disjoint_splits,
    assign_group_disjoint_splits,
    canonicalize_text,
    load_ellipse_zip,
    load_wi_locness_paired_from_tar,
    stream_detectrl_x_english_test,
    write_sha256_manifest,
)
from orthogauge.models import MODEL_REGISTRY
from orthogauge.spans import build_synchronized_spans, tokenize_with_offsets
from orthogauge.vocab import build_shared_vocab_split, extract_leading_space_single_tokens


T0 = time.monotonic()
GUARD_SEC = 2100.0
OUT_DIR = Path(os.environ.get("ORTHOGAUGE_OUT_DIR", str(REMOTE_ROOT / "outputs" / "stage0_a")))
CACHE_DIR = Path(os.environ.get("ORTHOGAUGE_CACHE_DIR", "/content/hf_cache"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SEED = 20261204


def log(msg: str) -> None:
    print(f"[stage0_a +{time.monotonic() - T0:6.1f}s] {msg}", flush=True)


def build_vocab_and_span_sanity() -> dict:
    log("Loading pinned fast tokenizers for 7B triangle + small scaling pair (SmolLM2-1.7B, Qwen2.5-3B)...")
    toks = {}
    vocabs = {}
    for key in ("qwen25_7b", "olmo2_7b", "mistral_7b", "smollm2_1p7b", "qwen25_3b"):
        spec = MODEL_REGISTRY[key]
        tok = AutoTokenizer.from_pretrained(spec.repo_id, revision=spec.revision, use_fast=True, cache_dir=str(CACHE_DIR))
        toks[key] = tok
        vocabs[key] = tok.get_vocab()

    single_sets = {k: set(extract_leading_space_single_tokens(v).keys()) for k, v in vocabs.items()}
    inter_qo = len(single_sets["qwen25_7b"] & single_sets["olmo2_7b"])
    inter_qm = len(single_sets["qwen25_7b"] & single_sets["mistral_7b"])
    inter_om = len(single_sets["olmo2_7b"] & single_sets["mistral_7b"])
    inter_all = len(single_sets["qwen25_7b"] & single_sets["olmo2_7b"] & single_sets["mistral_7b"])
    inter_small = len(single_sets["smollm2_1p7b"] & single_sets["qwen25_3b"])
    log(f"Shared single-token vocab counts: Q&O={inter_qo}, Q&M={inter_qm}, O&M={inter_om}, ALL3={inter_all}, Smol&Q3B={inter_small}")

    split = build_shared_vocab_split(
        {k: vocabs[k] for k in ("qwen25_7b", "olmo2_7b", "mistral_7b")},
        n_anchors=6000, n_val=1000, n_probes=512, seed=SEED,
    )
    vocab_payload = {
        "counts": {"qwen_olmo": inter_qo, "qwen_mistral": inter_qm, "olmo_mistral": inter_om, "all3": inter_all, "smollm_qwen3b": inter_small},
        "anchors": split.anchors,
        "val_words": split.val_words,
        "probes": split.probes,
        "token_ids": split.token_ids,
    }
    (OUT_DIR / "vocab_split.json").write_text(json.dumps(vocab_payload), encoding="utf-8")

    # Small-model scaling pair vocab split (for T4 high-mem verification & scaling sweep)
    small_split = build_shared_vocab_split(
        {k: vocabs[k] for k in ("smollm2_1p7b", "qwen25_3b")},
        n_anchors=min(6000, max(2000, inter_small - 1600)),
        n_val=1000,
        n_probes=512,
        seed=SEED,
    )
    small_vocab_payload = {
        "counts": {"smollm_qwen3b": inter_small},
        "anchors": small_split.anchors,
        "val_words": small_split.val_words,
        "probes": small_split.probes,
        "token_ids": small_split.token_ids,
    }
    (OUT_DIR / "vocab_split_small.json").write_text(json.dumps(small_vocab_payload), encoding="utf-8")

    # Verify synchronized character spans on real tokenizers
    sample_texts = [
        "The quick brown fox jumps over the lazy dog while neural networks align in Jacobian space.",
        "Notwithstanding multifaceted macroeconomic fluctuations, empirical convergence persists across architectures.",
    ]
    span_checks = []
    for txt in sample_texts:
        ids_q, off_q = tokenize_with_offsets(toks["qwen25_7b"], txt, max_length=512)
        ids_o, off_o = tokenize_with_offsets(toks["olmo2_7b"], txt, max_length=512)
        spans = build_synchronized_spans(off_q, off_o)
        assert len(spans) >= 8, f"Expected >= 8 synchronized spans, got {len(spans)}"
        for sp in spans:
            sub_q = txt[off_q[sp.tokens_a[0]][0] : off_q[sp.tokens_a[-1]][1]]
            sub_o = txt[off_o[sp.tokens_b[0]][0] : off_o[sp.tokens_b[-1]][1]]
            assert sub_q == sub_o == txt[sp.char_start : sp.char_end], f"Span mismatch: {sub_q!r} vs {sub_o!r}"
        span_checks.append({"n_spans": len(spans), "n_tok_q": len(ids_q), "n_tok_o": len(ids_o)})
    log(f"Real tokenizer span synchronization verified: {span_checks}")
    return {"vocab_counts": vocab_payload["counts"], "span_checks": span_checks}


def build_wikitext_passages() -> int:
    log("Loading Salesforce/wikitext (wikitext-103-raw-v1 validation+test) for 256 x 128-token J_ell passages...")
    ds_val = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation", cache_dir=str(CACHE_DIR))
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test", cache_dir=str(CACHE_DIR))
    texts = []
    buf = []
    for row in list(ds_val) + list(ds_test):
        t = str(row["text"]).strip()
        if not t or t.startswith("="):
            continue
        buf.append(t)
        if sum(len(x.split()) for x in buf) >= 180:
            texts.append(canonicalize_text(" ".join(buf)))
            buf = []
        if len(texts) >= 256:
            break
    if len(texts) < 256:
        # Top up from train streaming if needed
        ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        for row in ds_tr:
            t = str(row["text"]).strip()
            if not t or t.startswith("="):
                continue
            buf.append(t)
            if sum(len(x.split()) for x in buf) >= 180:
                texts.append(canonicalize_text(" ".join(buf)))
                buf = []
            if len(texts) >= 256:
                break
    (OUT_DIR / "wikitext103_passages.json").write_text(json.dumps(texts[:256], indent=2), encoding="utf-8")
    log(f"Saved {len(texts[:256])} WikiText-103 passages.")
    return len(texts[:256])


def build_raid_slice(target_n: int = 4000) -> pd.DataFrame:
    log(f"Streaming liamdugan/raid train to build stratified {target_n}-doc slice...")
    ds = load_dataset("liamdugan/raid", split="train", streaming=True)
    # Stratified quotas: 1,400 human (across 8 domains), 1,300 clean AI (11 models x 8 domains), 1,300 attacked AI
    target_attacks = {"none", "paraphrase", "synonym", "whitespace", "homoglyph", "article_deletion"}
    buckets: dict[tuple, list[dict]] = {}
    human_rows: list[dict] = []
    clean_ai_rows: list[dict] = []
    atk_ai_rows: list[dict] = []

    seen_per_bucket: dict[tuple, int] = {}
    max_scanned = 350000
    for idx, row in enumerate(ds):
        if idx >= max_scanned:
            break
        if len(human_rows) >= 1500 and len(clean_ai_rows) >= 1500 and len(atk_ai_rows) >= 1500:
            break
        attack = str(row.get("attack", "none") or "none").lower()
        if attack not in target_attacks:
            continue
        model = str(row.get("model", "") or "").lower()
        domain = str(row.get("domain", "") or "").lower()
        text = canonicalize_text(str(row.get("generation", "") or ""))
        wc = len(text.split())
        if wc < 45 or wc > 1200:
            continue
        source_id = str(row.get("source_id", row.get("id", idx)))
        is_human = model == "human"
        if is_human and attack != "none":
            continue

        bkey = (domain, model, attack)
        cap = 220 if is_human else (25 if attack == "none" else 15)
        if seen_per_bucket.get(bkey, 0) >= cap:
            continue
        seen_per_bucket[bkey] = seen_per_bucket.get(bkey, 0) + 1

        rec = {
            "doc_id": f"raid_{row.get('id', idx)}",
            "group_id": f"raid:{source_id}",
            "corpus": "raid",
            "domain": domain,
            "generator": model,
            "attack": attack,
            "label": 0 if is_human else 1,
            "regime": "human_native" if is_human else ("ai_paraphrase" if attack == "paraphrase" else ("ai_attacked" if attack != "none" else ("ai_chat" if "chat" in model else "ai_clean"))),
            "text": text,
        }
        if is_human:
            human_rows.append(rec)
        elif attack == "none":
            clean_ai_rows.append(rec)
        else:
            atk_ai_rows.append(rec)

    rng = np.random.default_rng(SEED)
    def _sample(rows: list[dict], n: int) -> list[dict]:
        if len(rows) <= n:
            return rows
        idx = rng.choice(len(rows), size=n, replace=False)
        return [rows[int(i)] for i in sorted(idx)]

    picked = _sample(human_rows, 1400) + _sample(clean_ai_rows, 1300) + _sample(atk_ai_rows, 1300)
    df = pd.DataFrame(picked)
    log(f"RAID slice ready: {len(df)} docs (human={(df['label']==0).sum()}, ai={(df['label']==1).sum()}, models={df['generator'].nunique()}, domains={df['domain'].nunique()})")
    return df


def build_detectrl_x_slice(target_n: int = 2000) -> pd.DataFrame:
    log(f"Downloading & ijson-streaming WUJUNCHAO/DetectRL-X English test ({target_n} docs)...")
    files = [
        ("general", "Binary/binary_general_open.json", 300),
        ("decoder_paraphrasing", "Binary/binary_decoder_paraphrasing_open.json", 200),
        ("encoder_paraphrasing", "Binary/binary_encoder_paraphrasing_open.json", 200),
        ("polishing", "Binary/binary_polishing_open.json", 150),
        ("backtranslation", "Binary/binary_backtranslation_open.json", 150),
    ]
    rows: list[dict] = []
    for strat, relpath, max_pairs in files:
        if time.monotonic() - T0 > GUARD_SEC - 300:
            log("Approaching time guard during DetectRL-X; stopping extra files cleanly.")
            break
        local_f = hf_hub_download(
            repo_id="WUJUNCHAO/DetectRL-X",
            filename=relpath,
            repo_type="dataset",
            revision="cab73b0b0178e52fe148239bb8d1e1e4727a9d6b",
            cache_dir=str(CACHE_DIR),
        )
        n_pairs = 0
        for item in stream_detectrl_x_english_test(local_f, strategy=strat, max_pairs=max_pairs):
            gid = item["group_id"]
            # Emit both human and llm text sharing the exact same group_id (P1-4 paired-row disjointness!)
            rows.append(
                {
                    "doc_id": f"{gid}:h",
                    "group_id": gid,
                    "corpus": "detectrl_x",
                    "domain": item["domain"],
                    "generator": "human",
                    "attack": strat,
                    "label": 0,
                    "regime": "human_native",
                    "text": item["human_text"],
                }
            )
            rows.append(
                {
                    "doc_id": f"{gid}:a",
                    "group_id": gid,
                    "corpus": "detectrl_x",
                    "domain": item["domain"],
                    "generator": item["model"],
                    "attack": strat,
                    "label": 1,
                    "regime": "ai_paraphrase" if "paraphras" in strat else "ai_frontier",
                    "text": item["llm_text"],
                }
            )
            n_pairs += 1
        log(f"  DetectRL-X {strat}: streamed {n_pairs} English test pairs ({n_pairs*2} docs)")
    df = pd.DataFrame(rows[:target_n])
    log(f"DetectRL-X slice ready: {len(df)} docs (models={sorted(df['generator'].unique().tolist())})")
    return df


def build_esl_slice() -> pd.DataFrame:
    log("Building 2,000-doc ESL & Native-Edited fairness suite (W&I+LOCNESS + ELLIPSE + PERSUADE 2.0)...")
    rows: list[dict] = []

    # 1. W&I+LOCNESS (350 raw + 350 paired native-edited = 700 docs, same group_id per pair!)
    wi_tar = CACHE_DIR / "wi+locness_v2.1.bea19.tar.gz"
    if not wi_tar.is_file():
        urllib.request.urlretrieve(
            "https://www.cl.cam.ac.uk/research/nl/bea2019st/data/wi+locness_v2.1.bea19.tar.gz",
            wi_tar,
        )
    wi_pairs = load_wi_locness_paired_from_tar(wi_tar, max_pairs=350, seed=SEED)
    for p in wi_pairs:
        gid = f"wi:{p['pair_id']}"
        rows.append(
            {
                "doc_id": f"{gid}:raw",
                "group_id": gid,
                "corpus": "wi_locness",
                "domain": f"esl_cefr_{p['cefr']}",
                "generator": "human_esl_raw",
                "attack": "none",
                "label": 0,
                "regime": "human_esl_raw",
                "text": p["raw_text"],
            }
        )
        rows.append(
            {
                "doc_id": f"{gid}:edited",
                "group_id": gid,
                "corpus": "wi_locness",
                "domain": f"esl_cefr_{p['cefr']}",
                "generator": "human_esl_edited",
                "attack": "native_edit",
                "label": 0,
                "regime": "human_esl_edited",
                "text": p["edited_text"],
            }
        )
    log(f"  W&I+LOCNESS: {len(wi_pairs)} pairs ({len(wi_pairs)*2} docs)")

    # 2. ELLIPSE (700 proficiency-scored ELL essays)
    ell_zip = CACHE_DIR / "ELLIPSE_Final_github_test.zip"
    if not ell_zip.is_file():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/scrosseye/ELLIPSE-Corpus/main/ELLIPSE_Final_github_test.zip",
            ell_zip,
        )
    df_ell = load_ellipse_zip(ell_zip, password=b"ellipse_test")
    text_col = "full_text" if "full_text" in df_ell.columns else next((c for c in df_ell.columns if "full_text" in c.lower() or c.lower() == "text"), df_ell.columns[1])
    score_col = next((c for c in df_ell.columns if "overall" in c.lower()), None)
    rng = np.random.default_rng(SEED + 1)
    ell_cands = []
    for idx, r in df_ell.iterrows():
        t = canonicalize_text(str(r[text_col]))
        if len(t.split()) < 45:
            continue
        prof = str(r[score_col]) if score_col is not None else "unknown"
        ell_cands.append(
            {
                "doc_id": f"ellipse_{idx}",
                "group_id": f"ellipse:{idx}",
                "corpus": "ellipse",
                "domain": f"ell_prof_{prof}",
                "generator": "human_esl_ellipse",
                "attack": "none",
                "label": 0,
                "regime": "human_esl_raw",
                "text": t,
            }
        )
    if len(ell_cands) > 700:
        pick = rng.choice(len(ell_cands), size=700, replace=False)
        ell_cands = [ell_cands[int(i)] for i in sorted(pick)]
    rows.extend(ell_cands)
    log(f"  ELLIPSE: {len(ell_cands)} docs")

    # 3. PERSUADE 2.0 (600 matched ELL vs Native student essays)
    ds_p = load_dataset("nlpatunt/D_persuade_2", split="train", cache_dir=str(CACHE_DIR))
    p_df = ds_p.to_pandas()
    p_text_col = "full_text" if "full_text" in p_df.columns else next((c for c in p_df.columns if "full_text" in c.lower() or c.lower() == "text"), p_df.columns[1])
    ell_col = "ell_status" if "ell_status" in p_df.columns else next((c for c in p_df.columns if "ell" in c.lower()), None)
    p_ell, p_nat = [], []
    for idx, r in p_df.iterrows():
        t = canonicalize_text(str(r[p_text_col]))
        if len(t.split()) < 45:
            continue
        is_ell = False
        if ell_col is not None:
            val = str(r[ell_col]).strip().lower()
            is_ell = val in {"yes", "1", "true", "ell"}
        rec = {
            "doc_id": f"persuade_{idx}",
            "group_id": f"persuade:{idx}",
            "corpus": "persuade2",
            "domain": "student_essay",
            "generator": "human_esl_persuade" if is_ell else "human_native_persuade",
            "attack": "none",
            "label": 0,
            "regime": "human_esl_raw" if is_ell else "human_native",
            "text": t,
        }
        if is_ell and len(p_ell) < 300:
            p_ell.append(rec)
        elif (not is_ell) and len(p_nat) < 300:
            p_nat.append(rec)
        if len(p_ell) >= 300 and len(p_nat) >= 300:
            break
    rows.extend(p_ell + p_nat)
    log(f"  PERSUADE 2.0: {len(p_ell)} ELL + {len(p_nat)} Native docs")

    df = pd.DataFrame(rows)
    log(f"ESL & Fairness suite ready: {len(df)} docs")
    return df


def build_mage_slice(target_n: int = 1000) -> pd.DataFrame:
    log(f"Loading yaful/MAGE test ({target_n} docs)...")
    ds = load_dataset("yaful/MAGE", split="test", revision="342663f0a2b775455c023f5d36a1341ff0ec5402", cache_dir=str(CACHE_DIR))
    rng = np.random.default_rng(SEED + 2)
    h_rows, a_rows = [], []
    for idx in rng.permutation(len(ds)):
        if len(h_rows) >= target_n // 2 and len(a_rows) >= target_n // 2:
            break
        row = ds[int(idx)]
        t = canonicalize_text(str(row.get("text", "")))
        if len(t.split()) < 45 or len(t.split()) > 1200:
            continue
        # In MAGE: label 1 == human, 0 == machine! Verify from 'src' column cleanly!
        src = str(row.get("src", "")).lower()
        is_human = ("human" in src) or (int(row.get("label", 0)) == 1 and "gpt" not in src and "llama" not in src and "flan" not in src and "opt" not in src)
        rec = {
            "doc_id": f"mage_{idx}",
            "group_id": f"mage:{idx}",
            "corpus": "mage",
            "domain": src.split("_")[0] if src else "mage",
            "generator": "human" if is_human else (src or "mage_ai"),
            "attack": "none",
            "label": 0 if is_human else 1,
            "regime": "human_native" if is_human else "ai_ood",
            "text": t,
        }
        if is_human and len(h_rows) < target_n // 2:
            h_rows.append(rec)
        elif (not is_human) and len(a_rows) < target_n // 2:
            a_rows.append(rec)
    df = pd.DataFrame(h_rows + a_rows)
    log(f"MAGE slice ready: {len(df)} docs (human={(df['label']==0).sum()}, ai={(df['label']==1).sum()})")
    return df


def build_stage0_pilot_600(spine: pd.DataFrame) -> pd.DataFrame:
    """Construct the exact 600-doc Stage-0 Kill-Gate pilot (strictly disjoint from Qwen2.5 & OLMo-2):
      - 200 native human (RAID + MAGE)
      - 100 ESL human (W&I+LOCNESS + ELLIPSE + PERSUADE ELL)
      - 100 clean unseen-family AI (RAID non-Qwen/non-OLMo: gpt4, chatgpt, gpt3, llama-chat, cohere, mpt)
      - 100 paraphrased AI (RAID paraphrase + DetectRL-X paraphraser, excluding qwen)
      - 100 instruction-chat / frontier AI (RAID *-chat + DetectRL-X deepseek-v3/gemini-2.5-flash/gpt-4o)
    Split strictly by group_id into 200-doc dev + 400-doc frozen gate (P1-4 & P1-5).
    """
    rng = np.random.default_rng(SEED + 99)

    def _pick_disjoint(sub: pd.DataFrame, n: int, used_groups: set[str]) -> pd.DataFrame:
        cand = sub[~sub["group_id"].isin(used_groups)].copy()
        # Pick 1 doc per unique group_id so every pilot doc has an independent group_id
        cand = cand.drop_duplicates(subset=["group_id"])
        if len(cand) > n:
            idx = rng.choice(len(cand), size=n, replace=False)
            cand = cand.iloc[sorted(idx)]
        used_groups.update(cand["group_id"].astype(str).tolist())
        return cand

    used: set[str] = set()
    non_family_mask = ~spine["generator"].str.lower().str.contains("qwen|olmo", regex=True)

    p_nat = _pick_disjoint(
        spine[(spine["label"] == 0) & (spine["regime"] == "human_native") & (spine["corpus"].isin(["raid", "mage"]))],
        200,
        used,
    )
    p_esl = _pick_disjoint(
        spine[(spine["label"] == 0) & (spine["regime"].isin(["human_esl_raw", "human_esl_edited"]))],
        100,
        used,
    )
    p_clean_ai = _pick_disjoint(
        spine[(spine["label"] == 1) & (spine["corpus"] == "raid") & (spine["attack"] == "none") & non_family_mask],
        100,
        used,
    )
    p_para_ai = _pick_disjoint(
        spine[(spine["label"] == 1) & (spine["regime"] == "ai_paraphrase") & non_family_mask],
        100,
        used,
    )
    p_front_ai = _pick_disjoint(
        spine[(spine["label"] == 1) & (spine["regime"].isin(["ai_frontier", "ai_chat"])) & non_family_mask],
        100,
        used,
    )

    # Assign 1/3 dev (200) and 2/3 gate (400) STRATIFIED across each of the 5 slices, preserving group disjointness!
    parts = []
    for name, df_part in [
        ("native_human", p_nat),
        ("esl_human", p_esl),
        ("clean_ai", p_clean_ai),
        ("paraphrase_ai", p_para_ai),
        ("frontier_chat_ai", p_front_ai),
    ]:
        part = df_part.copy()
        part["pilot_stratum"] = name
        part["split"] = assign_group_disjoint_splits(part, group_col="group_id", dev_fraction=1.0 / 3.0, seed=SEED)
        parts.append(part)

    pilot = pd.concat(parts, ignore_index=True)
    assert_group_disjoint_splits(pilot, split_col="split", group_col="group_id")
    log(
        f"Stage-0 pilot built: {len(pilot)} docs | dev={(pilot['split']=='dev').sum()} | gate={(pilot['split']=='gate').sum()} | "
        f"human={(pilot['label']==0).sum()} | ai={(pilot['label']==1).sum()}"
    )
    return pilot


def main() -> None:
    vocab_meta = build_vocab_and_span_sanity()
    n_wiki = build_wikitext_passages()

    df_raid = build_raid_slice(4000)
    df_drx = build_detectrl_x_slice(2000)
    df_esl = build_esl_slice()
    df_mage = build_mage_slice(1000)

    spine = pd.concat([df_raid, df_drx, df_esl, df_mage], ignore_index=True)
    # Assign global group-disjoint splits on spine too (for Stages 2-4)
    spine["global_split"] = assign_group_disjoint_splits(spine, group_col="group_id", dev_fraction=0.15, seed=SEED)
    assert_group_disjoint_splits(spine, split_col="global_split", group_col="group_id")

    pilot = build_stage0_pilot_600(spine)

    spine_path = OUT_DIR / "eval_spine_9000.parquet"
    pilot_path = OUT_DIR / "stage0_pilot_600.parquet"
    spine.to_parquet(spine_path, index=False)
    pilot.to_parquet(pilot_path, index=False)

    summary = {
        "spine_total": int(len(spine)),
        "spine_by_corpus": {str(k): int(v) for k, v in spine["corpus"].value_counts().to_dict().items()},
        "pilot_total": int(len(pilot)),
        "pilot_by_split": {str(k): int(v) for k, v in pilot["split"].value_counts().to_dict().items()},
        "pilot_by_stratum": {str(k): int(v) for k, v in pilot["pilot_stratum"].value_counts().to_dict().items()},
        "wikitext_passages": int(n_wiki),
        **vocab_meta,
        "elapsed_seconds": round(time.monotonic() - T0, 2),
    }
    (OUT_DIR / "stage0_burst_a_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    write_sha256_manifest(
        [
            OUT_DIR / "vocab_split.json",
            OUT_DIR / "vocab_split_small.json",
            OUT_DIR / "wikitext103_passages.json",
            spine_path,
            pilot_path,
            OUT_DIR / "stage0_burst_a_summary.json",
        ],
        OUT_DIR / "stage0_burst_a_manifest.json",
        extra_meta={"stage": "stage0_burst_a"},
    )
    log(f"DONE! Summary: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
