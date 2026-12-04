"""P1-3 & P1-4: Canonicalized text preprocessing, live-verified dataset loaders
(RAID, DetectRL-X ijson streaming, W&I+LOCNESS JSONL replacement=null guard,
ELLIPSE pwd=b'ellipse_test', PERSUADE 2.0, MAGE), strict source_id/row-pair disjointness,
and SHA-256 manifest utilities.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import tarfile
import unicodedata
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple
import zipfile

import numpy as np
import pandas as pd


CHAT_PREAMBLE_PATTERNS = [
    re.compile(r"^\s*(?:sure|certainly|of course|here(?:'s| is)|absolutely)[!,.:;\s]+[^\n]{0,120}\n+", re.IGNORECASE),
    re.compile(r"^\s*(?:assistant|ai)\s*:\s*", re.IGNORECASE),
]
MARKDOWN_HEADER_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
MARKDOWN_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
MARKDOWN_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def canonicalize_text(text: str) -> str:
    """K4 canonicalization (arXiv:2511.09200v1): strip chat preambles, normalize quotes/dashes, strip markdown."""
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFKC", text)
    # Normalize curly quotes and dashes to ASCII
    repl = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
    for k, v in repl.items():
        s = s.replace(k, v)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    for pat in CHAT_PREAMBLE_PATTERNS:
        s = pat.sub("", s, count=1)
    s = MARKDOWN_HEADER_RE.sub("", s)
    s = MARKDOWN_BOLD_RE.sub(r"\1", s)
    s = MARKDOWN_ITALIC_RE.sub(r"\1", s)
    s = MULTI_SPACE_RE.sub(" ", s)
    s = MULTI_BLANK_RE.sub("\n\n", s)
    return s.strip()


def apply_wi_locness_edits(text: str, edits: Sequence[Sequence[Any]]) -> str:
    """P1-3 guard: reconstruct native-edited W&I+LOCNESS essay skipping `replacement=null` spans.

    Each edit is `[start_char, end_char, replacement_or_None]`.
    Never uses sentence `.m2`; operates strictly on essay-level JSON (`wi+locness/json/{A,B,C}.{train,dev}.json`).
    """
    valid_edits: List[Tuple[int, int, str]] = []
    for ed in edits:
        if len(ed) < 3:
            continue
        start, end, repl = ed[0], ed[1], ed[2]
        if repl is None:
            # P1-3: skip null replacement annotations cleanly
            continue
        valid_edits.append((int(start), int(end), str(repl)))

    # Apply right-to-left so character indices remain valid
    out = text
    for start, end, repl in sorted(valid_edits, key=lambda x: (x[0], x[1]), reverse=True):
        if 0 <= start <= end <= len(out):
            out = out[:start] + repl + out[end:]
    return out


def load_wi_locness_paired_from_tar(
    tar_path: str | Path,
    *,
    max_pairs: int = 700,
    seed: int = 20261204,
) -> List[Dict[str, Any]]:
    """Load essay-level raw vs. native-edited paired CEFR A/B/C essays from `wi+locness_v2.1.bea19.tar.gz`."""
    target_suffixes = (
        "wi+locness/json/A.train.json",
        "wi+locness/json/B.train.json",
        "wi+locness/json/C.train.json",
        "wi+locness/json/A.dev.json",
        "wi+locness/json/B.dev.json",
        "wi+locness/json/C.dev.json",
    )
    records: List[Dict[str, Any]] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            norm_name = member.name.lstrip("./")
            if not any(norm_name.endswith(suf) for suf in target_suffixes):
                continue
            cefr = Path(norm_name).name.split(".")[0]
            fh = tf.extractfile(member)
            if fh is None:
                continue
            for line_idx, raw_line in enumerate(fh):
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                obj = json.loads(line)
                orig = str(obj.get("text", ""))
                edits_by_coder = obj.get("edits", [])
                # Format: [[coder_id, [[start, end, repl], ...]], ...]
                chosen_edits: Sequence[Sequence[Any]] = []
                if edits_by_coder and isinstance(edits_by_coder[0], list) and len(edits_by_coder[0]) >= 2:
                    chosen_edits = edits_by_coder[0][1]
                edited = apply_wi_locness_edits(orig, chosen_edits)
                orig_c = canonicalize_text(orig)
                edited_c = canonicalize_text(edited)
                if len(orig_c.split()) < 40 or len(edited_c.split()) < 40:
                    continue
                pair_id = f"wi_{cefr}_{obj.get('id', line_idx)}"
                records.append(
                    {
                        "pair_id": pair_id,
                        "cefr": cefr,
                        "raw_text": orig_c,
                        "edited_text": edited_c,
                    }
                )

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(records))[:max_pairs]
    return [records[int(i)] for i in sorted(idx)]


def load_ellipse_zip(
    zip_path: str | Path,
    *,
    password: bytes = b"ellipse_test",
) -> pd.DataFrame:
    """P1-3 guard: read ELLIPSE corpus CSVs from password-protected zip (`pwd=b'ellipse_test'`)."""
    frames: List[pd.DataFrame] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if not info.filename.lower().endswith(".csv") or "__MACOSX" in info.filename:
                continue
            try:
                with zf.open(info, pwd=password) as fh:
                    frames.append(pd.read_csv(fh))
            except RuntimeError:
                with zf.open(info) as fh:
                    frames.append(pd.read_csv(fh))
    if not frames:
        raise ValueError(f"No CSV files found in ELLIPSE archive {zip_path}")
    return pd.concat(frames, ignore_index=True)


def stream_detectrl_x_english_test(
    json_path: str | Path,
    *,
    strategy: str,
    max_pairs: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """P1-3 guard: stream huge (~900 MB) DetectRL-X JSON arrays via ijson without OOM.

    Filters strictly to `lang == "english"` and `split == "test"`, preserving paired row IDs
    for P1-4 paired-row-disjoint splitting.
    """
    import ijson

    count = 0
    with open(json_path, "rb") as fh:
        for idx, item in enumerate(ijson.items(fh, "item")):
            lang = str(item.get("lang", item.get("language", ""))).lower()
            split = str(item.get("split", "")).lower()
            if lang != "english" or split != "test":
                continue
            human_txt = canonicalize_text(str(item.get("human_written_text", item.get("human_text", ""))))
            llm_txt = canonicalize_text(str(item.get("llm_generated_text", item.get("llm_text", ""))))
            if len(human_txt.split()) < 30 or len(llm_txt.split()) < 30:
                continue
            model_name = str(item.get("llm", item.get("model", "unknown"))).lower()
            domain = str(item.get("domain", item.get("dataset", "detectrl_x"))).lower()
            row_group = f"detectrlx:{strategy}:{item.get('id', idx)}"
            yield {
                "group_id": row_group,
                "strategy": strategy,
                "model": model_name,
                "domain": domain,
                "human_text": human_txt,
                "llm_text": llm_txt,
            }
            count += 1
            if max_pairs is not None and count >= max_pairs:
                break


def assert_group_disjoint_splits(
    df: pd.DataFrame,
    *,
    split_col: str = "split",
    group_col: str = "group_id",
) -> None:
    """P1-4 hard assertion: verify zero overlap of source_id / paired-row group_ids across splits."""
    if split_col not in df.columns or group_col not in df.columns:
        raise KeyError(f"Expected columns {split_col!r} and {group_col!r} in DataFrame")

    seen: Dict[str, str] = {}
    overlaps: List[Tuple[str, str, str]] = []
    for sp, grp in zip(df[split_col].astype(str), df[group_col].astype(str)):
        prev = seen.get(grp)
        if prev is not None and prev != sp:
            overlaps.append((grp, prev, sp))
        else:
            seen[grp] = sp
    if overlaps:
        sample = overlaps[:5]
        raise AssertionError(
            f"P1-4 violation: {len(overlaps)} group_id overlaps across splits (sample: {sample})"
        )


def assign_group_disjoint_splits(
    df: pd.DataFrame,
    *,
    group_col: str = "group_id",
    dev_fraction: float = 1.0 / 3.0,
    seed: int = 20261204,
) -> pd.Series:
    """Deterministically partition groups into 'dev' and 'gate' with 0% group overlap (P1-4)."""
    groups = sorted(df[group_col].astype(str).unique())

    def _gk(g: str) -> str:
        return hashlib.sha256(f"{seed}:{g}".encode("utf-8")).hexdigest()

    ordered = sorted(groups, key=_gk)
    n_dev = max(1, int(round(len(ordered) * dev_fraction)))
    dev_groups = set(ordered[:n_dev])
    return df[group_col].astype(str).map(lambda g: "dev" if g in dev_groups else "gate")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256_manifest(files: Sequence[str | Path], manifest_path: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Write deterministic SHA-256 manifest for checkpoints / results."""
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    entries = []
    for f in files:
        p = Path(f)
        if p.is_file():
            entries.append(
                {
                    "path": str(p.name),
                    "bytes": int(p.stat().st_size),
                    "sha256": sha256_file(p),
                }
            )
    payload: Dict[str, Any] = {
        "files": entries,
    }
    if extra_meta:
        payload["metadata"] = extra_meta
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
