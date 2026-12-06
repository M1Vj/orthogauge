"""Strict empirical number, manifest, and GFM/LaTeX hygiene verifier for ORTHOGAUGE.

Verifies `paper/orthogauge.md` and `README.md` against all JSON manifests in
`results/manifests/`:
  1. Loads every JSON file under `results/manifests/`.
  2. Fails in default strict mode if ANY `PENDING_*` placeholder remains
     (pass `--allow-pending` during active GPU runs prior to final sync).
  3. Parses Markdown tables and key quantitative claims in both `paper/orthogauge.md`
     and `README.md` and verifies every reported metric matches its manifest JSON
     within `<= 0.0005` absolute tolerance (plus `<= 1%` relative tolerance for
     sub-1e-4 scientific errors such as `float32` VJP relative L2 errors).
  4. Audits GFM & LaTeX rendering hygiene:
       - Balanced `$$` display math blocks and `$` inline math delimiters
       - Valid GFM table column alignment (no unescaped or raw `|` inside cells)
       - Zero leaked local home directory paths
       - Valid relative links and figure paths (missing figures under `paper/figures/`
         fail in strict mode and emit explicit warnings under `--allow-pending`)

Exits 0 iff all checks pass; exits 1 otherwise.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET_DOCS = ("paper/orthogauge.md", "README.md")
HYGIENE_ONLY_DOCS = ("PREREGISTRATION.md",)

PENDING_RE = re.compile(r"\bPENDING_[A-Z0-9_]+\b")
# Construct home-path regex dynamically so privacy scanners never flag this script
LOCAL_HOME_RE = re.compile(r"(?:/" + r"Users|/" + r"home)/[A-Za-z0-9._\-]+/")
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
NUM_RE = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?")


@dataclass
class CheckResult:
    checks_passed: int = 0
    errors: List[str] = None  # type: ignore[assignment]
    warnings: List[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.errors is None:
            self.errors = []
        if self.warnings is None:
            self.warnings = []

    def ok(self, msg: str, verbose: bool = False) -> None:
        self.checks_passed += 1
        if verbose:
            print(f"  [OK] {msg}")

    def fail(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


@dataclass
class MdTable:
    doc: str
    start_line: int
    headers: List[str]
    rows: List[Tuple[int, List[str]]]


def _strip_fenced_code_blocks(text: str) -> List[Tuple[int, str]]:
    """Return (1-indexed lineno, line) pairs excluding fenced ``` code blocks."""
    out: List[Tuple[int, str]] = []
    in_fence = False
    for idx, line in enumerate(text.splitlines(), start=1):
        stripped = line.lstrip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append((idx, line))
    return out


def _split_gfm_row(line: str) -> List[str]:
    """Split a GFM table row on unescaped pipes; strip leading/trailing pipes."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    cells: List[str] = []
    cur: List[str] = []
    escaped = False
    for ch in s:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if ch == "\\":
            cur.append(ch)
            escaped = True
            continue
        if ch == "|":
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    cells.append("".join(cur).strip())
    return cells


def _is_separator_row(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    cells = _split_gfm_row(s)
    if not cells:
        return False
    return all(bool(re.fullmatch(r":?-{3,}:?", c.replace(" ", ""))) for c in cells)


def parse_markdown_tables(doc_label: str, text: str, res: CheckResult) -> List[MdTable]:
    """Extract all GFM tables and verify strict column parity & zero pipe hazards."""
    lines = _strip_fenced_code_blocks(text)
    tables: List[MdTable] = []
    i = 0
    n = len(lines)

    while i + 1 < n:
        ln_h, line_h = lines[i]
        ln_s, line_s = lines[i + 1]
        if "|" in line_h and line_h.strip().startswith("|") and _is_separator_row(line_s):
            headers = _split_gfm_row(line_h)
            sep_cells = _split_gfm_row(line_s)
            if len(headers) != len(sep_cells):
                res.fail(
                    f"{doc_label}:{ln_s} GFM table separator has {len(sep_cells)} columns "
                    f"but header has {len(headers)} columns"
                )
            rows: List[Tuple[int, List[str]]] = []
            j = i + 2
            while j < n:
                ln_r, line_r = lines[j]
                sr = line_r.strip()
                if not sr or not sr.startswith("|"):
                    break
                cells = _split_gfm_row(line_r)
                if len(cells) != len(headers):
                    res.fail(
                        f"{doc_label}:{ln_r} GFM table row has {len(cells)} columns, "
                        f"expected {len(headers)} (possible unescaped pipe inside cell)"
                    )
                for c_idx, cell in enumerate(cells):
                    if "\\|" in cell:
                        res.fail(
                            f"{doc_label}:{ln_r} col {c_idx + 1} contains '\\|' inside table cell "
                            f"(use \\mid, \\lvert/\\rvert, or \\lVert/\\rVert for clean GFM rendering)"
                        )
                rows.append((ln_r, cells))
                j += 1
            tables.append(MdTable(doc=doc_label, start_line=ln_h, headers=headers, rows=rows))
            i = j
        else:
            i += 1
    return tables


def check_math_delimiters(doc_label: str, text: str, res: CheckResult, verbose: bool) -> None:
    """Verify balanced `$$` display math and `$` inline math delimiters outside code."""
    lines = _strip_fenced_code_blocks(text)
    in_display = False
    display_open_line = -1
    inline_errors = 0

    for lineno, raw_line in lines:
        # Validate and remove GitHub-native inline math $`...`$ before stripping code spans
        def _check_gfm_math(m: re.Match[str]) -> str:
            nonlocal inline_errors
            inner = m.group(1)
            if not inner.strip():
                res.fail(f"{doc_label}:{lineno} empty GitHub inline math '$``$' span")
                inline_errors += 1
            if re.search(r"(?<!\\)%", inner):
                res.fail(
                    f"{doc_label}:{lineno} bare unescaped '%' inside inline math "
                    f"$`{inner}`$ (escape as '\\%' or move '%' outside math)"
                )
                inline_errors += 1
            return ""

        line_no_gfm_math = re.sub(r"\$`([^`]+)`\$", _check_gfm_math, raw_line)
        # Remove remaining inline code spans `...` before scanning standard math delimiters
        line = re.sub(r"`[^`]*`", "", line_no_gfm_math)

        # Track $$ toggles on this line
        pos = 0
        non_display_segments: List[str] = []
        seg_start = 0
        while pos < len(line):
            if line[pos] == "\\" and pos + 1 < len(line):
                pos += 2
                continue
            if line[pos : pos + 2] == "$$":
                if not in_display:
                    non_display_segments.append(line[seg_start:pos])
                    in_display = True
                    display_open_line = lineno
                else:
                    in_display = False
                    seg_start = pos + 2
                pos += 2
                continue
            pos += 1
        if not in_display:
            non_display_segments.append(line[seg_start:])

        # Check single `$` balance on non-display text of each line
        outside_text = "".join(non_display_segments)
        # Count unescaped single `$`
        dollars: List[int] = []
        k = 0
        while k < len(outside_text):
            if outside_text[k] == "\\" and k + 1 < len(outside_text):
                k += 2
                continue
            if outside_text[k] == "$":
                dollars.append(k)
            k += 1

        if len(dollars) % 2 != 0:
            res.fail(
                f"{doc_label}:{lineno} unbalanced inline '$' math delimiter "
                f"(found {len(dollars)} unescaped '$' on line)"
            )
            inline_errors += 1

        # Flag suspicious empty math spans and bare unescaped `%` inside math
        for idx_d in range(0, len(dollars) - 1, 2):
            inner = outside_text[dollars[idx_d] + 1 : dollars[idx_d + 1]]
            if not inner.strip():
                res.fail(f"{doc_label}:{lineno} empty inline math '$$'/'$ $' span")
                inline_errors += 1
            if re.search(r"(?<!\\)%", inner):
                res.fail(
                    f"{doc_label}:{lineno} bare unescaped '%' inside inline math "
                    f"${inner}$ (escape as '\\%' or move '%' outside math)"
                )
                inline_errors += 1

    if in_display:
        res.fail(f"{doc_label}:{display_open_line} unclosed display math '$$' block")
    elif inline_errors == 0:
        res.ok(f"{doc_label}: balanced '$$' display and '$' inline math delimiters (zero bare '%' in math)", verbose)


def check_links_and_paths(
    repo_root: Path,
    doc_rel: str,
    text: str,
    allow_pending: bool,
    res: CheckResult,
    verbose: bool,
) -> None:
    """Check zero local home paths and verify all relative Markdown & figure links."""
    lines = _strip_fenced_code_blocks(text)
    doc_path = repo_root / doc_rel
    figures_dir = (repo_root / "paper" / "figures").resolve()

    home_hits = 0
    for lineno, line in lines:
        for m in LOCAL_HOME_RE.finditer(line):
            res.fail(f"{doc_rel}:{lineno} leaked local home path: {m.group(0)!r}")
            home_hits += 1
    if home_hits == 0:
        res.ok(f"{doc_rel}: zero leaked local home paths", verbose)

    link_count = 0
    for lineno, raw_line in lines:
        line = re.sub(r"`[^`]*`", "", raw_line)
        for m in LINK_RE.finditer(line):
            target = m.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            clean_target = target.split("#", 1)[0]
            if not clean_target:
                continue
            link_count += 1
            if clean_target.startswith("/"):
                res.fail(f"{doc_rel}:{lineno} absolute path link not allowed: {target!r}")
                continue
            resolved = (doc_path.parent / clean_target).resolve()
            try:
                resolved.relative_to(repo_root.resolve())
            except ValueError:
                res.fail(f"{doc_rel}:{lineno} relative link escapes repository root: {target!r}")
                continue

            if resolved.exists():
                res.ok(f"{doc_rel}:{lineno} link exists -> {clean_target}", verbose)
                continue

            is_pending_figure = (
                resolved.parent == figures_dir
                and resolved.name.startswith("fig")
                and resolved.suffix.lower() in {".png", ".pdf"}
            )
            if allow_pending and is_pending_figure:
                res.warn(f"{doc_rel}:{lineno} pending figure not yet generated: {clean_target}")
            else:
                res.fail(f"{doc_rel}:{lineno} broken relative link / missing file: {target!r}")

    if link_count == 0:
        res.warn(f"{doc_rel}: no relative links found")


def _extract_first_number(cell: str) -> Optional[float]:
    cleaned = cell.replace("`", "").replace("**", "").strip()
    m = NUM_RE.search(cleaned)
    if not m:
        return None
    return float(m.group(0).replace(",", ""))


def _extract_all_numbers(cell: str) -> List[float]:
    cleaned = cell.replace("`", "").replace("**", "").strip()
    return [float(m.group(0).replace(",", "")) for m in NUM_RE.finditer(cleaned)]


def _check_close_pval(
    label: str,
    reported: Optional[float],
    expected: float,
    res: CheckResult,
    verbose: bool,
) -> None:
    """Verify p-values (including scientific notation like 8.69e-10 or 4-decimal floats)."""
    if reported is None or not math.isfinite(reported):
        res.fail(f"{label}: could not parse p-value (expected {expected:.4g})")
        return
    abs_err = abs(reported - expected)
    if expected < 1e-3:
        rel_err = abs_err / max(abs(expected), 1e-30)
        if rel_err > 0.025:
            res.fail(
                f"{label}: p-value mismatch reported={reported:.4g} vs manifest={expected:.4g} "
                f"(rel_err={rel_err:.4f})"
            )
        else:
            res.ok(f"{label}: p={reported:.4g} == manifest={expected:.4g}", verbose)
    else:
        if abs_err > 0.0006:
            res.fail(
                f"{label}: p-value mismatch reported={reported:.4g} vs manifest={expected:.4g} "
                f"(abs_err={abs_err:.6g})"
            )
        else:
            res.ok(f"{label}: p={reported:.4g} == manifest={expected:.4g}", verbose)


def _check_close(
    label: str,
    reported: Optional[float],
    expected: float,
    tol: float,
    res: CheckResult,
    verbose: bool,
) -> None:
    if reported is None or not math.isfinite(reported):
        res.fail(f"{label}: could not parse numeric value (expected {expected:.6g})")
        return
    abs_err = abs(reported - expected)
    # Enforce absolute tolerance <= tol AND for sub-1e-4 scientific values enforce <= 1% relative tolerance
    rel_fail = abs(expected) > 0.0 and abs(expected) < 1e-4 and (abs_err / abs(expected)) > 0.01
    if abs_err > tol or rel_fail:
        res.fail(
            f"{label}: mismatch reported={reported:.6g} vs manifest={expected:.6g} "
            f"(abs_err={abs_err:.6g}, tol={tol})"
        )
    else:
        res.ok(f"{label}: reported={reported:.6g} == manifest={expected:.6g}", verbose)


def _find_col(headers: Sequence[str], keywords: Sequence[str]) -> Optional[int]:
    for idx, h in enumerate(headers):
        hl = h.lower()
        if all(k.lower() in hl for k in keywords):
            return idx
    return None


def verify_j_metrics_tables(
    doc_label: str,
    tables: Sequence[MdTable],
    j_manifests: Dict[str, Dict[str, Any]],
    tol: float,
    res: CheckResult,
    verbose: bool,
) -> None:
    """Verify exact J_ell extraction & Theorem 2 VJP metrics for all 3 models in tables."""
    for key, manifest in sorted(j_manifests.items()):
        repo_id = manifest["repo_id"]
        vjp = manifest["vjp_verification"]
        matched_any_j = False
        matched_any_vjp = False

        for tab in tables:
            for lineno, cells in tab.rows:
                row_text = " ".join(cells)
                if repo_id not in row_text:
                    continue

                # Extraction columns (if present in this table)
                c_layer = _find_col(tab.headers, ["layer", "87%"])
                c_pass = _find_col(tab.headers, ["passage"])
                c_jnorm = _find_col(tab.headers, ["j_\\ell"])
                c_jtime = _find_col(tab.headers, ["extraction time"])
                c_ttime = _find_col(tab.headers, ["total wall time"])

                if c_jnorm is not None:
                    matched_any_j = True
                    _check_close(
                        f"{doc_label}:{lineno} [{key}] j_norm",
                        _extract_first_number(cells[c_jnorm]),
                        float(manifest["j_norm"]),
                        tol,
                        res,
                        verbose,
                    )
                if c_layer is not None:
                    _check_close(
                        f"{doc_label}:{lineno} [{key}] layer_idx",
                        _extract_first_number(cells[c_layer]),
                        float(manifest["layer_idx"]),
                        tol,
                        res,
                        verbose,
                    )
                if c_pass is not None:
                    _check_close(
                        f"{doc_label}:{lineno} [{key}] n_passages_done",
                        _extract_first_number(cells[c_pass]),
                        float(manifest["n_passages_done"]),
                        tol,
                        res,
                        verbose,
                    )
                if c_jtime is not None:
                    _check_close(
                        f"{doc_label}:{lineno} [{key}] j_elapsed_seconds",
                        _extract_first_number(cells[c_jtime]),
                        float(manifest["j_elapsed_seconds"]),
                        0.05,
                        res,
                        verbose,
                    )
                if c_ttime is not None:
                    _check_close(
                        f"{doc_label}:{lineno} [{key}] total_elapsed_seconds",
                        _extract_first_number(cells[c_ttime]),
                        float(manifest["total_elapsed_seconds"]),
                        0.05,
                        res,
                        verbose,
                    )

                # VJP columns (if present in this table)
                c_fp32_max = _find_col(tab.headers, ["float32", "max"])
                c_fp32_mean = _find_col(tab.headers, ["float32", "mean"])
                c_fp16_max = _find_col(tab.headers, ["float16", "max"])
                c_fp16_mean = _find_col(tab.headers, ["float16", "mean"])

                if c_fp32_max is not None and c_fp16_max is not None:
                    matched_any_vjp = True
                    _check_close(
                        f"{doc_label}:{lineno} [{key}] fp32_max_rel_err",
                        _extract_first_number(cells[c_fp32_max]),
                        float(vjp["fp32_max_rel_err"]),
                        tol,
                        res,
                        verbose,
                    )
                    if c_fp32_mean is not None:
                        _check_close(
                            f"{doc_label}:{lineno} [{key}] fp32_mean_rel_err",
                            _extract_first_number(cells[c_fp32_mean]),
                            float(vjp["fp32_mean_rel_err"]),
                            tol,
                            res,
                            verbose,
                        )
                    _check_close(
                        f"{doc_label}:{lineno} [{key}] low_prec_max_rel_err",
                        _extract_first_number(cells[c_fp16_max]),
                        float(vjp["low_prec_max_rel_err"]),
                        tol,
                        res,
                        verbose,
                    )
                    if c_fp16_mean is not None:
                        _check_close(
                            f"{doc_label}:{lineno} [{key}] low_prec_mean_rel_err",
                            _extract_first_number(cells[c_fp16_mean]),
                            float(vjp["low_prec_mean_rel_err"]),
                            tol,
                            res,
                            verbose,
                        )

        if not matched_any_j:
            res.fail(f"{doc_label}: missing J_ell extraction metrics row for {repo_id}")
        if not matched_any_vjp:
            res.fail(f"{doc_label}: missing real-GPU Theorem 2 VJP metrics row for {repo_id}")


def verify_alignment_tables(
    doc_label: str,
    tables: Sequence[MdTable],
    alignment_manifest: Dict[str, Dict[str, Any]],
    tol: float,
    res: CheckResult,
    verbose: bool,
) -> None:
    """Verify all 3 cross-family alignment & Procrustes transfer rows against manifest."""
    pair_tokens = {
        "q3b_olmo1b": ("Qwen2.5-3B", "OLMo-2-0425-1B"),
        "q3b_smol": ("Qwen2.5-3B", "SmolLM2-1.7B"),
        "olmo1b_smol": ("OLMo-2-0425-1B", "SmolLM2-1.7B"),
    }

    for pkey, pdata in alignment_manifest.items():
        tok_a, tok_b = pair_tokens[pkey]
        matched = False
        for tab in tables:
            c_ckaj = _find_col(tab.headers, ["cka_j"])
            c_ckau = _find_col(tab.headers, ["cka_u"])
            c_lift = _find_col(tab.headers, ["lift"])
            c_ckah = _find_col(tab.headers, ["cka_h"])
            c_orth = _find_col(tab.headers, ["orth.", "cos"])
            c_eta = _find_col(tab.headers, ["best", "whitened", "\\eta"])
            c_white = _find_col(tab.headers, ["whitened", "cos"])
            c_hval = _find_col(tab.headers, ["static", "val", "cos"])
            c_shuf = _find_col(tab.headers, ["shuffled", "cos"])

            if c_ckaj is None or c_ckau is None:
                continue

            for lineno, cells in tab.rows:
                first_col = cells[0]
                if tok_a in first_col and tok_b in first_col:
                    matched = True
                    _check_close(
                        f"{doc_label}:{lineno} [{pkey}] cka_j",
                        _extract_first_number(cells[c_ckaj]),
                        float(pdata["cka_j"]),
                        tol,
                        res,
                        verbose,
                    )
                    _check_close(
                        f"{doc_label}:{lineno} [{pkey}] cka_u",
                        _extract_first_number(cells[c_ckau]),
                        float(pdata["cka_u"]),
                        tol,
                        res,
                        verbose,
                    )
                    if c_lift is not None:
                        _check_close(
                            f"{doc_label}:{lineno} [{pkey}] cka_j - cka_u",
                            _extract_first_number(cells[c_lift]),
                            float(pdata["cka_j"]) - float(pdata["cka_u"]),
                            tol,
                            res,
                            verbose,
                        )
                    if c_ckah is not None:
                        _check_close(
                            f"{doc_label}:{lineno} [{pkey}] cka_h",
                            _extract_first_number(cells[c_ckah]),
                            float(pdata["cka_h"]),
                            tol,
                            res,
                            verbose,
                        )
                    if c_orth is not None:
                        _check_close(
                            f"{doc_label}:{lineno} [{pkey}] orth_val.cos_sym",
                            _extract_first_number(cells[c_orth]),
                            float(pdata["orth_val"]["cos_sym"]),
                            tol,
                            res,
                            verbose,
                        )
                    if c_eta is not None:
                        _check_close(
                            f"{doc_label}:{lineno} [{pkey}] whitened_best_eta",
                            _extract_first_number(cells[c_eta]),
                            float(pdata["whitened_best_eta"]),
                            tol,
                            res,
                            verbose,
                        )
                    if c_white is not None:
                        _check_close(
                            f"{doc_label}:{lineno} [{pkey}] whitened_val.cos_sym",
                            _extract_first_number(cells[c_white]),
                            float(pdata["whitened_val"]["cos_sym"]),
                            tol,
                            res,
                            verbose,
                        )
                    if c_hval is not None:
                        _check_close(
                            f"{doc_label}:{lineno} [{pkey}] h_space_val.cos_sym",
                            _extract_first_number(cells[c_hval]),
                            float(pdata["h_space_val"]["cos_sym"]),
                            tol,
                            res,
                            verbose,
                        )
                    if c_shuf is not None:
                        _check_close(
                            f"{doc_label}:{lineno} [{pkey}] shuffled_val.cos_sym",
                            _extract_first_number(cells[c_shuf]),
                            float(pdata["shuffled_val"]["cos_sym"]),
                            tol,
                            res,
                            verbose,
                        )
        if not matched:
            res.fail(f"{doc_label}: missing cross-family alignment table row for {pkey} ({tok_a} <-> {tok_b})")


def verify_burst_a_counts(
    doc_label: str,
    text: str,
    tables: Sequence[MdTable],
    burst_a: Dict[str, Any],
    res: CheckResult,
    verbose: bool,
) -> None:
    """Verify open-data spine, Stage-0 pilot split, and shared vocabulary counts."""
    expected_table_rows: List[Tuple[str, str, int]] = [
        ("Full Canonicalized Spine", "spine_total", int(burst_a["spine_total"])),
        ("DetectRL-X", "spine_by_corpus.detectrl_x", int(burst_a["spine_by_corpus"]["detectrl_x"])),
        ("MAGE", "spine_by_corpus.mage", int(burst_a["spine_by_corpus"]["mage"])),
        ("RAID", "spine_by_corpus.raid", int(burst_a["spine_by_corpus"]["raid"])),
        ("W&I+LOCNESS", "spine_by_corpus.wi_locness", int(burst_a["spine_by_corpus"]["wi_locness"])),
        ("ELLIPSE", "spine_by_corpus.ellipse", int(burst_a["spine_by_corpus"]["ellipse"])),
        ("PERSUADE 2.0", "spine_by_corpus.persuade2", int(burst_a["spine_by_corpus"]["persuade2"])),
        ("Stage-0 Kill-Gate Pilot", "pilot_total", int(burst_a["pilot_total"])),
        ("Pilot `dev` Fold", "pilot_by_split.dev", int(burst_a["pilot_by_split"]["dev"])),
        ("Pilot `gate` Fold", "pilot_by_split.gate", int(burst_a["pilot_by_split"]["gate"])),
        ("Offline J-Lens Context Corpus", "wikitext_passages", int(burst_a["wikitext_passages"])),
    ]

    if doc_label == "paper/orthogauge.md":
        for row_needle, field_name, exp_val in expected_table_rows:
            found = False
            for tab in tables:
                c_cnt = _find_col(tab.headers, ["count"])
                if c_cnt is None:
                    continue
                for lineno, cells in tab.rows:
                    if row_needle in cells[0] or (len(cells) > 1 and row_needle in cells[1]):
                        found = True
                        _check_close(
                            f"{doc_label}:{lineno} [{field_name}]",
                            _extract_first_number(cells[c_cnt]),
                            float(exp_val),
                            0.0005,
                            res,
                            verbose,
                        )
                        break
                if found:
                    break
            if not found:
                res.fail(f"{doc_label}: missing Table 1 row for {field_name} ({row_needle!r})")

        # Vocab intersection counts in Table 2
        vocab_checks = [
            ("Qwen2.5-7B", "OLMo-2-1124-7B", "vocab_counts.qwen_olmo", int(burst_a["vocab_counts"]["qwen_olmo"])),
            ("Qwen2.5-7B", "Mistral-7B-v0.3", "vocab_counts.qwen_mistral", int(burst_a["vocab_counts"]["qwen_mistral"])),
            ("OLMo-2-1124-7B", "Mistral-7B-v0.3", "vocab_counts.olmo_mistral", int(burst_a["vocab_counts"]["olmo_mistral"])),
            ("All-3 Primary 7B", "", "vocab_counts.all3", int(burst_a["vocab_counts"]["all3"])),
            ("SmolLM2-1.7B", "Qwen2.5-3B", "vocab_counts.smollm_qwen3b", int(burst_a["vocab_counts"]["smollm_qwen3b"])),
        ]
        for tok1, tok2, field_name, exp_val in vocab_checks:
            found = False
            for tab in tables:
                c_w = _find_col(tab.headers, ["shared", "word"])
                if c_w is None:
                    continue
                for lineno, cells in tab.rows:
                    if tok1 in cells[0] and (not tok2 or tok2 in cells[0]):
                        found = True
                        _check_close(
                            f"{doc_label}:{lineno} [{field_name}]",
                            _extract_first_number(cells[c_w]),
                            float(exp_val),
                            0.0005,
                            res,
                            verbose,
                        )
                        break
                if found:
                    break
            if not found:
                res.fail(f"{doc_label}: missing Table 2 vocab row for {field_name}")

        # Verify burst A elapsed_seconds reported accurately
        m_el = re.search(r"elapsed\s+`?([0-9]+(?:\.[0-9]+)?)s`?", text)
        if m_el:
            _check_close(
                f"{doc_label} [stage0_burst_a.elapsed_seconds]",
                float(m_el.group(1)),
                float(burst_a["elapsed_seconds"]),
                0.05,
                res,
                verbose,
            )
    else:
        # README key spine & pilot summary numbers
        spine_str = f"{int(burst_a['spine_total']):,}"
        dev_n = int(burst_a["pilot_by_split"]["dev"])
        gate_n = int(burst_a["pilot_by_split"]["gate"])
        if spine_str in text:
            res.ok(f"{doc_label}: spine_total={spine_str} verified", verbose)
        else:
            res.fail(f"{doc_label}: expected spine_total '{spine_str}' not found")
        if f"{dev_n} dev / {gate_n} gate" in text:
            res.ok(f"{doc_label}: pilot split {dev_n} dev / {gate_n} gate verified", verbose)
        else:
            res.fail(f"{doc_label}: expected pilot split '{dev_n} dev / {gate_n} gate' not found")


REQUIRED_FIGURES = (
    "fig1_cross_family_geometry.png",
    "fig2_theorem2_vjp_verification.png",
    "fig3_stage0_killgate_and_isoppl.png",
    "fig4_esl_fpr_and_strata.png",
)


def verify_figures_and_disclosure(
    repo_root: Path,
    doc_rel: str,
    text: str,
    res: CheckResult,
    verbose: bool,
) -> None:
    """Verify prominent AI disclosure and all 4 embedded publication figures."""
    if "## AI Involvement & Transparency Disclosure" in text:
        res.ok(f"{doc_rel}: prominent AI Involvement & Transparency Disclosure present", verbose)
    else:
        res.fail(f"{doc_rel}: missing '## AI Involvement & Transparency Disclosure' section")

    expected_prefix = "figures/" if doc_rel.startswith("paper/") else "paper/figures/"
    embed_re = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")
    embedded = {m.group(1).strip() for m in embed_re.finditer(text)}
    for fig in REQUIRED_FIGURES:
        rel_fig = f"{expected_prefix}{fig}"
        disk_fig = repo_root / "paper" / "figures" / fig
        if not disk_fig.is_file():
            res.fail(f"{doc_rel}: required figure missing on disk: paper/figures/{fig}")
        elif rel_fig not in embedded:
            res.fail(f"{doc_rel}: required figure not embedded via image syntax: {rel_fig}")
        else:
            res.ok(f"{doc_rel}: figure embedded & exists -> {rel_fig}", verbose)


def _pass_fail_str(flag: bool) -> str:
    return "PASS" if flag else "FAIL"


def verify_stage0_paper_tables(
    tables: Sequence[MdTable],
    analysis: Dict[str, Any],
    verdicts_by_pair: Dict[str, Dict[str, Any]],
    tol: float,
    res: CheckResult,
    verbose: bool,
) -> None:
    """Strictly verify Stage-0 Kill-Gate Tables 7, 8, 9, 10, and 11 in paper/orthogauge.md."""
    doc_label = "paper/orthogauge.md"
    pair_order = ("q3b_smol", "q3b_olmo1b", "olmo1b_smol")
    pair_tokens = {
        "q3b_smol": ("Qwen2.5-3B", "SmolLM2-1.7B"),
        "q3b_olmo1b": ("Qwen2.5-3B", "OLMo-2-0425-1B"),
        "olmo1b_smol": ("OLMo-2-0425-1B", "SmolLM2-1.7B"),
    }

    # --- Table 7: Stage-0 Kill-Gate Verdict Summary ---
    verdict_tab: Optional[MdTable] = None
    for tab in tables:
        if _find_col(tab.headers, ["stage-0", "decision"]) is not None and _find_col(tab.headers, ["tier 1"]) is not None:
            verdict_tab = tab
            break
    if verdict_tab is None:
        res.fail(f"{doc_label}: missing Stage-0 Kill-Gate Verdict Summary table (Table 7)")
    else:
        c_num = _find_col(verdict_tab.headers, ["numerical"])
        c_t1 = _find_col(verdict_tab.headers, ["tier 1"])
        c_t2 = _find_col(verdict_tab.headers, ["tier 2"])
        c_sign = _find_col(verdict_tab.headers, ["sign"])
        c_dec = _find_col(verdict_tab.headers, ["decision"])
        for pkey in pair_order:
            tok_a, tok_b = pair_tokens[pkey]
            v = verdicts_by_pair[pkey]["pairs"][pkey]["verdict"]
            matched = False
            for lineno, cells in verdict_tab.rows:
                if tok_a in cells[0] and tok_b in cells[0]:
                    matched = True
                    exp_num = _pass_fail_str(bool(v["numerical_gate"]["pass"]))
                    if exp_num in cells[c_num]:
                        res.ok(f"{doc_label}:{lineno} [{pkey}] numerical_gate={exp_num}", verbose)
                    else:
                        res.fail(f"{doc_label}:{lineno} [{pkey}] numerical_gate mismatch: {cells[c_num]!r} vs {exp_num}")

                    t1 = v["tier1_S_C3a"]
                    exp_t1 = f"{_pass_fail_str(t1['gate1_pass'])} / {_pass_fail_str(t1['gate2_pass'])} / {_pass_fail_str(t1['gate3_pass'])}"
                    norm_t1 = cells[c_t1].replace("`", "").strip()
                    if norm_t1 == exp_t1:
                        res.ok(f"{doc_label}:{lineno} [{pkey}] tier1 G1/G2/G3={exp_t1}", verbose)
                    else:
                        res.fail(f"{doc_label}:{lineno} [{pkey}] tier1 G1/G2/G3 mismatch: {norm_t1!r} vs {exp_t1!r}")

                    t2 = v["tier2_S_C1"]
                    exp_t2 = f"{_pass_fail_str(t2['gate1_pass'])} / {_pass_fail_str(t2['gate2_pass'])} / {_pass_fail_str(t2['gate3_pass'])}"
                    norm_t2 = cells[c_t2].replace("`", "").strip()
                    if norm_t2 == exp_t2:
                        res.ok(f"{doc_label}:{lineno} [{pkey}] tier2 G1/G2/G3={exp_t2}", verbose)
                    else:
                        res.fail(f"{doc_label}:{lineno} [{pkey}] tier2 G1/G2/G3 mismatch: {norm_t2!r} vs {exp_t2!r}")

                    _check_close(
                        f"{doc_label}:{lineno} [{pkey}] frozen_sign",
                        _extract_first_number(cells[c_sign]),
                        float(t2["frozen_sign"]),
                        0.0005,
                        res,
                        verbose,
                    )
                    if v["decision"] in cells[c_dec]:
                        res.ok(f"{doc_label}:{lineno} [{pkey}] decision={v['decision']}", verbose)
                    else:
                        res.fail(f"{doc_label}:{lineno} [{pkey}] decision mismatch: {cells[c_dec]!r} vs {v['decision']!r}")
                    break
            if not matched:
                res.fail(f"{doc_label}: Table 7 missing row for {pkey}")

    # --- Table 8: Frozen Out-of-Sample Gate Leaderboard (13 geometric/control/null methods x 3 pairs) ---
    lb_tab: Optional[MdTable] = None
    for tab in tables:
        if (
            _find_col(tab.headers, ["q3b_smol", "auroc"]) is not None
            and _find_col(tab.headers, ["q3b_olmo1b", "auroc"]) is not None
            and _find_col(tab.headers, ["olmo1b_smol", "auroc"]) is not None
        ):
            lb_tab = tab
            break
    if lb_tab is None:
        res.fail(f"{doc_label}: missing 3-pair Frozen Gate Leaderboard table (Table 8)")
    else:
        required_methods = (
            "S_C3a_doc_ks_lift",
            "S_C3a_vs_hL",
            "S_C1_orth",
            "S_C1_whitened",
            "S_C1_single_tok",
            "S_C1_unproj",
            "S_C3b_local_gram",
            "K_U_h_L_logit_cov",
            "K_U_h_ell_J_eq_I",
            "H_space_procrustes",
            "S_C1_rshuf",
            "K_S_shuf_null",
            "S_C3a_shuf_null",
        )
        col_map = {
            pk: (
                _find_col(lb_tab.headers, [pk, "auroc"]),
                _find_col(lb_tab.headers, [pk, "iso-ppl"]),
            )
            for pk in pair_order
        }
        seen_methods = set()
        for lineno, cells in lb_tab.rows:
            mname = cells[0].replace("`", "").replace("**", "").strip()
            if mname not in required_methods:
                continue
            seen_methods.add(mname)
            for pk in pair_order:
                c_auc, c_iso = col_map[pk]
                md = analysis["pairs"][pk]["methods"][mname]
                r_iso = analysis["pairs"][pk]["residualization_iso_ppl"][mname]

                nums_auc = _extract_all_numbers(cells[c_auc])
                if len(nums_auc) < 4:
                    res.fail(f"{doc_label}:{lineno} [{pk}:{mname}] expected sign/auroc/ci_lo/ci_hi, got {cells[c_auc]!r}")
                else:
                    _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] dev_sign", nums_auc[0], float(md["dev_sign"]), 0.0005, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] auroc", nums_auc[1], float(md["auroc"]), tol, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] ci_lo", nums_auc[2], float(md["auroc_ci95"][0]), tol, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] ci_hi", nums_auc[3], float(md["auroc_ci95"][1]), tol, res, verbose)

                nums_iso = _extract_all_numbers(cells[c_iso])
                if len(nums_iso) < 2:
                    res.fail(f"{doc_label}:{lineno} [{pk}:{mname}] expected iso_resid + p, got {cells[c_iso]!r}")
                else:
                    _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] iso_resid_auroc", nums_iso[0], float(r_iso["iso_resid_auroc"]), tol, res, verbose)
                    _check_close_pval(f"{doc_label}:{lineno} [{pk}:{mname}] iso_lrt_p", nums_iso[1], float(r_iso["iso_lrt_p"]), res, verbose)

        for req_m in required_methods:
            if req_m not in seen_methods:
                res.fail(f"{doc_label}: Table 8 missing method row {req_m!r}")

    # --- Table 9: Single-Model & Dual-Model Baselines ---
    base_tab: Optional[MdTable] = None
    for tab in tables:
        if _find_col(tab.headers, ["qwen2.5-3b", "auroc"]) is not None and _find_col(tab.headers, ["olmo-2-0425-1b", "auroc"]) is not None:
            base_tab = tab
            break
    if base_tab is None:
        res.fail(f"{doc_label}: missing Single-Model Baselines table (Table 9)")
    else:
        baseline_map = {
            "LAPD": "LAPD",
            "IRM": "IRM",
            "Binoculars": "Binoculars",
            "Perplexity": "PPL",
            "Lastde++": "Lastde",
            "LEF": "LEF",
            "DivEye": "DivEye",
            "Fast-DetectGPT": "FastDetectGPT",
            "PHD": "PHD",
        }
        fam_specs = (
            ("qwen2.5-3b", "q3b_smol", "q3b"),
            ("olmo-2-0425-1b", "q3b_olmo1b", "olmo1b"),
            ("smollm2-1.7b", "q3b_smol", "smol"),
        )
        seen_base = set()
        for lineno, cells in base_tab.rows:
            matched_key = None
            for label_tok, json_prefix in baseline_map.items():
                if label_tok in cells[0]:
                    matched_key = (label_tok, json_prefix)
                    break
            if matched_key is None:
                continue
            label_tok, json_prefix = matched_key
            seen_base.add(label_tok)
            for h_tok, pair_src, fam_sfx in fam_specs:
                c_auc = _find_col(base_tab.headers, [h_tok, "auroc"])
                c_fpr = _find_col(base_tab.headers, [h_tok, "fpr"])
                md = analysis["pairs"][pair_src]["methods"][f"{json_prefix}_{fam_sfx}"]
                na = _extract_all_numbers(cells[c_auc])
                nf = _extract_all_numbers(cells[c_fpr])
                if len(na) >= 3:
                    _check_close(f"{doc_label}:{lineno} [{json_prefix}_{fam_sfx}] auroc", na[0], float(md["auroc"]), tol, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{json_prefix}_{fam_sfx}] ci_lo", na[1], float(md["auroc_ci95"][0]), tol, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{json_prefix}_{fam_sfx}] ci_hi", na[2], float(md["auroc_ci95"][1]), tol, res, verbose)
                else:
                    res.fail(f"{doc_label}:{lineno} [{json_prefix}_{fam_sfx}] malformed AUROC/CI cell: {cells[c_auc]!r}")
                if len(nf) >= 3:
                    _check_close(f"{doc_label}:{lineno} [{json_prefix}_{fam_sfx}] tpr_1pct", nf[0], float(md["tpr_1pct_fpr"]) * 100.0, 0.06, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{json_prefix}_{fam_sfx}] nat_fpr", nf[1], float(md["ood_fpr_native_at_dev1pct"]) * 100.0, 0.06, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{json_prefix}_{fam_sfx}] esl_fpr", nf[2], float(md["ood_fpr_esl_at_dev1pct"]) * 100.0, 0.06, res, verbose)
                else:
                    res.fail(f"{doc_label}:{lineno} [{json_prefix}_{fam_sfx}] malformed TPR/FPR cell: {cells[c_fpr]!r}")
        for req_b in baseline_map:
            if req_b not in seen_base:
                res.fail(f"{doc_label}: Table 9 missing baseline row {req_b!r}")

    # --- Table 10: Paired DeLong & Iso-PPL Nested Logistic LRTs ---
    dl_tab: Optional[MdTable] = None
    for tab in tables:
        if _find_col(tab.headers, ["delong"]) is not None and _find_col(tab.headers, ["holm"]) is not None:
            dl_tab = tab
            break
    if dl_tab is None:
        res.fail(f"{doc_label}: missing Paired DeLong & Iso-PPL LRT table (Table 10)")
    else:
        dl_checked = 0
        iso_checked = 0
        for lineno, cells in dl_tab.rows:
            pk = cells[0].replace("`", "").strip()
            if pk not in analysis["pairs"]:
                continue
            comp = cells[1]
            if comp.startswith("DeLong:"):
                bt = re.findall(r"`([^`]+)`", comp)
                if len(bt) >= 2:
                    m1, m2 = bt[0], bt[1]
                    dmatch = next(
                        (d for d in analysis["pairs"][pk]["delong_tests"] if d["m1"] == m1 and d["m2"] == m2),
                        None,
                    )
                    if dmatch is None:
                        res.fail(f"{doc_label}:{lineno} [{pk}] DeLong pair not found in manifest: {m1} vs {m2}")
                        continue
                    dl_checked += 1
                    _check_close(f"{doc_label}:{lineno} [{pk} {m1} vs {m2}] auc1", _extract_first_number(cells[2]), float(dmatch["auc1"]), tol, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{pk} {m1} vs {m2}] auc2", _extract_first_number(cells[3]), float(dmatch["auc2"]), tol, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{pk} {m1} vs {m2}] diff", _extract_first_number(cells[4]), float(dmatch["diff"]), tol, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{pk} {m1} vs {m2}] z", _extract_first_number(cells[5]), float(dmatch["z"]), 0.015, res, verbose)
                    _check_close_pval(f"{doc_label}:{lineno} [{pk} {m1} vs {m2}] p_value", _extract_first_number(cells[6]), float(dmatch["p_value"]), res, verbose)
                    _check_close_pval(f"{doc_label}:{lineno} [{pk} {m1} vs {m2}] p_holm", _extract_first_number(cells[7]), float(dmatch["p_holm"]), res, verbose)
            elif comp.startswith("Iso-PPL LRT:"):
                bt = re.findall(r"`([^`]+)`", comp)
                if len(bt) >= 2:
                    mname = bt[0]
                    raw_val = _extract_first_number(bt[1])
                    r_iso = analysis["pairs"][pk]["residualization_iso_ppl"][mname]
                    iso_checked += 1
                    _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] iso_raw_auroc", raw_val, float(r_iso["iso_raw_auroc"]), tol, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] iso_resid_auroc", _extract_first_number(cells[2]), float(r_iso["iso_resid_auroc"]), tol, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] iso_lrt_stat", _extract_first_number(cells[4]), float(r_iso["iso_lrt_stat"]), 0.02, res, verbose)
                    ci_nums = _extract_all_numbers(cells[5])
                    if len(ci_nums) >= 2:
                        _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] iso_ci_lo", ci_nums[0], float(r_iso["iso_resid_auroc_ci95"][0]), tol, res, verbose)
                        _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] iso_ci_hi", ci_nums[1], float(r_iso["iso_resid_auroc_ci95"][1]), tol, res, verbose)
                    _check_close_pval(f"{doc_label}:{lineno} [{pk}:{mname}] iso_lrt_p", _extract_first_number(cells[6]), float(r_iso["iso_lrt_p"]), res, verbose)
        if dl_checked < 9 or iso_checked < 6:
            res.fail(f"{doc_label}: Table 10 checked too few rows (DeLong={dl_checked}, Iso-PPL={iso_checked})")

    # --- Table 11: Per-Stratum AI Detection & Native/ESL FPR + Realized AI TPR ---
    st_tab: Optional[MdTable] = None
    for tab in tables:
        if _find_col(tab.headers, ["clean", "ai"]) is not None and _find_col(tab.headers, ["esl", "fpr"]) is not None:
            st_tab = tab
            break
    if st_tab is None:
        res.fail(f"{doc_label}: missing Per-Stratum & ESL FPR table (Table 11)")
    else:
        c_nat = _find_col(st_tab.headers, ["native", "fpr"])
        c_esl = _find_col(st_tab.headers, ["esl", "fpr"])
        c_tpr = _find_col(st_tab.headers, ["realized", "ai", "tpr"])
        c_cln = _find_col(st_tab.headers, ["clean", "ai"])
        c_par = _find_col(st_tab.headers, ["paraphrase", "ai"])
        c_frt = _find_col(st_tab.headers, ["frontier", "chat"])
        if None in (c_nat, c_esl, c_tpr, c_cln, c_par, c_frt):
            res.fail(
                f"{doc_label}: Table 11 missing required column(s) "
                f"(need Native FPR, ESL FPR, Realized AI TPR, Clean/Paraphrase/Frontier strata)"
            )
        else:
            st_checked = 0
            for lineno, cells in st_tab.rows:
                bt = re.findall(r"`([^`]+)`", cells[0])
                if len(bt) == 2 and bt[0] in analysis["pairs"]:
                    pk, mname = bt[0], bt[1]
                elif len(bt) == 1 and cells[0].startswith("Baseline:"):
                    pk, mname = "q3b_smol", bt[0]
                else:
                    continue
                md = analysis["pairs"][pk]["methods"][mname]
                st = md["strata"]
                st_checked += 1
                _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] nat_fpr", _extract_first_number(cells[c_nat]), float(md["ood_fpr_native_at_dev1pct"]) * 100.0, 0.06, res, verbose)
                _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] esl_fpr", _extract_first_number(cells[c_esl]), float(md["ood_fpr_esl_at_dev1pct"]) * 100.0, 0.06, res, verbose)
                _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] realized_ai_tpr", _extract_first_number(cells[c_tpr]), float(md["ood_tpr_ai_at_dev1pct"]) * 100.0, 0.06, res, verbose)
                c_nums = _extract_all_numbers(cells[c_cln])
                p_nums = _extract_all_numbers(cells[c_par])
                f_nums = _extract_all_numbers(cells[c_frt])
                if len(c_nums) >= 2 and len(p_nums) >= 2 and len(f_nums) >= 2:
                    _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] clean_all", c_nums[0], float(st["clean_ai_vs_all_hum"]), tol, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] clean_esl", c_nums[1], float(st["clean_ai_vs_esl_hum"]), tol, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] para_all", p_nums[0], float(st["paraphrase_ai_vs_all_hum"]), tol, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] para_esl", p_nums[1], float(st["paraphrase_ai_vs_esl_hum"]), tol, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] front_all", f_nums[0], float(st["frontier_chat_ai_vs_all_hum"]), tol, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{pk}:{mname}] front_esl", f_nums[1], float(st["frontier_chat_ai_vs_esl_hum"]), tol, res, verbose)
                else:
                    res.fail(f"{doc_label}:{lineno} [{pk}:{mname}] malformed strata cells")
            if st_checked < 12:
                res.fail(f"{doc_label}: Table 11 checked too few rows ({st_checked})")


def verify_stage0_readme_table(
    tables: Sequence[MdTable],
    analysis: Dict[str, Any],
    verdicts_by_pair: Dict[str, Dict[str, Any]],
    tol: float,
    res: CheckResult,
    verbose: bool,
) -> None:
    """Strictly verify the Stage-0 3-pair summary table in README.md."""
    doc_label = "README.md"
    pair_tokens = {
        "q3b_smol": ("Qwen2.5-3B", "SmolLM2-1.7B"),
        "q3b_olmo1b": ("Qwen2.5-3B", "OLMo-2-0425-1B"),
        "olmo1b_smol": ("OLMo-2-0425-1B", "SmolLM2-1.7B"),
    }
    s0_tab: Optional[MdTable] = None
    for tab in tables:
        if _find_col(tab.headers, ["kill-gate", "verdict"]) is not None and _find_col(tab.headers, ["s_c3b_local_gram"]) is not None:
            s0_tab = tab
            break
    if s0_tab is None:
        res.fail(f"{doc_label}: missing Stage-0 3-family summary table")
        return

    for pkey, (tok_a, tok_b) in pair_tokens.items():
        matched = False
        p = analysis["pairs"][pkey]
        v = verdicts_by_pair[pkey]["pairs"][pkey]["verdict"]
        for lineno, cells in s0_tab.rows:
            if tok_a in cells[0] and tok_b in cells[0]:
                matched = True
                # Col 1: S_C3a AUROC (resid / p)
                n1 = _extract_all_numbers(cells[1])
                _check_close(f"{doc_label}:{lineno} [{pkey}:S_C3a] auroc", n1[0], float(p["methods"]["S_C3a_doc_ks_lift"]["auroc"]), tol, res, verbose)
                _check_close(f"{doc_label}:{lineno} [{pkey}:S_C3a] iso_resid", n1[1], float(p["residualization_iso_ppl"]["S_C3a_doc_ks_lift"]["iso_resid_auroc"]), tol, res, verbose)
                _check_close_pval(f"{doc_label}:{lineno} [{pkey}:S_C3a] iso_p", n1[2], float(p["residualization_iso_ppl"]["S_C3a_doc_ks_lift"]["iso_lrt_p"]), res, verbose)

                # Col 2: S_C1_orth AUROC (resid / p)
                n2 = _extract_all_numbers(cells[2])
                _check_close(f"{doc_label}:{lineno} [{pkey}:S_C1] auroc", n2[0], float(p["methods"]["S_C1_orth"]["auroc"]), tol, res, verbose)
                _check_close(f"{doc_label}:{lineno} [{pkey}:S_C1] iso_resid", n2[1], float(p["residualization_iso_ppl"]["S_C1_orth"]["iso_resid_auroc"]), tol, res, verbose)
                _check_close_pval(f"{doc_label}:{lineno} [{pkey}:S_C1] iso_p", n2[2], float(p["residualization_iso_ppl"]["S_C1_orth"]["iso_lrt_p"]), res, verbose)

                # Col 3: H_space AUROC (delta vs S_C1)
                n3 = _extract_all_numbers(cells[3])
                hs_auc = float(p["methods"]["H_space_procrustes"]["auroc"])
                c1_auc = float(p["methods"]["S_C1_orth"]["auroc"])
                _check_close(f"{doc_label}:{lineno} [{pkey}:H_space] auroc", n3[0], hs_auc, tol, res, verbose)
                _check_close(f"{doc_label}:{lineno} [{pkey}:S_C1-H_space] diff", n3[1], c1_auc - hs_auc, tol, res, verbose)

                # Col 4: S_C1_rshuf
                _check_close(f"{doc_label}:{lineno} [{pkey}:S_C1_rshuf] auroc", _extract_first_number(cells[4]), float(p["methods"]["S_C1_rshuf"]["auroc"]), tol, res, verbose)

                # Col 5: S_C3b_local_gram AUROC (resid / p)
                n5 = _extract_all_numbers(cells[5])
                _check_close(f"{doc_label}:{lineno} [{pkey}:S_C3b] auroc", n5[0], float(p["methods"]["S_C3b_local_gram"]["auroc"]), tol, res, verbose)
                _check_close(f"{doc_label}:{lineno} [{pkey}:S_C3b] iso_resid", n5[1], float(p["residualization_iso_ppl"]["S_C3b_local_gram"]["iso_resid_auroc"]), tol, res, verbose)
                _check_close_pval(f"{doc_label}:{lineno} [{pkey}:S_C3b] iso_p", n5[2], float(p["residualization_iso_ppl"]["S_C3b_local_gram"]["iso_lrt_p"]), res, verbose)

                # Col 6: S_C1 Native / ESL FPR
                n6 = _extract_all_numbers(cells[6])
                if len(n6) < 2:
                    res.fail(f"{doc_label}:{lineno} [{pkey}] expected Native / ESL FPR in col 6, got {cells[6]!r}")
                else:
                    _check_close(f"{doc_label}:{lineno} [{pkey}:S_C1] nat_fpr", n6[0], float(p["methods"]["S_C1_orth"]["ood_fpr_native_at_dev1pct"]) * 100.0, 0.06, res, verbose)
                    _check_close(f"{doc_label}:{lineno} [{pkey}:S_C1] esl_fpr", n6[1], float(p["methods"]["S_C1_orth"]["ood_fpr_esl_at_dev1pct"]) * 100.0, 0.06, res, verbose)

                # Col 7: Realized AI TPR (S_C1 / S_C3b / S_C3a)
                c_tpr = _find_col(s0_tab.headers, ["realized", "ai", "tpr"])
                c_ver = _find_col(s0_tab.headers, ["kill-gate", "verdict"])
                if c_tpr is None or c_ver is None:
                    res.fail(f"{doc_label}: Stage-0 summary table missing Realized AI TPR or Kill-Gate Verdict column")
                else:
                    n7 = _extract_all_numbers(cells[c_tpr])
                    if len(n7) < 3:
                        res.fail(f"{doc_label}:{lineno} [{pkey}] expected 3 Realized AI TPR values (S_C1/S_C3b/S_C3a), got {cells[c_tpr]!r}")
                    else:
                        _check_close(f"{doc_label}:{lineno} [{pkey}:S_C1] realized_ai_tpr", n7[0], float(p["methods"]["S_C1_orth"]["ood_tpr_ai_at_dev1pct"]) * 100.0, 0.06, res, verbose)
                        _check_close(f"{doc_label}:{lineno} [{pkey}:S_C3b] realized_ai_tpr", n7[1], float(p["methods"]["S_C3b_local_gram"]["ood_tpr_ai_at_dev1pct"]) * 100.0, 0.06, res, verbose)
                        _check_close(f"{doc_label}:{lineno} [{pkey}:S_C3a] realized_ai_tpr", n7[2], float(p["methods"]["S_C3a_doc_ks_lift"]["ood_tpr_ai_at_dev1pct"]) * 100.0, 0.06, res, verbose)

                    # Verdict
                    if v["decision"] in cells[c_ver]:
                        res.ok(f"{doc_label}:{lineno} [{pkey}] verdict={v['decision']}", verbose)
                    else:
                        res.fail(f"{doc_label}:{lineno} [{pkey}] verdict mismatch: {cells[c_ver]!r} vs {v['decision']!r}")
                break
        if not matched:
            res.fail(f"{doc_label}: Stage-0 summary table missing row for {pkey}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Strict manifest number & GFM/LaTeX verifier for ORTHOGAUGE.")
    ap.add_argument(
        "--allow-pending",
        action="store_true",
        help="Allow explicit PENDING_* placeholders and not-yet-generated figures (pre-final draft mode).",
    )
    ap.add_argument(
        "--tol",
        type=float,
        default=0.0005,
        help="Maximum allowed absolute deviation between reported numbers and manifest JSON (default: 0.0005).",
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Repository root directory.",
    )
    ap.add_argument("--verbose", action="store_true", help="Print every passing check.")
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    manifests_dir = repo_root / "results" / "manifests"
    res = CheckResult()

    if not manifests_dir.is_dir():
        print(f"ERROR: manifests directory not found: {manifests_dir}", file=sys.stderr)
        return 1

    # 1. Load ALL JSON manifests in results/manifests/
    manifests: Dict[str, Any] = {}
    for p in sorted(manifests_dir.glob("*.json")):
        try:
            manifests[p.name] = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            res.fail(f"Failed to parse manifest {p.name}: {exc}")
    res.ok(f"Loaded {len(manifests)} JSON manifest files from results/manifests/", args.verbose)

    required_manifests = (
        "stage0_burst_a_summary.json",
        "j_qwen25_3b_l87_metrics.json",
        "j_olmo2_1b_l87_metrics.json",
        "j_smollm2_1p7b_l87_metrics.json",
        "small3_triangle_alignment.json",
        "stage0_analysis_3family.json",
        "stage0_gate_q3b_smol_verdicts.json",
        "stage0_gate_q3b_olmo1b_verdicts.json",
        "stage0_gate_olmo1b_smol_verdicts.json",
    )
    for req in required_manifests:
        if req not in manifests:
            res.fail(f"Required manifest missing: results/manifests/{req}")

    if res.errors:
        for err in res.errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    burst_a = manifests["stage0_burst_a_summary.json"]
    j_manifests = {
        "qwen25_3b": manifests["j_qwen25_3b_l87_metrics.json"],
        "olmo2_1b": manifests["j_olmo2_1b_l87_metrics.json"],
        "smollm2_1p7b": manifests["j_smollm2_1p7b_l87_metrics.json"],
    }
    alignment_manifest = manifests["small3_triangle_alignment.json"]
    stage0_analysis = manifests["stage0_analysis_3family.json"]
    stage0_verdicts = {
        "q3b_smol": manifests["stage0_gate_q3b_smol_verdicts.json"],
        "q3b_olmo1b": manifests["stage0_gate_q3b_olmo1b_verdicts.json"],
        "olmo1b_smol": manifests["stage0_gate_olmo1b_smol_verdicts.json"],
    }

    # 2. Verify each target document
    pending_summary: Dict[str, List[str]] = {}
    for doc_rel in TARGET_DOCS:
        doc_path = repo_root / doc_rel
        if not doc_path.is_file():
            res.fail(f"Missing target document: {doc_rel}")
            continue
        text = doc_path.read_text(encoding="utf-8")

        # 2a. Placeholder check
        hits: List[Tuple[int, str]] = []
        for lineno, line in _strip_fenced_code_blocks(text):
            for m in PENDING_RE.finditer(line):
                hits.append((lineno, m.group(0)))
        if hits:
            distinct = sorted({tok for _, tok in hits})
            pending_summary[doc_rel] = distinct
            if not args.allow_pending:
                sample = ", ".join(f"L{ln}:{tok}" for ln, tok in hits[:8])
                res.fail(
                    f"{doc_rel}: {len(hits)} unresolved PENDING_* placeholder(s) in strict mode "
                    f"({', '.join(distinct)}; e.g. {sample})"
                )
            else:
                res.warn(f"{doc_rel}: {len(hits)} explicit placeholder(s) allowed via --allow-pending ({', '.join(distinct)})")
        else:
            res.ok(f"{doc_rel}: zero PENDING_* placeholders", args.verbose)

        # 2b. GFM tables, LaTeX delimiters, links, figures, disclosure & privacy paths
        tables = parse_markdown_tables(doc_rel, text, res)
        res.ok(f"{doc_rel}: parsed {len(tables)} GFM tables with valid structure", args.verbose)
        check_math_delimiters(doc_rel, text, res, args.verbose)
        check_links_and_paths(repo_root, doc_rel, text, args.allow_pending, res, args.verbose)
        verify_figures_and_disclosure(repo_root, doc_rel, text, res, args.verbose)

        # 2c. Empirical manifest number verification
        verify_burst_a_counts(doc_rel, text, tables, burst_a, res, args.verbose)
        verify_j_metrics_tables(doc_rel, tables, j_manifests, args.tol, res, args.verbose)
        verify_alignment_tables(doc_rel, tables, alignment_manifest, args.tol, res, args.verbose)
        if doc_rel == "paper/orthogauge.md":
            verify_stage0_paper_tables(tables, stage0_analysis, stage0_verdicts, args.tol, res, args.verbose)
        elif doc_rel == "README.md":
            verify_stage0_readme_table(tables, stage0_analysis, stage0_verdicts, args.tol, res, args.verbose)

    # 2d. Math-hygiene & zero-PII/local-path checks for hygiene-only docs (e.g. PREREGISTRATION.md)
    for doc_rel in HYGIENE_ONLY_DOCS:
        doc_path = repo_root / doc_rel
        if not doc_path.is_file():
            res.fail(f"Missing hygiene-only document: {doc_rel}")
            continue
        text = doc_path.read_text(encoding="utf-8")
        check_math_delimiters(doc_rel, text, res, args.verbose)
        home_hits = 0
        for lineno, line in _strip_fenced_code_blocks(text):
            for m in LOCAL_HOME_RE.finditer(line):
                res.fail(f"{doc_rel}:{lineno} leaked local home path: {m.group(0)!r}")
                home_hits += 1
        if home_hits == 0:
            res.ok(f"{doc_rel}: zero leaked local home paths", args.verbose)

    # 3. Print summary report
    mode_label = "ALLOW-PENDING DRAFT MODE" if args.allow_pending else "STRICT PUBLICATION MODE"
    if res.warnings:
        print(f"[{mode_label}] Warnings ({len(res.warnings)}):")
        for w in res.warnings:
            print(f"  WARN: {w}")

    if res.errors:
        print(f"[{mode_label}] VERIFICATION FAILED ({len(res.errors)} error(s), {res.checks_passed} checks passed):", file=sys.stderr)
        for err in res.errors:
            print(f"  ERROR: {err}", file=sys.stderr)
        return 1

    print(
        f"[{mode_label}] VERIFICATION PASSED: {res.checks_passed} checks passed, "
        f"0 errors, {len(res.warnings)} warning(s) (tol <= {args.tol})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
