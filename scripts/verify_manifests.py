"""Lightweight SHA-256 manifest verifier for ORTHOGAUGE result artifacts.

Scans `results/manifests/*_manifest.json`, validates manifest schema strictly,
verifies byte sizes and SHA-256 digests of all committed files under
`results/manifests/` as well as any heavy/staging artifacts (`.pt`, `.parquet`,
corpus JSONs) present locally under `artifacts_tmp/`, and exits non-zero on
ANY hash mismatch, byte-size mismatch, missing committed artifact, or
malformed manifest.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFESTS_DIR = REPO_ROOT / "results" / "manifests"
DEFAULT_ARTIFACTS_DIR = REPO_ROOT / "artifacts_tmp"

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
EXTERNAL_ARTIFACT_SUFFIXES = {".pt", ".pth", ".parquet", ".bin", ".safetensors", ".tar", ".gz", ".zip"}
# Staging JSONs larger than 100 KiB (e.g. vocab splits, passage corpora) live in gitignored artifacts_tmp/
EXTERNAL_STAGING_JSON_MIN_BYTES = 100_000


@dataclass(frozen=True)
class EntryReport:
    manifest: str
    entry_path: str
    status: str  # VERIFIED_COMMITTED | VERIFIED_ARTIFACTS_TMP | EXTERNAL_ABSENT | MISSING_COMMITTED | MISMATCH | MALFORMED
    location: Optional[str]
    expected_bytes: Optional[int]
    actual_bytes: Optional[int]
    detail: str = ""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_safe_relpath(rel: str) -> bool:
    if not rel or rel.startswith(("/", "\\")):
        return False
    parts = Path(rel).parts
    if not parts or any(part in ("..", "") for part in parts):
        return False
    return True


def _is_external_staging_entry(rel: str, expected_bytes: int) -> bool:
    suffix = Path(rel).suffix.lower()
    if suffix in EXTERNAL_ARTIFACT_SUFFIXES:
        return True
    if suffix == ".json" and expected_bytes >= EXTERNAL_STAGING_JSON_MIN_BYTES:
        return True
    return False


def _index_artifacts(artifacts_dir: Path) -> Dict[str, List[Path]]:
    index: Dict[str, List[Path]] = {}
    if not artifacts_dir.is_dir():
        return index
    for candidate in sorted(artifacts_dir.rglob("*")):
        if candidate.is_file():
            index.setdefault(candidate.name, []).append(candidate)
    return index


def _format_rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def verify_manifests(
    manifests_dir: Path = DEFAULT_MANIFESTS_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    *,
    strict_all: bool = False,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verify all `*_manifest.json` files in `manifests_dir` and return a structured report."""
    root = repo_root or manifests_dir.parent.parent
    entries: List[EntryReport] = []
    errors: List[str] = []

    if not manifests_dir.is_dir():
        errors.append(f"Manifests directory does not exist: {manifests_dir.name}")
        return {
            "ok": False,
            "manifests_checked": 0,
            "entries": [],
            "counts": {},
            "errors": errors,
        }

    manifest_files = sorted(manifests_dir.glob("*_manifest.json"))
    artifacts_index = _index_artifacts(artifacts_dir)

    for mf in manifest_files:
        try:
            payload = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            msg = f"{mf.name}: malformed JSON ({exc})"
            errors.append(msg)
            entries.append(EntryReport(mf.name, "<manifest>", "MALFORMED", None, None, None, str(exc)))
            continue

        if not isinstance(payload, dict):
            msg = f"{mf.name}: top-level JSON must be an object"
            errors.append(msg)
            entries.append(EntryReport(mf.name, "<manifest>", "MALFORMED", None, None, None, msg))
            continue

        files_list = payload.get("files")
        if not isinstance(files_list, list) or len(files_list) == 0:
            msg = f"{mf.name}: 'files' must be a non-empty list"
            errors.append(msg)
            entries.append(EntryReport(mf.name, "<manifest>", "MALFORMED", None, None, None, msg))
            continue

        for idx, item in enumerate(files_list):
            if not isinstance(item, dict):
                msg = f"{mf.name}: files[{idx}] must be an object"
                errors.append(msg)
                entries.append(EntryReport(mf.name, f"<files[{idx}]>", "MALFORMED", None, None, None, msg))
                continue

            rel_path = item.get("path")
            expected_sha = item.get("sha256")
            expected_bytes = item.get("bytes")

            if not isinstance(rel_path, str) or not _is_safe_relpath(rel_path):
                msg = f"{mf.name}: files[{idx}] has invalid path {rel_path!r}"
                errors.append(msg)
                entries.append(EntryReport(mf.name, str(rel_path), "MALFORMED", None, None, None, msg))
                continue

            if not isinstance(expected_sha, str) or not SHA256_RE.match(expected_sha):
                msg = f"{mf.name}: {rel_path} has invalid sha256 {expected_sha!r}"
                errors.append(msg)
                entries.append(EntryReport(mf.name, rel_path, "MALFORMED", None, None, None, msg))
                continue

            if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes < 0:
                msg = f"{mf.name}: {rel_path} has invalid bytes {expected_bytes!r}"
                errors.append(msg)
                entries.append(EntryReport(mf.name, rel_path, "MALFORMED", None, None, None, msg))
                continue

            # Resolve location: prefer committed copy in results/manifests/, then artifacts_tmp/
            committed_candidate = manifests_dir / rel_path
            resolved_path: Optional[Path] = None
            source_kind: Optional[str] = None

            if committed_candidate.is_file():
                resolved_path = committed_candidate
                source_kind = "committed"
            else:
                direct_art = artifacts_dir / rel_path
                if direct_art.is_file():
                    resolved_path = direct_art
                    source_kind = "artifacts_tmp"
                else:
                    matches = artifacts_index.get(Path(rel_path).name, [])
                    if matches:
                        resolved_path = matches[0]
                        source_kind = "artifacts_tmp"

            if resolved_path is None:
                is_external = _is_external_staging_entry(rel_path, expected_bytes)
                if is_external and not strict_all:
                    entries.append(
                        EntryReport(
                            mf.name,
                            rel_path,
                            "EXTERNAL_ABSENT",
                            None,
                            expected_bytes,
                            None,
                            "gitignored staging/heavy artifact not present locally",
                        )
                    )
                else:
                    msg = f"{mf.name}: referenced file missing: {rel_path}"
                    errors.append(msg)
                    entries.append(
                        EntryReport(
                            mf.name,
                            rel_path,
                            "MISSING_COMMITTED",
                            None,
                            expected_bytes,
                            None,
                            "missing required artifact",
                        )
                    )
                continue

            actual_bytes = int(resolved_path.stat().st_size)
            actual_sha = _sha256_file(resolved_path)
            loc_str = _format_rel(resolved_path, root)

            if actual_bytes != expected_bytes or actual_sha != expected_sha:
                detail = (
                    f"bytes={actual_bytes} (expected {expected_bytes}), "
                    f"sha256={actual_sha[:12]}... (expected {expected_sha[:12]}...)"
                )
                errors.append(f"{mf.name}: mismatch for {rel_path} at {loc_str} ({detail})")
                entries.append(
                    EntryReport(mf.name, rel_path, "MISMATCH", loc_str, expected_bytes, actual_bytes, detail)
                )
                continue

            status = "VERIFIED_COMMITTED" if source_kind == "committed" else "VERIFIED_ARTIFACTS_TMP"
            entries.append(EntryReport(mf.name, rel_path, status, loc_str, expected_bytes, actual_bytes, "ok"))

    counts: Dict[str, int] = {}
    for entry in entries:
        counts[entry.status] = counts.get(entry.status, 0) + 1

    return {
        "ok": len(errors) == 0,
        "manifests_checked": len(manifest_files),
        "entries": [entry.__dict__ for entry in entries],
        "counts": counts,
        "errors": errors,
    }


def _print_human_report(report: Dict[str, Any]) -> None:
    print(f"Manifest verification: checked {report['manifests_checked']} manifest(s).")
    by_manifest: Dict[str, List[Dict[str, Any]]] = {}
    for e in report["entries"]:
        by_manifest.setdefault(e["manifest"], []).append(e)

    for mf_name, mf_entries in by_manifest.items():
        print(f"  {mf_name}:")
        for e in mf_entries:
            status = e["status"]
            loc = f" -> {e['location']}" if e["location"] else ""
            extra = f" ({e['detail']})" if e["detail"] and e["detail"] != "ok" else ""
            print(f"    [{status}] {e['entry_path']}{loc}{extra}")

    counts = report["counts"]
    summary_parts = [f"{k}={v}" for k, v in sorted(counts.items())]
    print("Summary: " + (", ".join(summary_parts) if summary_parts else "no entries"))

    if report["errors"]:
        print(f"MANIFEST VERIFICATION FAILED ({len(report['errors'])} error(s)):", file=sys.stderr)
        for err in report["errors"]:
            print(f"  - {err}", file=sys.stderr)
    else:
        print("MANIFEST VERIFICATION PASSED.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify SHA-256 manifests under results/manifests/.")
    parser.add_argument(
        "--manifests-dir",
        type=Path,
        default=DEFAULT_MANIFESTS_DIR,
        help="Directory containing *_manifest.json files (default: results/manifests).",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Optional local staging directory for heavy artifacts (default: artifacts_tmp).",
    )
    parser.add_argument(
        "--strict-all",
        action="store_true",
        help="Fail if external/gitignored staging artifacts (.pt, .parquet, large JSONs) are absent.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    args = parser.parse_args(argv)

    report = verify_manifests(
        manifests_dir=args.manifests_dir,
        artifacts_dir=args.artifacts_dir,
        strict_all=args.strict_all,
        repo_root=REPO_ROOT,
    )
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_human_report(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
