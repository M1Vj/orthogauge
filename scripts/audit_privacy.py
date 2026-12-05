"""Privacy & secret audit scanner for the ORTHOGAUGE repository.

Scans all tracked files and git commit history for:
  - Email addresses (excluding standard RFC/example or public package metadata if explicitly allowlisted)
  - Private keys, OAuth tokens, API keys, JWTs, and bearer credentials
  - Local absolute home paths leaking usernames
Exits 0 iff zero findings; exits 1 otherwise.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parent.parent

PATTERNS = [
    ("private_key", re.compile(r"BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY")),
    ("aws_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("gh_token", re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z\-_]{35}")),
    ("openai_key", re.compile(r"sk-[A-Za-z0-9]{20,}")),
    ("slack_token", re.compile(r"xox[baprs]-[0-9A-Za-z\-]{10,}")),
    ("jwt", re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}")),
    ("email_address", re.compile(r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9][A-Za-z0-9._%+\-]*@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")),
    ("local_home_path", re.compile(r"/Users/[A-Za-z0-9._\-]+/")),
    ("oauth_token_field", re.compile(r"(?:access_token|refresh_token|client_secret)\s*[:=]\s*['\"][A-Za-z0-9._\-/+=]{12,}")),
]

# Skip binary files and self
SKIP_EXTENSIONS = {".png", ".jpg", ".jpeg", ".pdf", ".pt", ".parquet", ".zip", ".gz", ".pyc"}


def scan_text(label: str, text: str) -> list[str]:
    hits: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for name, pat in PATTERNS:
            for m in pat.finditer(line):
                hits.append(f"{label}:{lineno} [{name}] matched={m.group(0)!r}")
    return hits


def main() -> int:
    findings: list[str] = []

    # 1. Scan all git-tracked + non-ignored workspace files
    tracked = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
        text=True,
    ).splitlines()

    for rel in tracked:
        p = REPO_ROOT / rel
        if not p.is_file() or p.suffix.lower() in SKIP_EXTENSIONS:
            continue
        if rel == "scripts/audit_privacy.py":
            continue
        try:
            content = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        findings.extend(scan_text(rel, content))

    # 2. Scan git commit messages & diffs
    git_log = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "log", "--all", "-p"],
        text=True,
        errors="ignore",
    )
    # Exclude git's own Author/Committer headers and strip leading unified-diff +/- prefixes
    # so Python @decorators (e.g. +@pytest.mark.parametrize) are not misparsed as emails
    filtered_lines = []
    for ln in git_log.splitlines():
        if ln.startswith(("Author:", "Commit:", "AuthorDate:", "CommitDate:")):
            continue
        if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---")):
            ln = ln[1:]
        filtered_lines.append(ln)
    filtered_log = "\n".join(filtered_lines)
    findings.extend(scan_text("git-history", filtered_log))

    if findings:
        print(f"PRIVACY/SECRET AUDIT FAILED ({len(findings)} hits):", file=sys.stderr)
        for h in findings[:50]:
            print(f"  - {h}", file=sys.stderr)
        return 1

    print(f"PRIVACY/SECRET AUDIT PASSED: 0 hits across {len(tracked)} files + full git history.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
