"""Privacy & secret audit scanner for the ORTHOGAUGE repository.

Scans all tracked files and git commit history for:
  - Email addresses (commit Author/Committer headers must use GitHub noreply addresses)
  - Private keys, OAuth tokens, API keys, JWTs, and bearer credentials
  - Local absolute home/temp paths and private orchestration/harness artifacts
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
    # Dynamically joined so this scanner never contains literal forbidden strings
    ("infra_harness_ref", re.compile(re.escape("colab_" + "lease"), re.IGNORECASE)),
    ("infra_receipt_ref", re.compile(re.escape("lease_" + "receipts"), re.IGNORECASE)),
    ("infra_ledger_ref", re.compile(re.escape("cu_budget_" + "ledger"), re.IGNORECASE)),
    ("infra_worker_schema", re.compile(re.escape("bounded_worker_" + "report_v1"), re.IGNORECASE)),
    ("local_agent_dir", re.compile(re.escape(".cod" + "ex/"))),
    ("macos_temp_path", re.compile(re.escape("/var/" + "folders/"))),
]

NOREPLY_EMAIL_RE = re.compile(
    r"^(?:[A-Za-z0-9._%+\-]+@"
    + re.escape("users.noreply.github.com")
    + r"|noreply"
    + "@"
    + re.escape("github.com")
    + r")$",
    re.IGNORECASE,
)
COMMIT_SHA_RE = re.compile(r"^commit ([0-9a-f]{40})\b")
HEADER_EMAIL_RE = re.compile(r"<([^<>]+)>")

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

    # 2. Verify every git commit Author & Committer email uses a GitHub noreply address
    commit_identities = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "log", "--all", "--format=%H\t%ae\t%ce"],
        text=True,
        errors="ignore",
    ).splitlines()
    for row in commit_identities:
        parts = row.split("\t")
        if len(parts) != 3:
            continue
        sha, author_email, committer_email = parts
        if not NOREPLY_EMAIL_RE.match(author_email.strip()):
            findings.append(f"git-history:{sha[:12]} [non_noreply_author_email] {author_email!r}")
        if not NOREPLY_EMAIL_RE.match(committer_email.strip()):
            findings.append(f"git-history:{sha[:12]} [non_noreply_committer_email] {committer_email!r}")

    # 3. Scan git commit messages, headers & diffs
    git_log = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "log", "--all", "-p", "--format=fuller"],
        text=True,
        errors="ignore",
    )
    # Validate commit Author/Commit headers instead of skipping blindly, and strip leading
    # unified-diff +/- prefixes so Python @decorators are not misparsed as emails
    filtered_lines = []
    in_header = False
    current_commit = "unknown"
    for ln in git_log.splitlines():
        m_sha = COMMIT_SHA_RE.match(ln)
        if m_sha:
            in_header = True
            current_commit = m_sha.group(1)[:12]
            continue
        if in_header:
            if ln == "":
                in_header = False
                continue
            if ln.startswith(("Author:", "Commit:", "Committer:")):
                m_email = HEADER_EMAIL_RE.search(ln)
                if not m_email or not NOREPLY_EMAIL_RE.match(m_email.group(1).strip()):
                    findings.append(f"git-history:{current_commit} [non_noreply_header] {ln.strip()!r}")
                else:
                    # Still scan the non-email portion of the header line for secrets/paths
                    prefix = ln[: m_email.start()]
                    findings.extend(scan_text(f"git-history:{current_commit}", prefix))
                continue
            if ln.startswith(("AuthorDate:", "CommitDate:", "Merge:")):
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
