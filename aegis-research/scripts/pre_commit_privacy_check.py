"""Pre-commit privacy guard scanning staged files for PHI or artifacts."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml_research.privacy import scan_staged_or_file  # noqa: E402


def get_staged_files(repo_root: Path) -> list[str]:
    """Return staged Added/Copied/Modified/Renamed paths relative to root."""
    out = subprocess.check_output(
        [
            "git",
            "-C",
            str(repo_root),
            "diff",
            "--cached",
            "--name-only",
            "--diff-filter=ACMR",
        ],
        text=True,
    )
    return [line.strip() for line in out.splitlines() if line.strip()]


def main() -> int:
    """Scan staged files and exit non-zero if any privacy violation occurs."""
    parser = argparse.ArgumentParser(
        description="Aegis pre-commit privacy gate"
    )
    parser.add_argument(
        "--all-staged",
        action="store_true",
        help="Scan all currently staged files (default behavior).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=ROOT,
        help="Git repository root.",
    )
    args = parser.parse_args()

    staged = get_staged_files(args.repo_root)
    all_violations: list[tuple[str, list[str]]] = []
    for rel in staged:
        full = args.repo_root / rel
        v = scan_staged_or_file(rel, content=None)
        if not v and full.exists() and full.is_file():
            try:
                txt = full.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                txt = ""
            v = scan_staged_or_file(rel, content=txt)
        if v:
            all_violations.append((rel, v))

    if all_violations:
        print("PRIVACY GATE BLOCKED COMMIT:")
        for rel, reasons in all_violations:
            print(f"  - {rel}: {', '.join(reasons)}")
        return 1
    print(f"Privacy pre-commit check passed ({len(staged)} staged files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
