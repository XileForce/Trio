"""Write the authoritative lightweight fixture bundle.

The committed JSON under ``tests/fixtures`` and the project-store copy
are produced only by this script. Tests load those bytes; they do not
refit the models.
"""

from __future__ import annotations

from pathlib import Path

from ml_research.mobile_export.lightweight_fixtures import (
    copy_fixture_bundle,
    write_fixture_bundle,
)

_STORE = Path("/cursor/stores/bc-cfd738ce-271e-4daf-b3e1-93cca0ae5b8f/internal")


def main() -> None:
    repo_fixtures = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
    manifest = write_fixture_bundle(repo_fixtures)
    copy_fixture_bundle(repo_fixtures, _STORE)
    print(manifest)


if __name__ == "__main__":
    main()
