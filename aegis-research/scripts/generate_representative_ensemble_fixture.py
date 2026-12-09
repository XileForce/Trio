"""Write the representative trajectory-ensemble fixture.

The committed JSON under ``tests/fixtures`` and the Swift package copy
are produced only by this script. Tests load those bytes.
"""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path


def _bootstrap(root: Path) -> None:
    package = root / "ml_research"
    export = package / "mobile_export"

    def ensure(name: str, path: Path) -> None:
        if name in sys.modules:
            return
        module = types.ModuleType(name)
        module.__path__ = [str(path)]  # type: ignore[attr-defined]
        module.__package__ = name
        sys.modules[name] = module

    sys.path.insert(0, str(root))
    ensure("ml_research", package)
    ensure("ml_research.mobile_export", export)


def _manifest(directory: Path, record: dict[str, int | str]) -> None:
    path = directory / "lightweight_fixtures_manifest_v1.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    files = manifest["files"]
    files["representative_trajectory_ensemble_v1.json"] = record
    path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    _bootstrap(root)
    from ml_research.mobile_export.representative_ensemble import (
        FIXTURE_NAME,
        build_representative_document,
        dump_document,
        file_record,
    )

    fixtures = root / "tests" / "fixtures"
    document = build_representative_document(fixtures)
    payload = dump_document(document)
    record = file_record(payload)
    fixtures.mkdir(parents=True, exist_ok=True)
    (fixtures / FIXTURE_NAME).write_bytes(payload)
    _manifest(fixtures, record)
    swift = (
        root.parent
        / "aegis-observational"
        / "Tests"
        / "Fixtures"
    )
    swift.mkdir(parents=True, exist_ok=True)
    (swift / FIXTURE_NAME).write_bytes(payload)
    manifest_name = "lightweight_fixtures_manifest_v1.json"
    (swift / manifest_name).write_bytes((fixtures / manifest_name).read_bytes())
    digest = hashlib.sha256(payload).hexdigest()
    print(f"{FIXTURE_NAME} sha256={digest} bytes={len(payload)}")


if __name__ == "__main__":
    main()
