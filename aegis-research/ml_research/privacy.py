"""Privacy protection, output-path enforcement, and staged-file scanner."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

BLOCKED_ARTIFACT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".xml",
        ".zip",
        ".parquet",
        ".csv",
        ".tsv",
        ".sqlite",
        ".db",
        ".pkl",
        ".pickle",
        ".joblib",
        ".npy",
        ".npz",
        ".pt",
        ".pth",
        ".onnx",
        ".mlmodel",
        ".mlpackage",
        ".safetensors",
        ".bin",
        ".h5",
        ".hdf5",
        ".feather",
        ".ipc",
        ".log",
    }
)

BLOCKED_PATH_PREFIXES: tuple[str, ...] = (
    "data_local/",
    "aegis-research/data_local/",
    "models_local/",
    "aegis-research/models_local/",
    "exports/",
    "aegis-research/exports/",
    "apple_health_export/",
    "aegis-research/apple_health_export/",
)

_RAW_HK_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+[+-]\d{4}\b"
)
_PERSONAL_FINGERPRINT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<HealthData\b", re.IGNORECASE),
    re.compile(r"HKCharacteristicTypeIdentifierDateOfBirth", re.IGNORECASE),
    re.compile(r"HKCharacteristicTypeIdentifierBiologicalSex", re.IGNORECASE),
    re.compile(r"BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY"),
)


def _load_local_blocklist_patterns() -> tuple[re.Pattern[str], ...]:
    """Load optional owner-local regex patterns from gitignored data_local."""
    blocklist_path = (
        Path(__file__).resolve().parents[1]
        / "data_local"
        / ".privacy_blocklist.txt"
    )
    if not blocklist_path.exists():
        return ()
    patterns: list[re.Pattern[str]] = []
    for raw_line in blocklist_path.read_text(
        encoding="utf-8", errors="ignore"
    ).splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#"):
            patterns.append(re.compile(line))
    return tuple(patterns)


_LEGACY_PUBLIC_REPORTS: frozenset[str] = frozenset(
    {
        "aegis-research/docs/00_HEALTH_EXPORT_AUDIT.md",
        "aegis-research/docs/01_BASELINE_AND_ML_BENCHMARK.md",
        "aegis-research/docs/00_ENVIRONMENT_CHECK.md",
    }
)


def _norm_rel(path: str | Path) -> str:
    return str(path).replace("\\", "/").lstrip("./")


_AEGIS_ROOT = Path(__file__).resolve().parents[1]
_ALLOWED_PRIVATE_ROOTS: tuple[Path, ...] = (
    (_AEGIS_ROOT / "data_local").resolve(strict=False),
    (_AEGIS_ROOT / "models_local").resolve(strict=False),
    (_AEGIS_ROOT / "exports").resolve(strict=False),
    (_AEGIS_ROOT / "apple_health_export").resolve(strict=False),
)


def is_private_local_path(path: str | Path) -> bool:
    """Return True if resolved path resides strictly inside private dirs."""
    try:
        p = Path(path)
        if not p.is_absolute():
            # Resolve relative to cwd, aegis-research root, or repo root
            candidates = [
                p.resolve(strict=False),
                (_AEGIS_ROOT / p).resolve(strict=False),
                (_AEGIS_ROOT.parent / p).resolve(strict=False),
            ]
        else:
            candidates = [p.resolve(strict=False)]

        tmp_root = Path(tempfile.gettempdir()).resolve(strict=False)
        allowed = (*_ALLOWED_PRIVATE_ROOTS, tmp_root)
        for resolved in candidates:
            for root in allowed:
                if resolved == root or root in resolved.parents:
                    return True
    except OSError:
        return False
    return False


def assert_private_output_path(
    path: str | Path, allow_public_synthetic: bool = False
) -> Path:
    """Raise PermissionError if personal output targets a tracked path."""
    out = Path(path)
    if allow_public_synthetic:
        return out
    if not is_private_local_path(out):
        raise PermissionError(
            f"Refusing to write personal research artifact to tracked path: "
            f"{out}. Route personal outputs to data_local/reports/ or "
            "models_local/."
        )
    return out


def scan_staged_or_file(
    path: str | Path,
    content: str | None = None,
    *,
    allow_legacy_untouched: bool = False,
) -> list[str]:
    """Return list of privacy violations for a staged or candidate file."""
    norm = _norm_rel(path)
    if allow_legacy_untouched and norm in _LEGACY_PUBLIC_REPORTS:
        return []

    violations: list[str] = []
    lower_name = Path(norm).name.lower()

    if any(
        norm.startswith(pref) or f"/{pref}" in norm
        for pref in BLOCKED_PATH_PREFIXES
    ):
        violations.append(f"blocked_private_directory:{norm}")

    ext = Path(norm).suffix.lower()
    if ext in BLOCKED_ARTIFACT_EXTENSIONS and not norm.endswith(".schema.json"):
        violations.append(f"blocked_artifact_extension:{ext}")

    if (
        lower_name.endswith(".bundle.json")
        or lower_name.endswith(".manifest_v2.json")
        or lower_name.endswith(".manifest.json")
    ) and "schemas/" not in norm:
        violations.append(f"blocked_model_artifact_json:{norm}")

    if "_private." in lower_name:
        violations.append(f"private_marked_filename:{norm}")

    if content is None:
        p = Path(path)
        if p.exists() and p.is_file():
            try:
                content = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                content = ""
        else:
            content = ""

    if content and not norm.endswith("ml_research/privacy.py"):
        if _RAW_HK_TS_RE.search(content):
            violations.append("raw_healthkit_timestamp_detected")
        for pat in (
            *_PERSONAL_FINGERPRINT_PATTERNS,
            *_load_local_blocklist_patterns(),
        ):
            if pat.search(content):
                violations.append(f"personal_data_marker:{pat.pattern}")

    return violations
