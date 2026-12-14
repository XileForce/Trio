"""Privacy protection, output-path enforcement, and staged-file scanner.

Owner-authorized public artifacts are aggregate benchmark metrics only.
Raw exports, individual readings, per-window archives, identifiable
timelines, personalized weights and adapters, private caches, personal
data fingerprints, credentials, and device identifiers stay outside Git.
"""

from __future__ import annotations

import os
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
        ".mlmodelc",
        ".safetensors",
        ".bin",
        ".h5",
        ".hdf5",
        ".feather",
        ".ipc",
        ".log",
        ".gguf",
        ".ckpt",
        ".adapter",
        ".ort",
        ".tflite",
        ".weights",
        ".jsonl",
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

# Owner-authorized publication classes. Anything else stays private.
PUBLIC_AGGREGATE_KINDS: tuple[str, ...] = (
    "aggregate_model_accuracy",
    "benchmark_table",
    "model_comparison",
    "aggregate_contextual_performance",
    "aggregate_controller_regime_comparison",
    "aggregate_event_statistics",
    "training_inference_performance",
    "architecture_description",
    "engineering_acceptance_report",
    "owner_approved_conclusion",
)

STRICTLY_PRIVATE_CLASSES: tuple[str, ...] = (
    "raw_export",
    "individual_cgm_reading",
    "individual_insulin_reading",
    "individual_meal_reading",
    "individual_wearable_reading",
    "per_window_archive",
    "identifiable_event_timeline",
    "personalized_physiological_coefficient",
    "personalized_weights",
    "personalized_adapter",
    "private_cache",
    "personal_data_fingerprint",
    "credential",
    "device_id",
)

_FILENAME_CLASS_TOKENS: tuple[tuple[str, str], ...] = (
    ("per_window", "per_window_archive"),
    ("window_archive", "per_window_archive"),
    ("prediction_archive", "per_window_archive"),
    ("event_timeline", "identifiable_event_timeline"),
    ("identifiable_timeline", "identifiable_event_timeline"),
    ("physio_coeff", "personalized_physiological_coefficient"),
    ("personalized_coeff", "personalized_physiological_coefficient"),
    ("lora_adapter", "personalized_adapter"),
    ("personalized_adapter", "personalized_adapter"),
    ("dataset_fingerprint", "personal_data_fingerprint"),
    ("cgm_readings", "individual_cgm_reading"),
    ("insulin_readings", "individual_insulin_reading"),
    ("meal_readings", "individual_meal_reading"),
    ("wearable_readings", "individual_wearable_reading"),
)

_EXTENSION_CLASSES: dict[str, str] = {
    ".xml": "raw_export",
    ".zip": "raw_export",
    ".pt": "personalized_weights",
    ".pth": "personalized_weights",
    ".safetensors": "personalized_weights",
    ".bin": "personalized_weights",
    ".onnx": "personalized_weights",
    ".gguf": "personalized_weights",
    ".ckpt": "personalized_weights",
    ".weights": "personalized_weights",
    ".pkl": "personalized_weights",
    ".pickle": "personalized_weights",
    ".joblib": "personalized_weights",
    ".adapter": "personalized_adapter",
    ".npz": "private_cache",
    ".npy": "private_cache",
    ".jsonl": "per_window_archive",
    ".parquet": "raw_export",
    ".csv": "raw_export",
    ".tsv": "raw_export",
}

_RAW_HK_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\s+[+-]\d{4}\b"
)
_PERSONAL_FINGERPRINT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<HealthData\b", re.IGNORECASE),
    re.compile(r"HKCharacteristicTypeIdentifierDateOfBirth", re.IGNORECASE),
    re.compile(r"HKCharacteristicTypeIdentifierBiologicalSex", re.IGNORECASE),
    re.compile(r"BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY"),
)
_READING_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"HKQuantityTypeIdentifierBloodGlucose"),
        "individual_cgm_reading",
    ),
    (
        re.compile(r"HKQuantityTypeIdentifierInsulinDelivery"),
        "individual_insulin_reading",
    ),
    (
        re.compile(r"HKQuantityTypeIdentifierDietary"),
        "individual_meal_reading",
    ),
)
_CREDENTIAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(
        r"(?i)\b(?:api[_-]?key|secret|password|token)\b\s*[:=]\s*"
        r"['\"][^'\"]{8,}['\"]"
    ),
)
_DEVICE_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"identifierForVendor"),
    re.compile(r"\bIOPlatformUUID\b"),
    re.compile(
        r"(?i)\bdevice[_-]?id\b\s*[:=]\s*['\"][A-Fa-f0-9-]{8,}['\"]"
    ),
)
_FINGERPRINT_VALUE_RE = re.compile(
    r"(?i)dataset_fingerprint['\"]?\s*[:=]\s*['\"][0-9a-f]{32,}['\"]"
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


def _under_allowed(resolved: Path, allowed: tuple[Path, ...]) -> bool:
    for root in allowed:
        if resolved == root or root in resolved.parents:
            return True
    return False


def _resolved_candidate(path: str | Path) -> Path:
    """Resolve *path* unambiguously against the active working directory.

    Only when running directly inside ``_AEGIS_ROOT`` with an explicit
    ``aegis-research/...`` repo-root-relative path is the repo-root anchor
    used, and the returned resolved ``Path`` is always that exact target.
    """
    p = Path(path)
    if p.is_absolute():
        return p.resolve(strict=False)
    cwd = Path.cwd().resolve(strict=False)
    if (
        cwd == _AEGIS_ROOT.resolve(strict=False)
        and p.parts
        and p.parts[0] == _AEGIS_ROOT.name
    ):
        return (_AEGIS_ROOT.parent / p).resolve(strict=False)
    return (cwd / p).resolve(strict=False)


def _private_root_is_symlink() -> bool:
    for name in (
        "data_local",
        "models_local",
        "exports",
        "apple_health_export",
    ):
        candidate = _AEGIS_ROOT / name
        if candidate.is_symlink():
            return True
    return False


def is_private_local_path(path: str | Path) -> bool:
    """Return True if a resolved path resides strictly inside private dirs."""
    try:
        if "\x00" in str(path):
            return False
        if _private_root_is_symlink():
            return False
        tmp_root = Path(tempfile.gettempdir()).resolve(strict=False)
        allowed = (*_ALLOWED_PRIVATE_ROOTS, tmp_root)
        resolved = _resolved_candidate(path)
        return _under_allowed(resolved, allowed)
    except (OSError, RuntimeError):
        return False


def _symlink_escapes(path: str | Path) -> bool:
    """True when any symlink component or private root threatens containment.

    Walks every path component (including nonexistent leaf directories),
    catches symlink loops (RuntimeError) and broken links, and rejects
    symlinks inside private, temp, or repository roots.
    """
    try:
        if _private_root_is_symlink():
            return True
        tmp_root = Path(tempfile.gettempdir()).resolve(strict=False)
        allowed = (*_ALLOWED_PRIVATE_ROOTS, tmp_root)
        repo_root = _AEGIS_ROOT.parent.resolve(strict=False)
        raw = Path(path)
        if raw.is_absolute():
            cursor = Path(raw.anchor)
            parts = raw.parts[1:]
        else:
            cwd = Path.cwd().resolve(strict=False)
            if (
                cwd == _AEGIS_ROOT.resolve(strict=False)
                and raw.parts
                and raw.parts[0] == _AEGIS_ROOT.name
            ):
                cursor = _AEGIS_ROOT.parent.resolve(strict=False)
            else:
                cursor = cwd
            parts = raw.parts
        for part in parts:
            if part in {"", "."}:
                continue
            if part == "..":
                cursor = cursor.parent
                continue
            cursor = cursor / part
            if cursor.is_symlink():
                target = cursor.resolve(strict=False)
                parent = cursor.parent.resolve(strict=False)
                if (
                    not _under_allowed(target, allowed)
                    or _under_allowed(parent, allowed)
                    or _under_allowed(parent, (repo_root,))
                ):
                    return True
                cursor = target
        resolved = _resolved_candidate(path)
        if resolved.is_symlink() or (
            resolved.exists() and resolved.is_symlink()
        ):
            if not _under_allowed(resolved.resolve(strict=False), allowed):
                return True
    except (OSError, RuntimeError):
        return True
    return False


def assert_private_output_path(
    path: str | Path, allow_public_synthetic: bool = False
) -> Path:
    """Raise PermissionError if personal output targets a tracked path.

    Returns the exact resolved ``Path`` that was validated so callers write
    to the same destination that was checked. Note: path validation cannot
    eliminate concurrent filesystem TOCTOU races on its own; use
    ``safe_open_private_output`` (``O_NOFOLLOW``) when opening files.
    """
    out = Path(path)
    if "\x00" in str(out):
        raise PermissionError("Refusing a path that contains a null byte.")
    if allow_public_synthetic:
        return out.resolve(strict=False)
    if _symlink_escapes(out) or not is_private_local_path(out):
        raise PermissionError(
            f"Refusing to write personal research artifact to tracked path: "
            f"{out}. Route personal outputs to data_local/reports/ or "
            "models_local/."
        )
    return _resolved_candidate(out)


def safe_open_private_output(
    path: str | Path,
    mode: str = "wb",
    encoding: str | None = None,
):
    """Validate and open a private output file with O_NOFOLLOW protection.

    Limitation: while ``O_NOFOLLOW`` prevents following a symlink planted at
    the final filename between validation and open, concurrent replacement of
    an intermediate directory during ``mkdir``/``open`` remains a host-OS
    TOCTOU risk outside user-space atomic directory descriptors.
    """
    if mode not in {"w", "wb", "a", "ab", "x", "xb"}:
        raise ValueError(f"Unsupported safe_open_private_output mode: {mode!r}")
    resolved = assert_private_output_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if _symlink_escapes(resolved):
        raise PermissionError(f"Symlink detected at private output: {resolved}")
    flags = os.O_WRONLY | os.O_CREAT
    if "w" in mode:
        flags |= os.O_TRUNC
    elif "a" in mode:
        flags |= os.O_APPEND
    elif "x" in mode:
        flags |= os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(resolved, flags, 0o600)
    try:
        if "b" in mode:
            return os.fdopen(fd, mode)
        return os.fdopen(fd, mode, encoding=encoding or "utf-8")
    except Exception:
        os.close(fd)
        raise


def assert_public_aggregate_kind(kind: str) -> str:
    """Accept only owner-authorized aggregate publication classes."""
    if kind not in PUBLIC_AGGREGATE_KINDS:
        raise PermissionError(
            f"Refusing to treat {kind!r} as a public artifact. "
            "Only owner-authorized aggregate benchmark metrics may be "
            "published. Private classes: "
            + ", ".join(STRICTLY_PRIVATE_CLASSES)
        )
    return kind


def _filename_violations(norm: str) -> list[str]:
    violations: list[str] = []
    lower_name = Path(norm).name.lower()
    lower_path = norm.lower()
    if any(
        norm.startswith(pref) or f"/{pref}" in norm
        for pref in BLOCKED_PATH_PREFIXES
    ):
        violations.append(f"blocked_private_directory:{norm}")
        if "cache/" in lower_path:
            violations.append("private_class:private_cache")
        if "apple_health_export" in lower_path or lower_name.endswith(
            ".xml"
        ):
            violations.append("private_class:raw_export")

    ext = Path(norm).suffix.lower()
    if ext in BLOCKED_ARTIFACT_EXTENSIONS and not norm.endswith(".schema.json"):
        violations.append(f"blocked_artifact_extension:{ext}")
        mapped = _EXTENSION_CLASSES.get(ext)
        if mapped:
            violations.append(f"private_class:{mapped}")

    if (
        lower_name.endswith(".bundle.json")
        or lower_name.endswith(".manifest_v2.json")
        or lower_name.endswith(".manifest.json")
    ) and "schemas/" not in norm:
        violations.append(f"blocked_model_artifact_json:{norm}")
        violations.append("private_class:personalized_weights")

    if "_private." in lower_name:
        violations.append(f"private_marked_filename:{norm}")

    for token, klass in _FILENAME_CLASS_TOKENS:
        if token in lower_name or token in lower_path:
            violations.append(f"private_class:{klass}")
    return violations


def _content_violations(norm: str, content: str) -> list[str]:
    if not content or norm.endswith("ml_research/privacy.py"):
        return []
    violations: list[str] = []
    if _RAW_HK_TS_RE.search(content):
        violations.append("raw_healthkit_timestamp_detected")
        violations.append("private_class:raw_export")
    for pat in (
        *_PERSONAL_FINGERPRINT_PATTERNS,
        *_load_local_blocklist_patterns(),
    ):
        if pat.search(content):
            violations.append(f"personal_data_marker:{pat.pattern}")
            if "HealthData" in pat.pattern or "HKCharacteristic" in pat.pattern:
                violations.append("private_class:raw_export")
            if "PRIVATE" in pat.pattern:
                violations.append("private_class:credential")
    for pat, klass in _READING_PATTERNS:
        if pat.search(content):
            violations.append(f"private_class:{klass}")
    for pat in _CREDENTIAL_PATTERNS:
        if pat.search(content):
            violations.append(f"private_class:credential:{pat.pattern}")
    for pat in _DEVICE_ID_PATTERNS:
        if pat.search(content):
            violations.append(f"private_class:device_id:{pat.pattern}")
    if _FINGERPRINT_VALUE_RE.search(content):
        violations.append("private_class:personal_data_fingerprint")
    return violations


def scan_staged_or_file(
    path: str | Path,
    content: str | None = None,
    *,
    allow_legacy_untouched: bool = False,
) -> list[str]:
    """Return privacy violations for a staged or candidate file."""
    norm = _norm_rel(path)
    if allow_legacy_untouched and norm in _LEGACY_PUBLIC_REPORTS:
        return []

    violations = _filename_violations(norm)
    if content is None:
        p = Path(path)
        if p.exists() and p.is_file():
            try:
                content = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                content = ""
        else:
            content = ""
    violations.extend(_content_violations(norm, content))
    return violations
