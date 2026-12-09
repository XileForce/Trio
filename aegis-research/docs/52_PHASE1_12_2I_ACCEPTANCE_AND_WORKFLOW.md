# Phase 1.12 & 2I — Acceptance, Swift Fix & Future Export Workflow

**Status:** Phase 1.12 & 2I Complete  
**Production Trio Isolation:** Verified (`0` changes to `Trio/`, `LoopKit/`, `TrioTests/`, `.github/`)

---

## 1. Swift `IsolationTests` Investigation & Resolution
- **Root Cause:** In [IsolationTests.swift](file:///C:/Github/Trio/aegis-observational/Tests/AegisObservationalTests/IsolationTests.swift), `text.split(separator: "\n")` followed by `.trimmingCharacters(in: .whitespaces)` failed on Windows CRLF (`\r\n`) checkouts because `\r\n` is treated as a single grapheme cluster in Swift `String.split`, leaving trailing `\r` on `import` module names (23 assertions across `Sources/`).
- **Fix:** Replaced `text.split(separator: "\n")` with `text.components(separatedBy: .newlines)` without loosening any import allowlist or banned-token check.
- **Verification:** `swift test` in WSL2 Ubuntu (`aegis-observational`) passed **85/85 tests, 0 failures**.

## 2. Platform & Acceptance Matrix

| Check / Platform | Status | Notes |
| --- | --- | --- |
| Ruff (`aegis-research`) | PASS | `All checks passed!` |
| Python regression suite (`pytest`) | PASS (387 passed, 5 skipped, 4m10s) | 5 skips for optional export/ONNX packages on Windows |
| Fresh Gate 1A (`execute_gate1a`) | PASS | `overall_status: PASS` |
| Linux Swift (`aegis-observational`) | PASS (85/85, 0 failures) | WSL2 Ubuntu after CRLF fix |
| ONNX / Core ML / macOS / iOS Sim / Device | Host-gated / NOT_PERFORMED | Optional export stack isolated in `requirements-export.txt`; no macOS host; phone install prohibited |

## 3. Documented Workflow for Future Apple Health Exports
```bash
# 1. Dry-run reconciliation
uv run python -m ml_research.phase112.cli ingest --xml <new_export.xml> --out data_local/processed_next --prev-processed data_local/processed_v2 --prev-xml <prev_export.xml> --dry-run

# 2. Stream-ingest & reconcile into a new immutable snapshot
uv run python -m ml_research.phase112.cli ingest --xml <new_export.xml> --out data_local/processed_next --prev-processed data_local/processed_v2 --prev-xml <prev_export.xml>

# 3. Evaluate frozen phase19_baseline_epoch on new origins (no retraining)
uv run python -m ml_research.phase112.cli evaluate-frozen --root data_local/eval_next --processed data_local/processed_next --epoch models_local/phase19_baseline_epoch
```

## 4. Final Expected Statuses
- Updated Apple Health export: `PROCESSED` (`data_local/processed_v2/`)
- Existing champion (`phase19_baseline_epoch`): `RETAINED`; Incumbent retraining: `NONE`
- New-window evaluation: `COMPLETED` (`< 14d` duration caveat noted)
- Hybrid repair: `VERIFIED_RESEARCH_EVIDENCE` (not promoted)
- Gate 1A: `PASS` | Gate 1C: `PROSPECTIVE_VALIDATION_PENDING` | Rare-event adoption: `INSUFFICIENT_EVIDENCE`
- Real Trio complementarity: `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`
- Treatment: `PROHIBITED` | Phone installation: `NOT_PERFORMED`
