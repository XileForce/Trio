# Implementation Plan — Phase 0: Workspace Bootstrap & Apple Health Audit

## Phase 0: Bootstrap, Locks & Streaming Audit

- [x] Task: Mechanical Locks, Python 3.12 `.venv`, CUDA PyTorch & Pinned Lockfiles
  - [x] Create `aegis` branch, disable `origin`/`upstream` push, configure `.gitignore` locks, and relocate `apple_health_export/` to `aegis-research/data_local/`
  - [x] Create `aegis-research/pyproject.toml`, isolated Python 3.12 `.venv`, install dependencies + CUDA PyTorch, save `uv.lock` & `requirements.lock.txt`, and verify `torch.cuda.is_available()`
- [x] Task: TDD Streaming Apple Health Audit Engine (`iterparse`) & Synthetic Fixture Test Suite
  - [x] Write failing tests in `aegis-research/tests/test_audit_health_export.py` (Red)
  - [x] Implement `aegis-research/ml_research/audit_health_export.py` using streaming `lxml.etree.iterparse` (Green)
  - [x] Verify >80% coverage (90%) and clean `ruff` lint
- [x] Task: Execute Local Streaming Audit on `export.xml` & Generate Phase 0 Gate Deliverables
  - [x] Run streaming audit on `data_local/apple_health_export/export.xml` -> `docs/00_HEALTH_EXPORT_AUDIT.md`
  - [x] Generate `docs/00_ENVIRONMENT_CHECK.md`
  - [x] Verify zero PHI/raw timestamps in all outputs and commit locally
- [x] Task: Phase Verification & Checkpoint (Gate 0 Stop)
