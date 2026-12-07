# Implementation Plan — Phase 0: Workspace Bootstrap & Apple Health Audit

## Phase 0: Bootstrap, Locks & Streaming Audit

- [ ] Task: Mechanical Locks, Python 3.12 `.venv`, CUDA PyTorch & Pinned Lockfiles
  - [x] Create `aegis` branch, disable `origin`/`upstream` push, configure `.gitignore` locks, and relocate `apple_health_export/` to `aegis-research/data_local/`
  - [ ] Create `aegis-research/pyproject.toml`, isolated Python 3.12 `.venv`, install dependencies + CUDA PyTorch, save `uv.lock` & `requirements.lock.txt`, and verify `torch.cuda.is_available()`
- [ ] Task: TDD Streaming Apple Health Audit Engine (`iterparse`) & Synthetic Fixture Test Suite
  - [ ] Write failing tests in `aegis-research/tests/test_audit_health_export.py` (Red)
  - [ ] Implement `aegis-research/ml_research/audit_health_export.py` using streaming `lxml.etree.iterparse` (Green)
  - [ ] Verify >80% coverage and clean `ruff` lint
- [ ] Task: Execute Local Streaming Audit on `export.xml` & Generate Phase 0 Gate Deliverables
  - [ ] Run streaming audit on `data_local/apple_health_export/export.xml` -> `docs/00_HEALTH_EXPORT_AUDIT.md`
  - [ ] Generate `docs/00_ENVIRONMENT_CHECK.md`
  - [ ] Verify zero PHI/raw timestamps in all outputs and commit locally
- [ ] Task: Phase Verification & Checkpoint (Gate 0 Stop)
