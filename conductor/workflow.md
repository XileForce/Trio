# Project Workflow — Project Aegis v3.0

## Guiding Principles
1. **The Plan is the Source of Truth:** All work is tracked in `conductor/tracks/<track_id>/plan.md`.
2. **The Tech Stack is Deliberate:** Changes to the tech stack are documented in `conductor/tech-stack.md` before implementation.
3. **Test-Driven Development:** Write unit tests (Red) before implementing functionality (Green), then refactor.
4. **High Code Coverage:** Target >80% coverage for `aegis-research/ml_research/`.
5. **Strict Local Isolation:** Commit locally on branch `aegis` only. Never push (`origin` and `upstream` push URLs are `DISABLED`). Never stage PHI or `data_local/`.
6. **Hard Stop-Gates:** Stop at Gate 0, Gate 1, and Gate 2 for explicit owner approval.

## Development Commands (Phase 0 & Phase 1)

### Setup
```powershell
cd C:\Github\Trio\aegis-research
uv venv --python 3.12 .venv
uv sync --dev
```

### Testing & Coverage
```powershell
cd C:\Github\Trio\aegis-research
uv run pytest --cov=ml_research --cov-report=term-missing
```

### Linting
```powershell
cd C:\Github\Trio\aegis-research
uv run ruff check ml_research tests
```

## Task & Checkpoint Lifecycle
1. Mark task `[~]` in `plan.md` before starting.
2. Write failing tests first (Red), implement (Green), refactor, and verify coverage.
3. Commit code changes locally on `aegis` with conventional commit messages (`feat(...)`, `test(...)`, `chore(...)`, `docs(...)`).
4. Attach task summary via `git notes add -m "..." <commit_hash>`.
5. Update `plan.md` task to `[x]` with the 7-char commit SHA and commit `plan.md`.
