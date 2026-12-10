# Phase 1.20A & 2QA — Independent Evaluation Completion

**Branch:** `aegis`  
**Reviewed Baseline:** `4b292b0681b49186aafc7bf26cbfbf0838c30b44`  
**Status:** Complete (offline frozen research evaluator ready; zero new training)

## 1. Immutable Freeze Verification (`phase120/freeze_and_registry.py`)

- Separated one-time `create_research_freeze_manifest(overwrite=False)` from read-only `load_research_freeze_manifest()` and `verify_research_freeze()`.
- Bound **`41`** artifact files (`freeze_version = phase120a_research_freeze_v2`, `freeze_receipt_sha256 = 94afb3a35848ae8c92d1bd5972509ae3330697245d7c27e9457f3f8636429ec4`, `evaluation_protocol_id = phase120a_eval_protocol_v1`):
  - Dedicated `30m`/`60m` `.bundle.json` + `.manifest_v2.json`
  - `phase19_baseline_epoch` (`freeze_manifest.json`, `parent_blend_weights.npy`, `broad_full_s6/graph.json`, `recent_60d_s1/graph.json`, `lstm/model.pt`, `lstm/model.sidecar.json`, `normalization.json`, `calibration.json`, `equal_weight_baseline.npz`)
  - `phase119_arm_{b,c,n}_v1` (`model.txt` + `metadata.json` across `30m..240m`)
  - `reliability_method_c_v2` (`manifest.json` + `reliability_method_c.json`)
  - Shared `selected_contract.json`, `circadian_baseline.npz`, preprocessing versions, and dependency versions.
- `audits.py` explicitly distinguishes `VERIFIED_AGAINST_ORIGINAL_PROVENANCE`, `VERIFIED_AGAINST_FROZEN_IDENTITY`, `CURRENT_FINGERPRINT_RECORDED`, and `PROVENANCE_UNAVAILABLE`.

## 2. Complete Evaluator Candidate Coverage (`phase120/new_export_eval.py`)

`run_new_export_evaluation()` computes shared representations once (`x_72`, `win_288`, `x_125`) and assigns explicit per-candidate statuses:
- `broad_lgbm`, `recent_lgbm`, `parent_lgbm` (48-step), `contextual_lstm` (48-step), `raw_ensemble`, `calibrated_ensemble` (`EVALUATED`)
- `dedicated_short_lgbm` (`30m`/`60m`, `EVALUATED`)
- `Arm_B_direct` (`30m`/`60m`/`120m`/`240m`, `EVALUATED`)
- `Arm_C_glooko_v4`: checks explicit Glooko v4 bolus-coverage contract; marks `UNAVAILABLE_REQUIRED_CONTEXT` when absent (zero assumed insulin coverage)
- `Method_C_uncertainty`: evaluated strictly on `parent_lgbm` + `contextual_lstm` against frozen `equal_weight_baseline.npz` intervals (`EVALUATED`).

## 3. Snapshot, Origin & 48-Step Target Eligibility

- Accepts `--snapshot-dir <path>` or `--export-xml <path>` (invoking `incremental_ingest_export` into a new versioned snapshot without mutating earlier snapshots).
- Selects 5-minute origins via `candidate_origins(..., context_length=288, horizon=48, stride=1)` strictly after `min_independent_origin_utc` (`1796858100`).
- Builds all **48** five-minute targets (`5m..240m`) via `trajectory_targets(..., horizon=48)`, reporting separate `n_complete_48step_trajectories` and `n_partial_trajectories`.

## 4. Persistent Evaluation-History Registry & Evidence Classification

- `EvaluationHistoryRegistry` reconciles with `evaluation_history_registry.json` (`phase113_eval_history_v1`), persists `evaluations` atomically via `record_completed_evaluation()`, advances `last_inspected_origin_utc` / `last_inspected_outcome_utc`, and blocks duplicate independent re-evaluation (explicit `--reproduce` tags `reproduced_previously_inspected`).
- Enforces separate maturity thresholds: `>= 14` days & `>= 20` 6h blocks for preliminary retrospective replay vs `>= 28` days & `>= 50` non-overlapping 6h blocks for prospective `Gate 1C`.
- Truthful `--mode check` distinguishes `READY_AWAITING_NEW_OBSERVATIONS`, `NEW_OBSERVATIONS_INSUFFICIENT_DURATION`, `ELIGIBLE_RETROSPECTIVE_EVALUATION_AVAILABLE`, and `BLOCKED_BY_ARTIFACT_PROVENANCE` (`fits=0, inference_calls=0, runtime_sec=1.441s`).

## 5. Reproducible Evaluation Commands

```bash
# 1. Verify immutable freeze & check for new post-boundary observations (0 inference)
uv run --directory aegis-research python -m ml_research.phase120.new_export_eval --mode check

# 2. Evaluate a newly supplied processed snapshot (0 fits, 0 recalibrations)
uv run --directory aegis-research python -m ml_research.phase120.new_export_eval --mode evaluate --snapshot-dir <path>

# 3. Or incrementally ingest a new export.xml and evaluate
uv run --directory aegis-research python -m ml_research.phase120.new_export_eval --mode evaluate --export-xml <path>
```

## 6. Runtime & Acceptance Matrix

| Check | Result | Notes |
|---|---|---|
| `uv run --project aegis-research ruff check aegis-research` | `All checks passed!` | Zero lint errors |
| `uv run --project aegis-research pytest -q aegis-research/tests` | `426` passed, `5` skipped, `0` failed (`431` total, `2m23s`) | Includes `4` new Phase 1.20A E2E tests (`test_phase120a_eval_completion.py`); `5` pre-existing optional/host-gated skips |
| `aegis-observational` `swift test` (WSL2) | `85` executed, `0` failures | Linux host; HealthKit/Apple UI branches remain macOS/iOS host-gated |
| `aegis-telemetry` `swift test` (WSL2) | `3` executed, `0` failures | Linux host; HealthKit runtime host-gated |
| `ml_research.phase16.gate1a.execute_gate1a()` | `overall_status = PASS` | All 6 domains `PASS` |
| `git diff main --name-only -- Trio/ LoopKit/ TrioTests/ .github/` | Empty (`0` files) | Production Trio & CI untouched |
| `new_export_eval --mode check` | `READY_AWAITING_NEW_OBSERVATIONS` | `freeze_verified=true`, `fits=0`, `recalibrations=0`, `inference_calls=0`, `1.441s` |

## 7. Final Statuses & Unresolved Blockers

- **Existing champion:** `RETAINED` | **Research candidates:** `FROZEN`
- **New training / recalibration / promotion / production changes:** `NONE`
- **New-export evaluator:** `READY_AWAITING_NEW_OBSERVATIONS`
- **Gate 1A:** `PASS` | **Gate 1C:** `PROSPECTIVE_VALIDATION_PENDING`
- **Native Trio complementarity:** `NOT_MEASURED` (`REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`)
- **Treatment:** `PROHIBITED`
