# Phase 1.11 — Prospective Provenance, Robust Inputs & Trio Complementarity

**Status:** Completed (Offline Research Only; Public-Safe Summary)  
**Retained Portfolio:** `phase19_baseline_epoch` (unchanged; `Gate 1C` pending)  
**Real Native Archive Status:** `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`

---

## 1. Wave 2 — Per-Cell Prospective Provenance & Sealed Epoch Integrity
- **Module:** [future_eval.py](file:///C:/Github/Trio/aegis-research/ml_research/phase19/future_eval.py)
- **Per-Target Cell Eligibility:** `_future_class()`, `_cell_maturity_instants()`, and `_matured_outcome()` enforce per-horizon prospective eligibility when per-target `outcome_available_utc` / `outcome_matured_utc` lists are provided. Any target cell whose target timestamp or availability timestamp is `<= max(forecast_generated_utc, recording_utc)` is masked out of prospective scoring rather than crediting the whole record. Records with inconsistent target/outcome lengths, maturity preceding target time, or generation before origin are classified `unverifiable`.
- **Sealed Artifact Tree Verification:** `evaluate_frozen()` now verifies `manifest["files"]` via `hash_tree(root)` (excluding `freeze_manifest.json`) before scoring any archive, failing closed (`FutureEvalError`) if weights or sealed artifacts are modified under an existing `epoch_id`.

## 2. Wave 3 — Generalized Normalization & Workout Semantics Contracts
- **Modules:** [robust_inputs.py](file:///C:/Github/Trio/aegis-research/ml_research/phase111/robust_inputs.py), [hybrid_repair.py](file:///C:/Github/Trio/aegis-research/ml_research/phase111/hybrid_repair.py)
- **`RobustNormalizationContract` (`phase111_robust_norm_v1`):**
  - Fits strictly on training data.
  - Masks non-finite values and configured absence sentinels (`999.0`, `-1.0`, `9999.0` on `mins_since_*` / `hours_since_*`) before computing statistics.
  - Marks all-missing training columns `eligible=False` so unseen holdout values remain masked (`0.0` value, `0.0` mask).
  - Clips standardized values (including constant-column shifts) to `[-clip_z, clip_z]` (`clip_z=8.0`), preventing sentinel scale collapse.
  - Frozen incumbent preprocessing (`phase18`/`phase19`) remains untouched.
- **`WorkoutSemanticsContract` (`phase111_workout_semantics_v1`):**
  - Explicitly separates `workout_history_available`, `workout_history_missing`, `workout_active_causal` (`available_utc <= t` and `start_utc <= t < end_utc`), `mins_since_last_workout` (`NaN` if absent or stale `> 7d`), and `recent_exercise_duration_min` (with interval merging to prevent overlap double-counting and strict exclusion of retrospectively entered records).
- **Focused Hybrid Repair Experiment:**
  - Single pre-registered `HybridLSTM` repair (`phase111_hybrid_repair_v1`) trained and evaluated locally under `data_local/models_local/phase111_hybrid_repair/` and `data_local/reports/phase111_hybrid_repair_private.json` (gitignored). Not promoted; `phase19_baseline_epoch` retained.

## 3. Wave 4 — Trio Complementarity Contract & Synthetic Demonstrations
- **Module:** [trio_complementarity.py](file:///C:/Github/Trio/aegis-research/ml_research/phase111/trio_complementarity.py)
- **Strict Scenario Separation:** `IOB`, `COB`, `UAM`, and `ZT` are evaluated separately (`scenarios_averaged = False`). `ZT` is explicitly labeled `conditional_zero_temp_scenario_descriptive_only`.
- **Metrics:** Matched shared-origin/cell MAE, RMSE, bias, per-horizon MAE, error correlation, disagreement distribution, turning-point MAE, tail-error overlap, outcome-defined exploratory large-native-error subgroup (`outcome_defined_exploratory = True`), missingness/abstention rates, and 6h elapsed-time block-bootstrap 95% CIs.
- **Incremental Predictive Value Protocol:**
  - *Reference:* Matched Trio native scenario curves (`IOB`, `COB`, `UAM`, `ZT` evaluated separately) on shared UTC-aligned 5-minute origins.
  - *Eligibility:* Both Aegis (`not abstain`) and native scenario (`native_available`) valid at matched target timestamps with `origin_utc <= forecast_generated_utc <= forecast_available_utc` and matured outcomes.
  - *Uncertainty & Dependence:* 6h elapsed-time block bootstrap CIs; no IID assumptions; exploratory outcome-defined subgroups separated from prediction-time knowable regimes.
  - *Stopping & Safety:* Observational only; no treatment decision rules or insulin modifications; stop promotion if matched-cell paired CI includes zero or missingness/provenance degrades.
- **Synthetic Suite:** Deterministic suite verifies all 8 edge/complementarity cases (`IOB` independent gain, `COB` correlated error, `UAM` native superior, `ZT` abstention & unavailability, horizon mismatch, timestamp disagreement exclusion, invalid provenance exclusion). Real archive status: `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`.
