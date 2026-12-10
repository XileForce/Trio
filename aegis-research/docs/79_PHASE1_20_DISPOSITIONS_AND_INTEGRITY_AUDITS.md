# Phase 1.20 — Reconciled Dispositions & Integrity Audits

**Branch:** `aegis`  
**Reviewed Baseline:** `cf4fe3ff05c3a1657b3dcbe7c70e88295e06189a`  
**Status:** Offline research freeze; zero new glucose or reliability training; production Trio unchanged.

## 1. Reconciled Bolus-Context Decision Rule (`phase119_arm_c_v1`)

Phase 1.19 reported at the primary `60m` historical holdout endpoint (`n=77,178`):
- `Arm B` MAE: `22.0582` | `Arm C` MAE: `21.8547` | `Arm N` (negative control) MAE: `22.0564`
- Paired `C - B`: `-0.2035 mg/dL` | 6h-block CI: `[-0.2657, -0.1480]` | 12h CI: `[-0.2656, -0.1502]` | 24h CI: `[-0.2746, -0.1449]`

**Rule reconciliation:**
- Under the **Phase 1.17 decision rule** (point-estimate improvement `>= 0.15 mg/dL`, CI excluding zero, and performance exceeding `Arm N`), `Arm C` satisfies the criteria on historical holdout.
- Under the stricter **Phase 1.19 decision rule** (entire 6h-block CI exceeding `-0.15 mg/dL`), the upper bound (`-0.1480`) does not clear `-0.15 mg/dL`.
- Both interpretations are preserved without retrospective selection:
  - *Historical predictive association:* positive exploratory evidence (`-0.2035 mg/dL`).
  - *Strict minimum-effect criterion:* not established (`-0.1480 > -0.15`).
  - *Recent Trio transfer:* insufficient / mixed (`60m`: `22.7423` vs `21.9807`, `9` blocks, `[-1.3920, -0.0280]`; `30m` degraded `+0.2806 [+0.0633, +0.5187]`).
  - *Operational adoption:* **not authorized**.
- **Reconciled disposition:** `EXPLORATORY_SIGNAL_RETAINED_FOR_INDEPENDENT_EVALUATION` (`phase119_arm_c_v1` preserved; no further bolus training or hybrid retraining).

## 2. Prepared, Model, Prediction & Source Cache Integrity

- **Prepared cache (`run_phase119.py::_load_prepared()`):** now verifies every stored array (`x_b_560`, `bol_0`, `bol_300`, `bol_560`, `mat_mask`) against `prepare_manifest.json`, plus `v2_cgm_sha256`, `bolus_unified_v4_sha256`, `selected_contract_sha256`, `feature_builder_version`, `v4_impl_version`, and `dependency_versions`.
- **Model cache (`_save_or_load_arm_model_v2()`):** extended strict binding to include `training_params` (`objective`, `n_estimators`, `learning_rate`, `num_leaves`, `min_child_samples`, `subsample`, `subsample_freq`, `colsample_bytree`, `random_state`, `early_stopping_rounds: 50`) and `runner_version` (`allow_legacy_v1_metadata=False` by default; existing `phase119_arm_{b,c,n}_v1` models preserved without refitting).
- **Prediction cache (`_load_verified_pred()`):** verifies `expected_model_sha`, `expected_horizon`, `expected_split`, `expected_n_rows`, `origins_sha256`, array shape, and `pred_sha256`.
- **Source cache (`glooko_v4_causal.py::regenerate_verified_glooko_cache_v4()`):** parses immutable source into a clean `_fresh_parse` staging directory and verifies `archive_sha256` and all 5 canonical parquet files before atomic publication.

## 3. Retained Reference Provenance Audit (`phase120/audits.py`)

- Verified SHA-256 checksums and shapes for `broad_lgbm_holdout.npy`, `recent_lgbm_holdout.npy`, `phase17_lightgbm_holdout.npy`, `phase17_lstm_holdout.npy`, `equal_weight_baseline.npz` (`raw_ensemble + offsets`, no point-forecast floor distortion), and all `recent_trio_560` prediction-cache manifests (`broad`, `recent`, `parent`, `lstm`, `ensemble`, `short_30m`, `short_60m`).
- Verified `C1_NEAR_RT_30m_LightGBM` and `C1_NEAR_RT_60m_LightGBM` (`44` features, `64` holdout origins) native `build_feature_matrix` parity vs `tabular.mmap`: **`mask_mismatches = 0`**, **`max_abs_diff = 0.000195 <= 1e-3`**.

## 4. Glooko v4 Coverage-Assumption Clarification

- Glooko master source spans `1,466` CGM calendar days and `923` insulin calendar days, leaving **`548` CGM-only days without insulin records**: **`421`** fall inside V4 `coverage_intervals_utc` and **`127`** fall outside.
- V4 coverage intervals are explicitly classified as **retrospective source-coverage assumptions**, not verified contemporaneous insulin availability. `obs_bolus_u_* == 0` with `avail == 1` indicates no recorded bolus under assumed coverage, not verified zero physiological insulin. `Arm C` evidence is conditional on these assumptions.

## 5. Corrected Reliability Fitting Cohort Audit (`cal_rows[sel]`)

- Fixed Phase 1.19's `train_rows[:43238]` bug in `phase120/audits.py::audit_reliability_cohort_v2()` by recovering the actual Method C/D fitting split `prep.cohort.calibration_rows[sel]` (`n_fit_rows = 43,238`, `n_cal_rows = 43,286`, matching `phase117` `n_fit_origins = 43,238`).
- Recomputed 19-channel availability (`cal_rows[sel]` vs `recent_trio_560`):
  - `all_19_finite_frac`: `0.8351` (`fit_cal_sel`) vs `0.8478` (`recent_560`)
  - `value_channels_only_finite_frac`: `0.7390` (`fit_cal_sel`) vs `0.7590` (`recent_560`)
  - `explicit_observed_mask_positive_frac` (`*_observed > 0`): **`0.6944`** (`fit_cal_sel`) vs **`0.7303`** (`recent_560`)
- Confirmed `reliability_method_c_v2` (`FROZEN_RESEARCH_CANDIDATE`) depends strictly on `parent_lgbm` and `contextual_lstm` and is never applied to `Arm B` or `Arm C`.
