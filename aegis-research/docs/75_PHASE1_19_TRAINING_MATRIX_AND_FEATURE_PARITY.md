# Phase 1.19 — Historical Training-Matrix Audit & Causal Feature Parity

**Branch:** `aegis`  
**Reviewed Baseline:** `1a668e5d9c99dd31256575e80a709bf88b6dd0d9`  
**Status:** Offline observational research only; production Trio unchanged; `Gate 1C` pending.

## 1. Historical Training-Matrix Defect Investigation (`tabular.mmap`)

An audit of `aegis-research/ml_research/phase19/wave3.py::_tabular_matrix()` and `data_local/cache/phase19_wave3/tabular.mmap` (`(408,210, 125)`) via `aegis-research/ml_research/phase119/audit_matrix.py` established why `172,557` training rows had entirely nonfinite base features:
- `phase18_wave2` materialized `union.npy` (`234,935` rows) by combining stride-6 broad history + stride-1 recent 60d + calibration + holdout, leaving `172,557` non-selected rows in `train_rows` (`243,082` total) unmaterialized (`np.nan` initialized in `_tabular_matrix()`).
- **Exact Partition Materialization Breakdown:**
  - `train_nominal`: `243,082` | `train_materialized`: `70,525` (`100%` have finite values and legitimate partial `NaN`s) | `train_unmaterialized`: `172,557` (`0` finite base features)
  - `val_materialized`: `43,238` (`100%`) | `cal_materialized`: `86,572` (`100%`) | `holdout_materialized`: `77,838` (`100%`)

### Per-Horizon Impact on Prior Research

| Horizon | Nominal Finite-Target Train | Materialized Finite-Target Train | Unmaterialized Consumed in Phase 1.18 | Unmat. w/ `avail_6h == 1` | Unmat. w/ Any Finite Bolus |
|---|---:|---:|---:|---:|---:|
| `30m` | `242,279` | `70,281` | `171,998` (`70.99%`) | `86,540` | `87,343` |
| `60m` | `241,846` | `70,180` | `171,666` (`70.98%`) | `86,355` | `87,158` |
| `120m` | `241,026` | `69,995` | `171,031` (`70.96%`) | `86,010` | `86,813` |
| `240m` | `240,627` | `69,903` | `170,724` (`70.95%`) | `85,793` | `86,596` |

## 2. Prior Experiment Impact Assessment

- **`phase19/wave3.py` (Hybrid):** **Unaffected** — line 203 filtered to `pre[present[pre]]` (materialized rows only).
- **Frozen Phase 1.9 Portfolio (`broad_lgbm`, `recent_lgbm`, `parent_lgbm`, `contextual_lstm`, `raw_ensemble`, `calibrated_ensemble`, dedicated `30m`/`60m` LightGBM):** **Unaffected** and preserved intact.
- **Phases 1.17 & 1.18 (`Arm B`, `Arm C`, `Arm N`):** **Affected / Qualified** — consumed `171,666` unmaterialized `all-NaN` base rows at `60m` (`87,158` with finite bolus context while all 125 base features were `NaN`).

## 3. Verified Materialized Training Population & Cost Assessment

- Reconstructing all `125` features via `build_causal_125_features()` measured `8.524s` per `1,000` rows (`~1,470.9s` / `~24.5` min for `172,557` rows).
- Rather than rebuilding `172,557` rows, Phase 1.19 restricts all matched training (`Arm B`, `Arm C`, `Arm N`) identically to the verified materialized population (`tr_rows_mat <= 70,525`, `va_rows_mat <= 43,238`, `ho_rows_mat <= 77,838`), with ordered origin SHA-256 hashes and `materialized_mask` persisted.

## 4. Historical / Recent 125-Feature Causal Parity Report

Replaced `_build_125_for_recent_560()` with `aegis-research/ml_research/phase119/causal_features_125.py::build_causal_125_features()` reusing `build_feature_matrix`, `mask_unobserved_treatments`, `IndexedSequenceBuilder(..., contract='cgm_only', context_len=288)`, `stack_glucose_features`, `_local_clock`, `_glucose_at`, and `circadian_features`, strictly enforcing `event_utc <= origin_utc` and `available_utc <= origin_utc`.

256-origin stratified parity check against `data_local/processed/` and `tabular.mmap`:

| Feature Family | Columns | Mask Mismatches | Max Abs Diff | Status |
|---|---:|---:|---:|---|
| `base_72` | `72` | `0` | `0.0` | `PASS` |
| `glucose_B_C_D` | `47` | `0` | `0.0` | `PASS` |
| `circadian` | `6` | `0` | `0.0` | `PASS` |
| **Total** | **`125`** | **`0`** | **`0.0`** | **`PASS`** |

Adversarial tests (`aegis-research/tests/test_phase119_training_and_parity.py`, `2 passed`) verify future spikes (`+60s`), delayed availability (`available_utc > origin_utc`), late revisions, and materialization masking.
