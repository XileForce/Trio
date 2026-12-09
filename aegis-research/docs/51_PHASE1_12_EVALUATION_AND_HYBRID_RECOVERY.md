# Phase 1.12 — New-Window Evaluation, Hybrid Recovery & Complementarity

**Status:** Completed (Offline Observational Research Only; Public-Safe Summary)  
**Retained Portfolio:** `phase19_baseline_epoch` (unchanged; zero incumbent retraining)  
**Real Trio Complementarity:** `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`

---

## 1. Frozen Evaluation on Newly Supplied Observations
- **Boundary:** Origins strictly after `phase19_baseline_epoch`'s `last_inspected_boundary.last_origin_utc` were isolated as the unseen evaluation window (`new_only`).
- **Models Evaluated (No Retraining):** Persistence baseline, `lgbm_broad`, `lgbm_recent`, `lgbm_parent`, `contextual_lstm` (`lstm_typed_step_v1`), `equal_ensemble` (`0.5/0.5`), and `calibrated_ensemble`.
- **Duration Caveat:** Because the newly supplied export spans under 2 days (`< 14.0` days) of overlapping 5-minute origins, `short_duration_insufficient_for_tight_ci = true` is explicitly flagged; tight statistical confidence claims and `Gate 1C` remain `PROSPECTIVE_VALIDATION_PENDING`. Detailed personal metrics remain local in `data_local/reports/phase112_new_window_private.json`.

## 2. Recovered Hybrid Repair Verification
- Recovered `phase111_hybrid_repair_v1` artifacts (`data_local/models_local/phase111_hybrid_repair/repaired_hybrid.pt`, `.sidecar.json`, and `data_local/reports/phase111_hybrid_repair_private.json`).
- Verified training-only `RobustNormalizationContract` serialization/restoration, `0` non-finite predictions, and explicit masking of ineligible training columns (`27` features masked) without sentinel explosion.
- Evaluated the recovered checkpoint on the exact same post-boundary origins without retraining (`promoted = false`). It remains numerically bounded and inferior to `phase19_baseline_epoch`; `phase19_baseline_epoch` is retained.

## 3. Workload Performance & LSTM Optimization Parity
- **Incremental Ingest (1.61 GB XML -> `processed_v2/`):** `44.01s`.
- **Warm Report-Only Regeneration (real pipeline):** `0.0355s` (`evaluation` only; `0` trains, `0` model inferences).
- **LSTM Optimization Parity:** CPU vs CUDA `_run_loop` (`TypedLSTM`, `seed=42`, 3 epochs) achieved `cpu_best_val = 0.262322`, `gpu_best_val = 0.262322` (`val_diff = 0.0`, `max_weight_diff = 6e-05`, identical epoch count).

## 4. Complementarity Contract Hardening
- Hardened [trio_complementarity.py](file:///C:/Github/Trio/aegis-research/ml_research/phase111/trio_complementarity.py) so `is_real_authorized_archive=True` requires a valid `authorization_manifest` (`study_id`, `consent`, `archive_sha256`), rejects synthetic rows in real archives, enforces non-empty model/software/artifact IDs, enforces interval ordering (`q05 <= point <= q95`), separates `evidence_class`, and quarantines conflicting duplicates.
