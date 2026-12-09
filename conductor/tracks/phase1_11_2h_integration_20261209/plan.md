# Execution Plan — Phase 1.11 & 2H

## Wave 1 — Make Research Acceleration Real
- [ ] Audit `phase110/stages.py`, `cli.py`, `tiers.py`, `prediction_cache.py`, and Phase 1.8/1.9 runners.
- [ ] Connect stage graph to real research stage adapters with artifact, schema, origin, dependency, dry-run, and interrupted-recovery validation.
- [ ] Integrate strict `PredictionCache` with row-count, origin-order, quantile-order, missingness, and atomic bundle integrity checks.
- [ ] Benchmark real research workloads (report-only, metric-only, single-challenger, recovery, warm incumbent, acceptance) and optimize LSTM execution without changing optimizer semantics/precision.

## Wave 2 — Evidence and Artifact Integrity
- [ ] Harden prospective provenance per target cell in `phase19/future_eval.py` and `phase110/archive_contract.py` + adversarial tests.
- [ ] Enforce sealed epoch tree and weight/calibrator/contract verification in `evaluate_frozen()` + tests.

## Wave 3 — Robust Model Input Intelligence
- [ ] Implement generalized training-only normalization contract (`phase110/normalized.py` or dedicated versioned module) + tests.
- [ ] Implement corrected workout semantics contract + tests for stale, missing, overlapping, retrospective, and future-leaking workouts.
- [ ] Pre-register and run ONE focused hybrid repair experiment against original LSTM, enhanced LightGBM, frozen 0.5/0.5 ensemble, and original invalidated hybrid.

## Wave 4 — Trio Complementarity Research
- [ ] Implement comparative forecast contract for Aegis vs separate Trio native scenarios (`IOB`, `COB`, `UAM`, `ZT`).
- [ ] Implement complementarity metrics and incremental predictive value protocol.
- [ ] Create deterministic synthetic complementarity demonstrations and report `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED` if no authorized native archive exists.

## Wave 5 — Phase 2H Native Validation
- [ ] Verify `aegis-observational` Swift tests (WSL2 Ubuntu) and check isolated ONNX/export validation status; preserve context-288 `lstm_typed_step_v1` contract.

## Wave 6 — Acceptance & Deliverables
- [ ] Run ruff, full pytest, Swift suite, Gate 1A, privacy, causality, and isolation checks.
- [ ] Produce deliverables `47_...` onward, mark track complete, commit logical milestones on `aegis`, and STOP.
