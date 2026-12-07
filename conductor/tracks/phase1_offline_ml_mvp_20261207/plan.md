# Implementation Plan — Phase 1: Offline Python ML Proof-of-Value

## Phase 1: Offline Python ML MVP

- [x] Task: Patch Phase 0 `HKInsulinDeliveryReason` Key & Initialize Phase 1 Track
- [x] Task: Configuration & Synthetic Apple Health Generator (`config.py`, `synthetic.py`)
- [x] Task: TDD Streaming XML-to-Parquet Ingestion (`ingest.py`, `tests/test_ingest.py`)
- [x] Task: PK/PD Baseline, Bi-Temporal Causal Features & Leakage Gate (`pkpd.py`, `features.py`, `tests/test_causal_leakage.py`)
- [x] Task: Targets, Models, GPU CausalTCN, Conformal UQ & Abstention (`targets.py`, `models.py`, `sequence_models.py`, `calibration.py`)
- [x] Task: Evaluation Suite, Manifests, CLI & Synthetic End-to-End Gate (`evaluation.py`, `manifest.py`, `cli.py`, `tests/test_end_to_end_synthetic.py`)
- [x] Task: Execute Personal Dual-Cohort Benchmark on RTX 4060 & Generate `01_BASELINE_AND_ML_BENCHMARK.md`
- [x] Task: Phase Verification & Checkpoint (Gate 1 Stop)
