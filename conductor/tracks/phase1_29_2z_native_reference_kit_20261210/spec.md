# Specification — Phase 1.29 & 2Z: Frozen Model Compatibility and Native Reference Kit

## Objective
Resolve the private structural metadata blockers identified during Phase 1.28 by inspecting the actual frozen forecasting artifacts locally on the Windows work PC and producing a sanitized, allowlisted structural specification and deterministic synthetic reference kit (`aegis-research/native_reference_kit/phase129_v1/`) consumable from a clean Git checkout without private weights, fitted parameters, or health records.

## Scope & Boundaries
- Preserve all frozen models, sealed epochs, research candidates, evaluation registries, and historical predictions.
- No new training, recalibration, model promotion, historical ML benchmarks, Swift/macOS execution, or production Trio edits.
- Keep private: raw health records, individual forecasts, private timestamps, model weights, tree thresholds/leaf values, fitted Ridge/normalization/calibration/Method C coefficients.
