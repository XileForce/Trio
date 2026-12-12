# Phase 1.35 — Independent Safety Review & Apple Hardware Requirements

**Phase:** 1.35 & 2AF (`aegis` branch, baseline `525c1b1581687532c25e9397aeed68c7ed1f7af2`)  
**Document Role:** Requirements-only checklist for independent safety review and disconnected Apple hardware research. **No independent safety review has occurred. No deployment, signing, or treatment thresholds are specified.**

## 1. Independent Safety-Review Checklist (Section 10)

An independent reviewer must evaluate the following unresolved questions before any observational or in-Trio integration is authorized:

1. **Forecasting Validity:** Do out-of-sample prospective errors remain superior to Trio native/statistical baselines across 30m–240m horizons without post-hoc tuning?
2. **Missing & Delayed Observations:** How do HealthKit write delays, sensor warmups, and missing wearable streams affect abstention rates and error tails?
3. **Distribution Shift:** How do model errors behave across controller/pump changes, infusion-site age, exercise, alcohol, illness, and seasonal shifts?
4. **Model Disagreement:** When `parent_lgbm` and `contextual_lstm` diverge sharply, is Method C disagreement calibration reliable or should Aegis abstain?
5. **Uncertainty Calibration:** Do frozen symmetric `floor` pads and Method C conformal intervals maintain nominal coverage on prospective unseen windows?
6. **Research vs. Treatment Isolation:** Are observational ML outputs mechanically incapable of influencing Trio dosing, `oref`, pump commands, or therapy settings?
7. **Failure Containment:** Does any model load failure, Core ML error, corrupted archive, or nonfinite prediction fail closed cleanly without impacting Trio stability?
8. **Artifact Provenance:** Are personalized artifacts bound to immutable SHA-256 receipts, graph roles, dependency identities, and exact feature ordering?
9. **Research Data Privacy:** Are raw HealthKit records, personalized weights, and per-origin forecasts excluded from Git, logs, and unauthorized external services?
10. **Archive Completeness:** How will missing unsealed active generations (beyond `SegmentInventory`) be detected across app restarts or storage pressure?
11. **Independent Prospective Evaluation:** Has a pre-registered, unseen prospective cohort (`Gate 1C`) matured sufficiently to judge real-world observational performance?

## 2. Disconnected Apple Hardware & iPhone Duo Requirements (Section 11)

Because neither Xcode 26.6 nor Xcode 27.0 RC includes an iPhone Duo simulator profile, future hardware validation must use **dedicated disconnected research hardware** (never the owner's active treatment phone) with synthetic fixtures first:

- **Compute-Unit & Accelerator Attribution:** Benchmark CPU-only (`.cpuOnly`) as the FP32 reference baseline, then compare CPU + Neural Engine (`.cpuAndNeuralEngine`), CPU + GPU (`.cpuAndGPU`), and `.all` — verifying actual accelerator attribution via Instruments / Core ML profiling rather than assuming `.cpuAndNeuralEngine` used ANE.
- **Numerical Precision:** Preserve FP32 as the reference parity baseline (`<= 1e-5` / existing tolerances); keep FP16 strictly comparison-only.
- **System Constraints:** Measure warm/cold latency, peak RSS / memory pressure, energy impact, thermal throttling, `FileProtectionType.complete` behavior under locked-device state, iOS background execution time limits, and long-duration segmented archive reconstruction RSS (`> 8,064` generations).
- **iPhone Duo Adaptive UI:** Validate layout, readability, and state isolation across both cover (folded) and inner (unfolded) display geometries within Trio's research/observational boundary.

## 3. Phase 1.36 update — hardware and Neural Engine validation requirements

Requirements only. No deployment package, signing configuration or physical-device
installation exists. Never use the owner's active treatment device.

| Requirement | What must be measured | Phase 1.36 macOS/simulator evidence |
|---|---|---|
| CPU-only numerical reference | FP32 `.cpuOnly` outputs vs independent Python references (limit 0.001); FP16 comparison-only (limit 0.05) | Reference loader asserted `.cpuOnly`; `SyntheticComputeUnitComparison` reports per-policy differences |
| Accelerator attribution | Which compute device actually ran each layer, via Xcode Instruments (Core ML template) and the Core ML performance report on physical hardware | `ACCELERATOR_EXECUTION_NOT_MEASURED`; a requested policy is not proof of execution |
| Energy | Energy impact at representative synthetic workloads (single origin, batched origins, archive reconstruction) | NOT_MEASURED |
| Cold initialization and warm inference | Release build, per stage, on physical hardware | macOS only: 606 ms cold, 4.43 / 4.63 ms warm median / p95 (Phase 1.34) |
| Peak process memory | Fresh-process peak RSS and memory-pressure behavior | macOS only: 242 MB fresh-process peak at 8,064 generations (Phase 1.34A) |
| Thermal behavior | Sustained synthetic workload thermal state and throttling | NOT_MEASURED |
| Locked-device storage protection | `FileProtectionType.complete` read/write while locked | Simulator cannot report protection state |
| Background execution constraints | Background task time limits, suspension during publication or sealing | NOT_MEASURED |
| Long-duration archive reconstruction | Cold reconstruction time and RSS beyond 8,064 generations on device storage | macOS only |
| Duo-specific display behavior | Folded and unfolded layouts, transitions, safe areas, size classes, state preservation | See Phase 1.36 acceptance report |
