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
