# Phase 1.10 and Phase 2G blocker register

Limits that remain after acceptance. None of these rows promotes a challenger, retrains `phase19_baseline_epoch`, or changes the champion. The champion stays `RETAINED`. A skipped or unrun check is not a pass.

| ID | Item | Status | What remains |
| --- | --- | --- | --- |
| B1 | Swift on the acceptance host | Not run | This Windows host has no `swift` executable. The suite was not started. Linux Swift `PASSED` is a Phase 2G host result and is kept separate |
| B2 | macOS | `UNAVAILABLE` | `scripts/validate_macos_native.sh` was not run. This host is not a Mac |
| B3 | Core ML | `NATIVE_VALIDATION_REQUIRED` | `coremltools` is absent. `predict` was not called |
| B4 | iOS simulator | `UNAVAILABLE` | No simulator SDK on this host |
| B5 | Physical device | `NOT_PERFORMED` | No phone install, collection, or observer |
| B6 | ONNX | `NOT_MEASURED` | Five pytest skips. Conversion packages are not installed. The skip text says each one is not a pass |
| B7 | Gate 1C | `PROSPECTIVE_VALIDATION_PENDING` | No eligible personal future archive was scored. `gate_1c_pass` is false on every shared case |
| B8 | Phone export | `NOT_PERFORMED` | The contract refuses phone collection |
| B9 | Treatment | `PROHIBITED` | No dosing, pump, alert, or therapy path was added |
| B10 | Production merge | Not done | `aegis` is not merged into `main` |
| B11 | Hybrid scale | Open defect | `engineering_defect` / `collapsed_sentinel_scale`. Invalidated hybrid caches, hybrid-member ensembles, and hybrid-member calibrators. No corrected scale was trained, so no repaired hybrid error is claimed |
| B12 | Workout flag | Definition stands | True on 77,838 / 77,838 holdout origins while elapsed is missing. The flag means minutes-since is finite. Incumbent inputs were not changed. Frozen scores stay |
| B13 | Legacy prediction arrays | Unverified as phase110 hits | Checksums match and published path MAEs reproduce. They are not phase110 content-addressed hits |
| B14 | Short-horizon paired line | Correction stands | Published 8.9155 remains the unequal-path subtraction. Matched skill is doc 42 |
| B15 | Warm historical rescore | Not repeated | Rescoring the frozen epoch would repeat a prediction this phase does not redo |
| B16 | LSTM training speed | 1.055× on the fixture | Below the 2× target. Batch, learning rate, seed, loss, and early stopping stayed the same |
| B17 | Bootstrap speed | 1.22× on the fixture | Below the 2× target. Elapsed-time blocks, counts, and seeds stayed the same |

Native rows B1–B5 are separate statuses. A pass on one row does not close another.
