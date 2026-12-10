# Phase 1.25 / 2V — integrated synthetic native application

The standalone Aegis app built, installed and ran on an **iPhone 17 simulator (iOS 26.5)**. Swift executed both Core ML representations, combined FP32 and representative tree predictions, calculated synthetic Method C intervals and exported an independently verified v2 research archive. This is fixture evidence, not a personalized or clinical forecasting implementation.

- Baseline: `06e1288a45483d5f0c8d94f6aa00fbe24e0f4774`. Simulator source: `a40240316628bb500d5202bc315353aaf34cb830` (clean). Run: `phase125-final.VKoirqRe`. The final macOS observational test included the narrowly scoped isolation-test correction at `40db1d57f58d44509ccc86d2186f1f39c7f5ca8d`; no app source changed in that correction.
- Reused [Phase 1.24 environment and dependency versions](PHASE124_NATIVE_MACOS_ENVIRONMENT.md): Xcode 26.6 (17F113), Apple Swift 6.3.3, simulator SDK iOS 26.5, Apple-virtualized ARM64 macOS and the existing external Python 3.12 venv. [Phase 1.24 acceptance](PHASE124_NATIVE_ACCEPTANCE.md) and measured artifacts remain distinct and unchanged.
- [Simulator measurements and archive digests](phase125-native-evidence/integrated-verification.json) · [log excerpts](phase125-native-evidence/validation-log-excerpts.txt) · [local and disconnected checklists](PHASE125_LOCAL_AND_DISCONNECTED_CHECKLIST.md).

## Native capability inventory

| Before Phase 1.25 | Reused or added for the integrated run |
|---|---|
| `CompiledLightweightModel` supported representative lightweight trees; the CLI harness executed all three models with horizon-specific feature rows and checked archive parity. | The app calls the same compiled-tree API and checks every member’s calibrated point and bounds, and the weighted tree aggregate, against the existing fixture. |
| `NativeContextualFeatures` provides a 13-feature retrospective trajectory interface; the context-288 contract and synthetic Core ML packages had already been measured via Python `MLModel.predict`. No prior Swift Core ML runtime call was found in the isolated packages. | The new Swift adapter verifies package manifests and byte digests, compiles/loads with `MLModelConfiguration.computeUnits = .cpuOnly`, validates all five packed input tensors against Phase 1.24 and checks all 144 outputs per case and precision. |
| `SyntheticMethodCReliability` implemented verified synthetic disagreement-based uncertainty; Phase 1.24 supplied a mock contextual output to this helper. | The app supplies actual Swift FP32 outputs and tree predictions to the same helper, and checks all intervals against an independently calculated reference. |
| `ResearchStore` stores versioned observational records, with protected iOS writes; the CLI harness already wrote raw JSONL `aegis_shadow_archive_v2`. | Standalone v2 export follows the existing checksum and protection contracts; it writes and reads back a staged snapshot, then atomically renames it to a new generation. It does not open the observational V1 record store or change its schema. Existing Python independently verifies the app’s v2 export. |
| Observational SwiftUI already provided offline research views/settings; the isolated telemetry package contains its own consent/status app source and HealthKit provider. No integrated simulator workflow joined these components. | The new SwiftUI view lives in the existing observational harness. A thin, simulator-only app runs it; the app does not link telemetry, production Trio, LoopKit or HealthKit. The telemetry suite was run independently. |

## Preprocessing and numerical contract

The staged fixture is pinned to the measured Phase 1.24 model and eager reference hashes. It retains `lstm_typed_step_v1`, context 288, 19 values followed by 19 binary masks per step, packed width 38, 31,177 parameters, and output `[1,48,3]` (q05/q50/q95). Context 144 and nonfinite input are rejected. Test observations distinguish an observed normalized zero (mask 1) from null (placeholder zero **only in the input tensor**, mask 0); unavailable **predictions** stay null. The 60-feature representative tree input preserves ordered slots and nulls; the conditioned member additionally receives the exact horizon. No additional physiological context is generated.

Each contextual slot uses the toy affine transform `Float32((raw − 2) / 4)`; the inverse-defined inputs are only for checking the packer with the preserved Phase 1.24 tensors. The app maps the contextual median to toy mg/dL as `110 + 12 × q50`; the demonstration ensemble is `0.75 × tree + 0.25 × contextual + 2`, with Method C half-width `1.5 × (3 + 0.125 × abs(tree − contextual))`. These are fixed fixture transformations, not estimated coefficients or the frozen personalized normalization/calibration. The 13-feature native retrospective interface and representative fixtures do not reproduce the complete personalized feature pipeline.

| Swift Core ML CPU-only, five cases each | FP32 max / mean absolute difference | FP16 max / mean absolute difference |
|---|---:|---:|
| macOS | 1.19209290e-7 / 2.20033043e-8 | 6.50249422e-4 / 1.41436032e-4 |
| iOS Simulator | 1.19209290e-7 / 2.13861414e-8 | 6.50249422e-4 / 1.41436032e-4 |
| Maximum tolerance (unchanged) | 0.001 | 0.05 |

These errors are in **native model-output units**, not mg/dL. All valid outputs had the expected shape and were finite. FP32 remains the reference and the only representation used in the integrated ensemble; FP16 was compared only. Accelerator execution was not tested or attributed. Integrated archive parity against Python (in toy mg/dL): max absolute point/low/high differences **7.82e-8 / 1.96e-8 / 1.37e-7**, respectively. Tree expected values matched exactly.

### Forecast chart review: 100 mg/dL origin vs. ~41 mg/dL forecast

This is a fixture effect, not a units or output-transform defect. At +5 min, the three synthetic tree members return 0, 0 and 128; weights 0.5, 0.375 and 0.125 yield a tree component of 16. The native LSTM median is about 0.006998 and the toy output transform takes it to 110.084. The configured blend (75% tree, 25% transformed LSTM, plus 2) produces 41.521, matching the actual app result. Omitting the transform would instead give about 14.002. The ~41–42 range is expected from fixtures built for arithmetic parity, not physiological continuity. The chart labels the forecast accordingly and draws no connecting line from the observed origin.

The app now shows a distinct three-hour synthetic observation history ending at the unchanged 100 mg/dL fixture origin. Earlier points are display-only fixture readings; they were not fed into the tree or the contextual LSTM. The **integrated** point and interval parity numbers above include the LSTM output transform, blend and uncertainty arithmetic on both sides (toy mg/dL). The **Core ML-only** FP32/FP16 parity numbers compare raw tensor outputs before that transform. Neither comparison validates clinical glucose units or a clinical inverse-normalization contract.

Refreshed captures and targeted verification are from run `phase125-chart.X7icErq3`, source `bc24507b62803a36f12f0e3185f7091c0e4f59c1`. All 48 ordinary forecast points and their bounds were exactly unchanged from the original run. See [chart review checks](phase125-native-evidence/chart-review-checks.txt); the original performance results above remain from the initial acceptance run.

## Actual simulator workflows

| Scenario | Result |
|---|---|
| Ordinary | 48/48 forecast and interval cells; exact 5–240 minute grid, including 30/60 min; verified archive |
| Missing context | 5,472 missing context values; 48 tree component points retained, 0 ensemble predictions and intervals, explicit nulls in archive |
| Unavailable model | Missing selected fixture package rejected by the artifact gate; tree component retained, null ensemble and no intervals |
| Invalid artifact | One changed FP32 weight byte rejected at the digest gate, not a claim of runtime rejection; tree component retained, null ensemble and no intervals |
| Interrupted operation | Cancellation exercised at the pre-export checkpoint; no archive or partial snapshot published |
| Research storage failure | File blocked the export directory; 48 in-memory forecast cells retained, no archive or partial snapshot published |

Seven actual app launches include two ordinary exports. The later export added a new generation and left the original manifest and JSONL byte-for-byte unchanged. Existing Python v2 verification checked **five unique** generations (two ordinary, one per missing/unavailable/invalid scenario), matching archive and record digests, model and component identities, exact horizons, availability, uncertainty ordering and synthetic evidence classification. For the original and re-exported ordinary generations, a separate in-memory outcome fixture reconciled 48 cells per generation without modifying prediction or manifest bytes. The archive is standalone in the app’s simulator sandbox; this phase does not provide a user-facing file share or a HealthKit export.

Visually reviewed captures from `xcrun simctl io … screenshot`: [forecast](phase125-native-evidence/forecast.png), [diagnostics](phase125-native-evidence/diagnostics.png), [missing context](phase125-native-evidence/missing-context.png), [storage failure](phase125-native-evidence/storage-failure.png). The controls remain part of the scrollable view. Fault scenarios used launch arguments to invoke the same app workflow as **Run & export**, not XCTest or Swift package compilation in place of app execution.

## Integrated simulator measurements

Initialization (one ordinary launch): **2,658.425 ms** total, including **2,474.575 ms** to read/verify fixtures and compile the tree objects, **108.093 ms** to verify/compile/load FP32, and **75.705 ms** for FP16. Per-case parity verification follows initialization and is outside the timed integrated workflow. The first completed workflow after those probes took **34.771 ms**.

| Debug simulator workflow stage | Warm median (ms) | Warm p95 (ms) |
|---|---:|---:|
| Preprocessing | 2.207 | 2.653 |
| Three tree members, 48 horizons | 24.546 | 26.880 |
| FP32 LSTM (including tensor bridging) | 1.056 | 1.209 |
| Ensemble, uncertainty and reference verification | 0.186 | 0.239 |
| Serialize, hash, write, read back, protect and publish | 5.651 | 6.387 |
| Complete workflow | 34.053 | 36.666 |

Thirty warm runs reused the initialized objects and each wrote a separate benchmark snapshot. RSS before engine initialization → after warm workflows **268,550,144 → 355,467,264 bytes**; process-lifetime peak observed **357,662,720 bytes**. These are simulator process measurements, not model-only memory or estimates for iPhone latency, thermal behavior, battery life or data protection. Simulator write APIs accepted protection attributes; physical lock-state/readback was not tested.

## Final acceptance

| Capability | Status |
|---|---|
| macOS observational / telemetry | **Measured PASS**: 92 / 3 tests, zero failures or skips |
| Swift Core ML / integrated app | **Measured PASS**: macOS and iOS Simulator FP32+FP16 parity; standalone simulator app build and runtime succeeded |
| Synthetic export and independent v2 verification | **Measured PASS**: 5 distinct generations, exact identities/horizons/missingness, no mutation |
| Applicable Python suite | **18 passed, 6 skipped**; 13 warnings from legacy export dependencies/probes |
| Private regression requirements | **PENDING_LOCAL_EXECUTION**: 5 require the frozen workspace assets, 1 the sealed epoch |
| Existing glucose portfolio / research candidates | **RETAINED / FROZEN** |
| New training / recalibration / promotion / production changes | **NONE / NONE / NONE / NONE** |
| Personalized native inference / physical-device validation | **NOT_PERFORMED / NOT_PERFORMED** |
| Live observational collection | **NOT_AUTHORIZED** |
| Gate 1C / native Trio complementarity / treatment | **PROSPECTIVE_VALIDATION_PENDING / NOT_MEASURED / PROHIBITED** |

The observational import check initially rejected Core ML and Charts because they were absent from its allowlist; the correction permits those imports only in the two new source paths, includes the app shell in isolation scans, and retains the pump/treatment/HealthKit ban. Xcode reported that AppIntents metadata extraction was skipped because there is no AppIntents dependency. Legacy Python converter warnings covered trace/export deprecations, converted output names and runtime probes; neither those warnings nor a compiler warning count substitutes for measured app execution.

## Reproduce with preserved synthetic assets

From repo root, on the existing macOS environment with the verified Phase 1.24 artifact directory available locally:

```sh
WORK="$HOME/aegis-native-1.24"
PY="$WORK/venv/bin/python"
RUN=$(mktemp -d "$WORK/phase125.XXXXXXXX")
OBS=aegis-observational
DEVICE=EDD9B083-63F1-44E6-9A7B-0A6964CC2561  # or a compatible booted simulator
"$PY" "$OBS/scripts/prepare_integrated_fixtures.py" "$WORK/run.r25YnLfl/coreml" "$RUN/fixtures"
AEGIS_INTEGRATED_FIXTURES="$RUN/fixtures" swift test --package-path "$OBS" -Xswiftc -warnings-as-errors
swift test --package-path aegis-telemetry -Xswiftc -warnings-as-errors
xcodebuild -project "$OBS/SyntheticResearchApp/AegisSyntheticResearch.xcodeproj" \
  -scheme AegisSyntheticResearch -destination "platform=iOS Simulator,id=$DEVICE" \
  -derivedDataPath "$RUN/derived" build
APP="$RUN/derived/Build/Products/Debug-iphonesimulator/AegisSyntheticResearch.app"
cp -R "$RUN/fixtures" "$APP/SyntheticFixtures"
"$PY" "$OBS/scripts/run_integrated_simulator.py" "$DEVICE" "$APP" "$RUN/simulator"
"$PY" "$OBS/scripts/verify_integrated_simulator.py" "$RUN/simulator" "$RUN/fixtures"
```

Use the same Python test selection printed in [Phase 1.24 acceptance](PHASE124_NATIVE_ACCEPTANCE.md#reproduction-and-evidence). The staging script requires the **preserved** Phase 1.24 synthetic package and reference bytes, not newly generated packages with a different inventory. Raw logs and generated artifacts are outside Git at `$HOME/aegis-native-1.24/phase125-final.VKoirqRe`. Without the prepared assets the native Core ML XCTest reports an explicit skip. This does not authorize transfer of any private artifacts.
