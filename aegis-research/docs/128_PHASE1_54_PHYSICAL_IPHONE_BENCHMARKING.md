# Phase 1.54 — Isolated Physical iPhone Benchmarking

## 1. Scope & Baseline

- **Repository:** `XileForce/Trio`
- **Branch:** `aegis`
- **Starting Baseline:** `9440f1b0ab91f29a4bae3c96b7d314dce012f9a8`
- **Development Hardware:** Apple M5 Pro, 24GB unified memory, Xcode 27.2
- **Target Hardware:** Owner-authorized physical iPhone Duo (`iPhone19,4`, iOS `27.3`, `arm64e.x1`)
- **Primary Objective:** Execute bounded synthetic benchmarking of `AegisSyntheticResearch` (`org.aegis.syntheticresearch`) on the owner's physical iPhone Duo under the Revised Physical-Device Authorization.

## 2. Hardware Availability, Pairing & Signing Verification

Official Xcode device discovery (`xcrun devicectl list devices`, `xcrun devicectl device info details`, `xcrun xctrace list devices`) and local signing inspection (`security find-identity -v -p codesigning`, `defaults read com.apple.dt.Xcode IDEProvisioningTeams`) were executed without modifying device security settings or installed applications:

- **Physical device detected:** `iPhone19,4` (iPhone Duo), OS `27.3` (build `24C69`), `arm64e.x1`, wired USB transport.
- **Connection / pairing blocker:**
  - `Device State: disconnected`
  - `Pairing State: unpaired`
  - `xcrun devicectl` error: `The device must be paired before it can be connected.`
  - `xcrun xctrace list devices` lists the device under `== Devices Offline ==`.
- **Signing / provisioning blocker:**
  - `security find-identity -v -p codesigning`: `0 valid identities found`
  - `defaults read com.apple.dt.Xcode IDEProvisioningTeams`: key not present (no Apple Development team/certificate configured in Xcode).
- **OS / Xcode compatibility note:** Target device is running iOS `27.3` while local Xcode is `27.2`; compatibility/DDI support cannot be verified until pairing is completed by the owner.
- **Fixture packaging check (`AegisSyntheticResearch.xcodeproj`):** `App.swift` reads `Bundle.main.bundleURL.appendingPathComponent("SyntheticFixtures")`, but `project.pbxproj` does not yet bundle `SyntheticFixtures` resources.

Per Phase 1.54 rules, **execution stopped at the hardware/signing prerequisite** without modifying device settings, installing anything on the owner's device, or substituting simulator/Mac results.

## 3. Required Owner Actions to Unblock Physical-Device Execution

1. **Pair & trust the device:** Unlock the iPhone Duo, tap **Trust** on the "Trust This Computer?" prompt when connected via USB, and confirm Developer Mode is enabled in Settings > Privacy & Security.
2. **Configure local Xcode signing:** Sign in with an Apple Developer account in Xcode > Settings > Accounts and select a local Personal/Development Team for `AegisSyntheticResearch` (keeping `CODE_SIGN_ALLOWED` / local signing outside Git).
3. **Verify iOS 27.3 DDI support:** Confirm Xcode 27.2 (or an updated Xcode) connects to iOS `27.3` in Xcode > Window > Devices and Simulators.
4. **Bundle synthetic fixtures:** Stage `SyntheticFixtures` for `AegisSyntheticResearch` via `stage_synthetic_fixtures.py` and add a `SyntheticFixtures` copy-resources reference to `AegisSyntheticResearch.xcodeproj`.

## 4. Physical-Device Results

| Category | Status |
|---|---|
| Numerical results by compute policy (`cpuOnly`, `cpuAndGPU`, `cpuAndNeuralEngine`, `all`) | `BLOCKED_DEVICE_UNPAIRED_AND_UNSIGNED` |
| Cold compilation/load & warm latency (`median`, `p95`, `p99`, cycle latency) | `BLOCKED_DEVICE_UNPAIRED_AND_UNSIGNED` |
| Peak memory & repeated-cycle RSS stability | `BLOCKED_DEVICE_UNPAIRED_AND_UNSIGNED` |
| Verified accelerator placement | `BLOCKED_DEVICE_UNPAIRED_AND_UNSIGNED` |
| Energy & thermal measurements | `BLOCKED_DEVICE_UNPAIRED_AND_UNSIGNED` |
| Folded / unfolded / orientation & on-device failure isolation | `BLOCKED_DEVICE_UNPAIRED_AND_UNSIGNED` |

No simulator or Mac measurements were substituted.

## 5. Preserved Desktop & Evaluation Baselines

- **Desktop numerical baseline (Phase 1.53):** Preserved (`11/11` components, `20,352` cells, `max_abs_error = 4.658330408346956e-05` mg/dL, `47` native + `25` Python-prepared features, `cpuOnly_fp32`). Not repeated in Phase 1.54.
- **Independent forecasting evaluation (`phase120a_eval_protocol_v1`):** `READY_AWAITING_NEW_OBSERVATIONS` (`0` eligible new origins).

```text
Portfolio: RETAINED
Candidates: FROZEN
Training: NONE
Recalibration: NONE
Model promotion: NONE
Production modifications: NONE
Personalized mobile deployment: NONE
Gate 1C: PROSPECTIVE_VALIDATION_PENDING
Live observation: NOT_AUTHORIZED
Treatment: PROHIBITED
```
