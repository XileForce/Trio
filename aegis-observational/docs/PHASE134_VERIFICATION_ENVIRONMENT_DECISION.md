# Phase 1.34/2AE Verification-Environment Decision Document

This document states requirements only. It does not produce, configure or
endorse any personalized deployment package, and it does not authorize live
observation, treatment or physical-device installation.

## Decision

The next verification environment, when and if the research program chooses to
advance beyond synthetic evidence, should be a **physical Apple device operated
as a dedicated research device**, because the following requirements cannot be
evaluated anywhere else:

1. Neural Engine and GPU compute-unit execution of the Core ML fixtures. The
   macOS VM used for all current phases exposes no Neural Engine device, and
   the simulator cannot represent hardware execution behavior. All existing
   Core ML parity evidence is CPU-only.
2. Locked-device data-protection behavior. Simulator file-protection writes
   succeed but the protection state cannot be read back, so lock-state
   behavior is unverified.
3. Physical performance measurement. Simulator and macOS measurements are
   explicitly not extrapolable: memory pressure, thermal behavior, storage
   latency and Neural Engine scheduling differ materially on hardware.
4. Background execution constraints matching the intended observational
   cadence (5-minute generations over multi-week durations), which the
   simulator does not enforce realistically.

## Requirements any such environment must satisfy

1. Synthetic-only continuation: initial physical-device work must use the same
   synthetic fixtures and synthetic model artifacts verified in Phases
   1.24-1.34. No personalized weights, no HealthKit access, no Apple Health or
   Glooko exports.
2. A separate signing identity and bundle identifier unrelated to production
   Trio, with no distribution beyond the research device.
3. Archive export path that preserves the `aegis_shadow_archive_v2` and
   `aegis_shadow_segment_v1` formats so independent Python verification
   remains possible off-device.
4. Pre-registered acceptance criteria defined before any measurement,
   covering cold initialization, warm inference, archive publication scaling
   and battery impact at the observational cadence.
5. Explicit human review of the evidence classifications produced on-device
   before any claim is promoted.

## Explicitly not required and not authorized

- Personalized model artifacts remain on the user's private workspace; this
  document does not request or transfer them.
- No pump communication, insulin recommendation, operational alert or
  treatment authority is implied at any step.
- Gate 1C remains PROSPECTIVE_VALIDATION_PENDING regardless of device
  evidence; device performance is not prospective clinical validation.
