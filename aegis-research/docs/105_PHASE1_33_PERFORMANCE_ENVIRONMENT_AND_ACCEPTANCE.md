# Phase 1.33 — Performance, Environment & Acceptance Report

**Phase:** 1.33 & 2AD (`aegis` branch, baseline `cad33013f9fd65e760e2512d22c01a79bd161110`)

## 1. SHA-256 Benchmark (WSL2 Swift Debug vs Release vs Python OpenSSL)

All implementations matched NIST known-answer vectors (`""`, `"abc"`, `"abcdbc..."`) and all synthetic buffers (`0 B`, `64 B`, `64 KiB`, `1 MiB`, `10 MiB`) identically:

| Buffer | Swift Debug (`-Onone`) | Swift Release (`-O`) | Python OpenSSL (`hashlib`) |
|---|---:|---:|---:|
| `64 B` | `0.0445 ms` (`1.4 MiB/s`) | `0.0185 ms` (`3.3 MiB/s`) | `0.0009 ms` (`69.0 MiB/s`) |
| `64 KiB` | `11.3181 ms` (`5.5 MiB/s`) | `0.3365 ms` (`185.7 MiB/s`) | `0.0253 ms` (`2,468.2 MiB/s`) |
| `1 MiB` | `179.3250 ms` (`5.6 MiB/s`) | `5.1634 ms` (`193.7 MiB/s`) | `0.3903 ms` (`2,562.0 MiB/s`) |
| `10 MiB` | `1,809.6366 ms` (`5.5 MiB/s`) | `50.9119 ms` (`196.4 MiB/s`) | `3.8882 ms` (`2,571.9 MiB/s`) |

**Finding:** Debug (`-Onone`) execution of the pure-Swift `SHA256Digest.swift` runs at `~5.5 MiB/s`, directly explaining Phase 1.32's `7,027.549 ms` hashing cost. Release (`-O`) yields `~35x` speedup (`~194 MiB/s`). For future macOS builds, `#if canImport(CryptoKit)` (`CryptoKit.SHA256`) can be added while retaining `SHA256Digest.swift` as the verified portable fallback (no Apple CryptoKit claims are made without Apple-hardware measurement).

## 2. Long-Duration Archive Scalability (`> 1,024` Generations)

`SyntheticShadowArchive.swift` caps the in-memory `GenerationStamp` cache at `1,024` generations; above `1,024`, `register()` clears `stamps`/`digests`/`claims` and falls back to an $O(N)$ directory scan per write.  
**Bounded Proposal (Immutable Segmented Archive):** Partition immutable snapshot directories into sealed epoch segments of `<= 512` snapshots (e.g., `segment_0000/`). When a segment closes, seal a `segment_manifest.json` (sorted `record_id -> digest` map + `segment_sha256`), verify it on startup/restart, and keep only the active writable segment + sealed segment digest maps in memory for $O(1)$ global conflict detection without mutable indices.

## 3. Readiness, Gap Matrix & Environment Limitation

- **Independent Evaluation Readiness (`processed_v2`):** `READY_AWAITING_NEW_OBSERVATIONS` (`freeze_verified: true`, registry preserved).
- **Stage Runtimes:** Freeze `0.079 s` | 32-origin parity `4.329 s` | Identity audit `0.000 s` | SHA-256 benchmark `7.893 s`.
- **Gap Matrix:**
  - *Completed:* Frozen Python restoration (`32` origins, `8/8` components + `4` short-horizon bundles), Windows LF fixture integrity, portable synthetic Swift (`101/101` observational, `3/3` telemetry), Phase 1.32 synthetic Apple-native parity.
  - *Blocked / Pending Owner Supervision:* Personalized Apple-native verification (`NOT_PERFORMED`, blocked from cloud/Devin to keep private weights local; requires an owner-supervised local/trusted Mac), independent safety & privacy review, disconnected-device validation, and prospective evaluation (`READY_AWAITING_NEW_OBSERVATIONS`).
  - *Operational Readiness:* **Not ready** for Trio treatment or live observation.

## 4. Final Statuses (Section 24)

| Item | Status |
|---|---|
| Existing forecasting portfolio | `RETAINED` |
| Research candidates (`Arm B`, `Arm C`) | `FROZEN` |
| New training / recalibration / reliability fitting / model promotion / production changes | `NONE` |
| Frozen Python restoration | `VERIFIED` (`32` origins, `8/8` extended + `4` short bundles) |
| Portable desktop numerical parity | `BLOCKED_BY_SYNTHETIC_PROVENANCE_GUARD_ON_FROZEN_MODELS` (`VERIFIED_SYNTHETIC` on `101/101` + `3/3` WSL Swift) |
| Windows fixture integrity | `VERIFIED` (`models.json` & `preprocessing.json` LF SHA-256 match) |
| Personalized Apple-native inference & physical-device validation | `NOT_PERFORMED` |
| Live observation | `NOT_AUTHORIZED` |
| Gate 1A | `PASS` (freshly verified) |
| Gate 1C | `PROSPECTIVE_VALIDATION_PENDING` |
| Native Trio complementarity | `NOT_MEASURED` |
| Treatment | `PROHIBITED` |
