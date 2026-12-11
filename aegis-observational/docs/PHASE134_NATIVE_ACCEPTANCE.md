# Phase 1.34/2AE Native Acceptance

Branch `aegis`, baseline `534a70110`. macOS arm64 (Apple Silicon), Swift 6.3.3, Xcode iOS 26.5 simulator (iPhone 17). Synthetic fixtures and synthetic weights only. No personalized artifact, HealthKit, pump, or live data was accessed.

| Status | Value |
|---|---|
| Portfolio | RETAINED |
| Candidates | FROZEN |
| Gate 1C | PROSPECTIVE_VALIDATION_PENDING |
| Treatment | PROHIBITED |
| Personalized native inference | NOT_PERFORMED |
| Physical-device validation | NOT_PERFORMED |
| Live observation | NOT_AUTHORIZED |

## 1. Accelerated SHA-256 (Wave 1)

`SHA256Digest` uses `CryptoKit.SHA256` on Apple platforms; `PortableSHA256` is retained for other platforms and stays directly tested on macOS. Known-answer vectors (empty, "abc", 55/56/64-byte padding boundaries) and four real fixture files match Python `hashlib` on the **full 256-bit digest** for both backends.

| Buffer | Portable debug | Portable release | CryptoKit debug | CryptoKit release |
|---|---:|---:|---:|---:|
| 1 MiB x20 | 3.2 MB/s | 215.6 MB/s | 3,279 MB/s | 3,459 MB/s |
| 10 MiB x5 | 3.2 MB/s | 209.2 MB/s | 3,198 MB/s | 2,771 MB/s |

## 2. Strict graph binding (Wave 2)

`GraphBindingContract` binds manifest ID, graph ID, generation, schema, component role, horizon, artifact ID, artifact SHA-256 and residual dependency. `GraphBindingTests`: 14 native tests, all pass. Rejected: wrong artifact identity, broad/recent substitution, wrong component role, same-width feature reordering, swapped horizons, wrong residual dependency, wrong manifest receipt, tampered bytes, mixed generations, missing mandatory bindings. Positive cases bind both graphs. Legacy unbound fixtures are accepted only through the legacy interface; the strict interface rejects them.

## 3. Segmented long-duration archive (Wave 3)

Design: `aegis_shadow_archive_v2` generation directories stay at the root (Python-compatible). Additive `aegis_shadow_segment_v1` manifests seal at most 512 generations each and chain by `previous_segment_sha256`. The self-digest uses Python canonical JSON so Python verifies Swift-written segments independently. Publication is atomic (`.pending` then rename). Exact replay is accepted; same identity with a different digest is rejected. Cold reconstruction re-verifies every constituent record and manifest against the segment entries; a segment's own checksum never makes it authoritative. No mutable persistent index; no automatic migration or deletion. A segment is not secure against an attacker who can replace all local files and receipts.

`SegmentedArchiveTests`: 14 tests, all pass: empty archive, first segment, boundary, idempotent re-seal, replay across segments, conflicting duplicate, corrupted sealed payload, corrupted manifest, missing generation, missing segment, interrupted publication, restart, bounded working set, unified scan path, and (new) a working set of exactly `cacheLimit` generations. Unsupported concurrent modification is rejected by `flock`; storage failure is covered by the existing archive and simulator storage-failure tests.

**1,024-generation regression found and fixed.** The first benchmark run showed a p95 of 269.8 ms at 1,024 generations. Cause: the writer discarded its cache when the pre-seal working set equalled `cacheLimit` (1,024), forcing two full rebuilds on later publishes. The capacity check now runs after sealing.

Benchmark (final run, macOS debug, 11 warm samples after one warm-up publish; populations prepared by `scripts/generate_archive_population.py`, unsealed before the cold probe):

| Generations | Cold reconstruction + seal | Publish median | Publish p95 | Segments | Warm rebuilds | RSS | Cache payload |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 27.6 ms | 1.74 ms | 2.23 ms | 0 | 0 | 27.4 MB | 43.6 KB |
| 512 | 236.4 ms | 3.99 ms | 5.98 ms | 1 | 0 | 44.9 MB | 126.6 KB |
| 1,024 | 605.0 ms | 4.40 ms | 4.60 ms | 2 | 0 | 74.5 MB | 249.5 KB |
| 2,048 | 1,191.6 ms | 9.94 ms | 22.59 ms | 4 | 0 | 133.4 MB | 497.3 KB |
| 8,064 | 7,089.2 ms | 45.73 ms | 47.93 ms | 15 | 1 | 466.0 MB | 1,980.8 KB |

Notes: the 8,064 warm rebuild is the excluded warm-up publish right after bulk sealing (the unsealed set exceeded `cacheLimit`, so it was not cached). Warm publication still grows with archive size because it enumerates the root and stats segment files on every publish; it is not constant-time. RSS is process RSS after all prior populations in the same run. Python `verify_segment_manifests` independently verified the Swift-written segments at 512 (1), 1,024 (2), 2,048 (4) and 8,064 (15).

## 4. Debug and release initialization (Wave 4)

Full scale: 2 graphs, 194 boosters, 5,840 point trees, **356,240 compiled nodes**, 22,288,564 encoded bytes. Prediction SHA-256 `3129d7cc4d22fd75981224d9195c6177297468f2b621989edad7710e9e5f566e` is identical in all three runs. One run each.

| Measure | Phase 1.32 debug | Phase 1.34 debug | Phase 1.34 release |
|---|---:|---:|---:|
| Offline preparation | 7,554 ms | 407 ms | 403 ms |
| Cold initialization | 8,122 ms | 1,023 ms | 606 ms |
| SHA-256 | ~7,000 ms | 13.1 ms | 12.5 ms |
| Decode | 560 ms | 515 ms | 517 ms |
| Topology/metadata | 380 ms | 349 ms | 56 ms |
| Flat compilation | 150 ms | 136 ms | 18 ms |
| Graph binding | - | 2.1 ms | 0.2 ms |
| Warm median / p95 | 26.38 / 26.81 ms | 24.13 / 27.97 ms | 4.43 / 4.63 ms |
| Peak RSS | 77.30 MB | 77.17 MB | 77.28 MB |

Cold initialization meets the < 5 s target and the < 2 s stretch target in both builds. Debug warm p95 is 1.2 ms above the Phase 1.32 single run while the median improved; release has no warm regression. Decode is now the largest cold stage. macOS numbers must not be extrapolated to physical iPhone hardware.

## 5. Audit corrections (Phase 1.33 helper)

`offline_parity_audit.py`: explicit shape validation before every parity comparison (mismatch is a failure, not a broadcast); full `digest_sha256` comparison for Python, Swift debug and Swift release; outcomes derived from measured parity records instead of hardcoded statuses; short-horizon results labelled `ordered_quantile_internal_consistency_only`, not restoration parity; the identity audit labelled a Python design validator, with native loader tests in `GraphBindingTests.swift`; fixed `/tmp/aegis_sha256_bench` replaced by `mktemp -d` with cleanup. Legacy uncached Swift archive scanning now fully verifies every historical generation, same as the cached writer.

## 6. Regression results (final source state)

| Suite | Executed | Passed | Failed | Skipped |
|---|---:|---:|---:|---:|
| macOS observational, staged Core ML fixtures | 140 | 140 | 0 | 0 |
| macOS observational, unstaged | 140 | 137 | 0 | 3 (Core ML fixtures not staged) |
| iOS simulator, iPhone 17 / iOS 26.5 | 140 | 140 | 0 | 0 |
| macOS telemetry | 3 | 3 | 0 | 0 |
| Python portable (phase121/122/129/131/133, phase18 sequence parity) | 30 | 23 | 0 | 7 (private frozen models or history) |

Python suites that cannot run on this Mac, unchanged since the baseline (Phase 1.34 changed only `phase121/shadow_archive.py` and `phase133/offline_parity_audit.py`):
- phase120/120a/123/123a/126/127: 21 failed, 12 passed, 6 skipped. 19 failures need the Windows `restic` binary, 1 needs `wsl`, 1 needs private `data_local/processed/cgm.parquet`.
- phase17 Chronos and phase18 cache contract: not collected (`transformers`, `optuna` not installed).

Numerical references preserved within existing tolerances: LightGBM trees, short-horizon forecasts, graph components, masking, broad/recent graphs, context-288 packing, Core ML FP32, Core ML FP16 (comparison only), calibration, Method C. Simulator scenarios re-run: forecast, diagnostics, missing context, unavailable model, invalid artifact, interrupted run, storage failure. Unavailable and invalid runs each publish one record with a null ensemble and no intervals (as designed in Phase 1.25); interrupted and storage-failure runs publish nothing. Python verified the exported v2 archives. The harness UI is unchanged, so no new screenshots were committed.

## 7. Gap matrix and verification environment

- [PHASE134_GAP_MATRIX.md](PHASE134_GAP_MATRIX.md)
- [PHASE134_VERIFICATION_ENVIRONMENT_DECISION.md](PHASE134_VERIFICATION_ENVIRONMENT_DECISION.md) (requirements only; no deployment package)

Nothing was trained, recalibrated, refit, searched or promoted. Production Trio, LoopKit and TrioTests are untouched. Generated binaries, benchmark populations and logs stay outside Git.
