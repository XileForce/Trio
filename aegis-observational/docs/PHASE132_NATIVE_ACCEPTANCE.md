# Phase 1.32 / 2AC — Native synthetic acceptance

Implementation measured: `560c803f4`, based on `42516b00c690268adb9fc808d089c1e1a9f26b77`. Environment: Apple Silicon, macOS 26.6.2, Xcode 26.6; simulator iPhone 17 / iOS 26.5. All inputs and archived results are synthetic. No historical glucose benchmark was rerun.

| Capability | Status and evidence |
|---|---|
| Cross-platform fixture integrity | **Verified**. macOS Git scratch checkout with `core.autocrlf=true`: eight JSON worktree payloads matched committed bytes, including both Phase 1.30 fixture receipts. Existing fixture blobs (including the Phase 1.29 kit) were not edited. |
| Point representation and semantic binding | **Verified on synthetic inputs**. Separate version, SHA-256 over bounded encoded bytes, exact semantic ordering (72 base features, 73 conditioned, 46 projected at scale), positional internal-name checks, numeric precision, depth and topology validation; quantile calls fail explicitly. Reordered names, invalid graphs, malformed bytes, truncation, and checksum mismatch rejected. |
| Numeric parity | **Verified on synthetic inputs**. The depth-21 fixture matched the original Swift tree walk and persisted Python/LightGBM outputs within `1e-9`. Extended components matched exactly; graph and parent max absolute difference `2.8422e-14` on both Apple platforms vs `1e-9`. |
| Prepared input | **Verified on synthetic inputs**. Phase 1.30 vectors matched the existing Python masking implementation and native integrated scoring. Control fields: `insulin_coverage_code` and `mins_since_last_carb`. Below insulin coverage 2 or at carb age ≥998, guarded features become missing; observed zeros are not filled or treated as absence. Reordered and nonfinite inputs rejected. Raw feature coverage unchanged: 47/72 populated slots, 23 conditional masking slots, 25 unsupported raw transformations. |
| Dedicated short horizons | **Verified on synthetic inputs**. 30/60 point/lower/upper max absolute difference 0 on both platforms vs `1e-9`; ordered width 44. Missing, malformed and unsupported insulin dependency configurations reject. Phase 1.3 and 1.5 lineage identities stay distinct; the four retained private bundles were not opened in Devin. |
| Context-288 | **Verified on synthetic inputs**. Seven complete windows, 38,304 raw cells, 38,304 masks, 76,608 packed cells: exact match; Context-144 rejected. |
| CPU-only Core ML | **Verified on synthetic inputs**. FP32 max absolute difference macOS/simulator `0 / 2.3842e-7` vs `0.001`; FP16 `1.3053e-3 / 1.3053e-3` vs `0.05` for the structural cases. FP16 stays comparison-only. These are tensor units. |
| Inverse transform, calibration and Method C | **Verified on synthetic inputs**. macOS/simulator inverse max `0 / 1.5497e-6` vs `0.013`; equal blend/calibration `2.8422e-14 / 7.7486e-7`; Method C `5.6843e-14 / 1.0654e-6`; latter two vs `0.02`. Same availability semantics and arithmetic, in synthetic forecast units. |
| Archive cache | **Verified under the single-writer synthetic contract**. New records, exact replay, conflicts, missing generations, corrupted manifest or payload, interrupted writes, restart, external publications, capacity fallback. Existing Python verifier accepted 129 distinct short-horizon generations. No mutable persistent index. |

## Old versus point-only at structural scale

Each path ran once, serially, in a fresh test process using the same macOS arm64 Swift debug build and public synthetic template. Both used two graphs, 194 boosters, 5,840 point trees and two origins per warm evaluation. The old path uses the legacy three-head encoding, canonical sealing and runtime integrity check; it was instrumented to load serialized bytes so offline preparation was separated from cold runtime. The original Phase 1.30 result (97,447.384 ms combined initialization; warm 37.425 / 42.585 ms) is historical, not the denominator below.

| Measure | Legacy quantile-capable representation | Point-only representation |
|---|---:|---:|
| Offline preparation, ms | 45,612.579 | 7,554.444 |
| Template read/decode/check, separately, ms | 1.074 | 1.171 |
| Construction, ms | 1.642 | 1.864 |
| Serialization, ms | 3,636.266 | 434.540 |
| Seal validation / canonical encode, ms | 775.341 / 3,643.324 | — |
| Seal SHA-256, ms | 37,550.927 | 7,116.015 |
| **Cold runtime initialization, ms** | **41,293.682** | **8,121.545** |
| Runtime SHA-256, ms | 34,715.288 | 7,027.549 |
| Runtime decode, ms | 2,041.712 | 560.999 |
| Runtime integrity re-encode, ms | 3,372.177 | — |
| Runtime integrity metadata / topology, ms | 730.328 combined | 6.355 / 374.297 |
| Flat compilation, ms | 428.624 | 145.030 |
| Graph binding, ms | 2.115 | 2.282 |
| **Warm median / p95, ms** | **24.843 / 25.889** | **26.381 / 26.812** |
| **Compiled nodes** | **1,068,720** | **356,240** |
| **Aggregate encoded bytes** | **114,610,452** | **22,288,564** |
| Pre-run current / peak RSS, bytes | 23,003,136 / 23,019,520 | 23,019,520 / 23,019,520 |
| Prepared current / peak RSS, bytes | 145,801,216 / 145,801,216 | 50,364,416 / 50,364,416 |
| Loaded current / peak RSS, bytes | 414,826,496 / 414,826,496 | 77,119,488 / 77,119,488 |
| Final current / peak RSS, bytes | 415,039,488 / 415,039,488 | 77,299,712 / 77,299,712 |

Cold initialization fell 80.3%, meeting the 15 s goal but not the 5 s stretch. Warm inference was slightly slower in this five-sample comparison (one initial run discarded). Both emitted the same prediction digest, `3129d7cc4d22fd75981224d9195c6177297468f2b621989edad7710e9e5f566e`; independent numerical references are checked separately. All 194 individual artifacts passed the 16 MiB encoded-size limit in each run; aggregate size is not the per-artifact limit. Phase RSS snapshots and process peak show the working-set effect but do not isolate individual temporary heap allocations. These synthetic macOS timings are not estimates for a physical iPhone.

## Archive scaling

macOS debug, 11 measured publications per population and path after one discarded warm-up. Inputs are small synthetic records. Times in ms. Rebuild is one verified rescan at each nonzero size, timed separately from publication; zero has no rebuild. Cache bytes estimate retained payload and stamp data, not Swift dictionary capacity; process RSS deltas are allocator-dependent.

| Existing generations | Manifest scan median / p95 | Warm cache median / p95 | Rebuild | Retained cache payload (bytes) | RSS delta around rebuild (bytes) |
|---:|---:|---:|---:|---:|---:|
| 0 | 1.060 / 1.356 | 0.800 / 0.979 | — | 0 | 16,384 |
| 16 | 1.624 / 2.341 | 1.209 / 2.013 | 3.066 | 4,780 | 49,152 |
| 64 | 3.305 / 4.028 | 1.440 / 1.964 | 11.175 | 19,180 | 163,840 |
| 128 | 5.266 / 5.572 | 2.299 / 4.051 | 25.630 | 38,436 | 229,376 |
| 512 | 21.685 / 27.870 | 5.328 / 6.249 | 109.777 | 154,404 | 802,816 |

At 512 generations the old median stages (independent medians, not additive) were enumeration 0.804, manifest read 10.573, parse 3.189, conflict lookup 0.490, serialization 0.157, file readback 0.051 and publication 0.913 ms. The cached stages were enumeration 1.056, external metadata validation 2.854, digest lookup 0.001, serialization 0.129, readback 0.052 and publication 0.924 ms; it did not read or parse historical manifests on that path. Historical integrity verification alone cost 90.843 ms during the 512-generation rebuild. Full end-to-end publication still scales with enumeration and metadata checks; only internal digest lookup is constant time on average. Retention is capped at 1,024 generations; above the cap the writer verifies the on-disk archive by full scan. Cooperating publishers serialize their commits. Out-of-band concurrent file edits *during* a publication are unsupported; edits between transactions trigger verification/rebuild or rejection.

## Tests and remaining blockers

- macOS observational: `Executed 106 tests, with 0 failures (0 unexpected) in 28.206 (28.217) seconds`. Telemetry: `Executed 3 tests, with 0 failures (0 unexpected) in 0.006 (0.007) seconds`.
- Simulator: `** TEST BUILD SUCCEEDED **`; `Executed 106 tests, with 0 failures (0 unexpected) in 23.111 (23.158) seconds`; `** TEST EXECUTE SUCCEEDED **`. Existing Core ML assets were staged; no XCTest skips on either platform. Opt-in timing branches only run for explicitly requested benchmarks.
- Portable Python: `20 passed, 6 skipped in 11.74s`: four tests lack local frozen models, one lacks a frozen epoch, one lacks local processed history.
- Scratch fixture check: `SCRATCH_PASS: 8 JSON payloads match blob bytes; 2 Phase 1.30 receipts match`.
- Existing Python archive verification: `PYTHON_ARCHIVE_V2_PASS: 129 unique cached-writer synthetic records`.

The owner-side frozen-schema audit now reports enumerated short bundle, extended graph, booster and LSTM channel counts. Its private-only assertions were not rerun. Raw LightGBM text bounds are not encoded native artifact bounds; neither establishes personalized parity, and synthetic parity does not constitute frozen Python restoration. Direct raw LightGBM ingestion, categorical splits, linear leaves, zero-as-missing, other objectives and out-of-bounds encodings remain unsupported in the synthetic point path.

**Private metadata remains required** for sealed retained short boosters; broad/recent graph artifacts and fitted coefficients; parent weights and identities; the Context-288 checkpoint, normalization and inverse transform; fitted calibration and Method C provenance. No personalized inference or physical-device validation was performed. The harness UI was unchanged; no screenshots were recaptured. Full local logs: `/Users/devin/aegis-native-1.24/phase132/`.

Portfolio **RETAINED**; candidates **FROZEN**. New training, recalibration, promotion and production changes: **NONE**. Personalized native inference and physical-device validation: **NOT_PERFORMED**. Live observation: **NOT_AUTHORIZED**. Gate 1C: **PROSPECTIVE_VALIDATION_PENDING**. Native Trio complementarity: **NOT_MEASURED**. Treatment: **PROHIBITED**.
