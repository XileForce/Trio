# Phase 1.34A — Final Research Integrity Corrections

Baseline `f1e9a60`, branch `aegis`, macOS (Apple Silicon) only. Synthetic
fixtures and synthetic weights only.

| Status | Value |
|---|---|
| Portfolio | RETAINED |
| Candidates | FROZEN |
| Training / recalibration / model promotion | NONE |
| Production changes (Trio, LoopKit, TrioTests) | NONE |
| Personalized native verification | NOT_PERFORMED |
| Physical-device validation | NOT_PERFORMED |
| Live observation | NOT_AUTHORIZED |
| Gate 1C | PROSPECTIVE_VALIDATION_PENDING |
| Treatment | PROHIBITED |

## 1. Strict verified graph execution

`VerifiedResearchGraph` (`Sources/AegisObservationalCore/VerifiedResearchGraph.swift`)
has no public initializer; the only constructor is `verify(...)`, which requires
the contract receipt, the numerical dependency receipt, the expected graph ID and
the expected generation. A failed verification returns no value, so strict
scoring of an unverified graph is not expressible. `NativeExtendedResearchGraph.predict`
remains the legacy unbound path for historical reproducibility. Forecasting
arithmetic is unchanged; the strict path returns results identical to the legacy path.

## 2. Numerical dependency binding

New trusted specification `Tests/Fixtures/graph_binding_v1/numerical_dependencies_v1.json`
(`aegis.graph_numerical_dependencies.v1`) and receipt, written independently by
`scripts/generate_graph_binding_fixture.py` with Python `hashlib`. Existing
fixture bytes are unchanged. Bound exactly: residual imputer, mean, scale,
coefficients, intercept, residual projection (keep indices), per-horizon
component weights, generation, manifest ID, graph ID and contract digest.

Negative tests keep `synthetic_residual_stats_v1` unchanged while changing
coefficients, imputation, mean, scale, intercept, one horizon's weights or the
projection; each is rejected with a specific error. Missing horizon statistics,
inconsistent manifest/generation/contract identities, wrong receipts and an
unexpected generation are rejected.

## 3. Archive integrity boundaries

| Event | Warm publication | Cold writer | `verifyIntegrity` (Swift) / `verify_segmented_archive` (Python) |
|---|---|---|---|
| Active record or manifest corrupted | Detected | Detected | Detected |
| Sealed payload or generation manifest corrupted | NOT detected (sealed segments trusted while unchanged) | Detected | Detected |
| Segment manifest corrupted | Detected (stamp change, re-parse) | Detected | Detected |
| Sealed generation missing | Detected | Detected | Detected |
| First or intermediate segment missing | Detected | Detected | Detected |
| Newest segment missing | Detected (writer retains known history) | Detected only with `expectedInventory` | Detected with inventory; otherwise `consistentWithoutIndependentInventory` |
| All segment manifests missing | Detected (writer retains known history) | Detected only with `expectedInventory` | Detected with inventory; otherwise `unsegmentedHistoryUnverified` |
| Export | — | — | Python verifies every record, manifest and segment |

`verifyIntegrity` is a single read-only pass over all generations and segments;
it never regenerates, rewrites or deletes. Self-generated checksums cannot prove
an entire history was not replaced or removed; that requires an independently
retained `SegmentInventory` (segment count, last segment SHA-256, sealed count).
A legitimate legacy unsegmented archive verifies as `unsegmentedHistoryUnverified`
without an inventory and as verified against an empty inventory.

## 4. Python segment verification

`verify_segment_manifests(root, expected_inventory=None, max_segment_size=512)`
now checks: schema; `segment_NNNN.json` filename ↔ index; contiguity; chain;
self-digest; size 1–512; unique membership; safe generation names; no symlinks;
every generation re-verified; global record identity (identical replay accepted,
conflicting duplicate rejected); constituent digests; optional inventory.
Signature remains compatible. Fixture: `aegis-research/tests/fixtures/segment_archive_v1`
(88 KB; 4 Python-written + 3 Swift-written generations, 3 Swift-sealed segments,
one identical replay). 16 tests.

## 5. Publication and sealing outcomes

If the record is committed and sealing then fails, publish throws
`ArchivePublicationError.recordCommittedSealingPending(archiveSHA256:generation:reason:)`.
The record stays on disk and is never deleted. A failure before commit throws
the original error and publishes nothing. The next publish (including an
identical replay) completes sealing idempotently. Covered by an injected
failure between writing the pending segment and publishing it.

## 6. Fixture line endings

`.gitattributes` now sets `text eol=lf` for `graph_binding_v1/*.json`,
`graph_binding_v1/*.receipt` and `segment_archive_v1/**` only. A scratch clone
with `core.autocrlf=true` produced 28 of 28 files byte-identical, no CR bytes,
and both receipts (`044e316d…`, `fb9959c0…`) matched. No receipt was regenerated.

## 7. Fresh-process archive memory (debug, one population per process)

| Generations | Initial RSS | After reconstruction | After warm publishes (11) | Peak RSS | Active set | Retained cache payload |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 23.3 MB | 41.2 MB | 41.4 MB | 41.4 MB | 12 | 126 KB |
| 2,048 | 23.3 MB | 82.6 MB | 82.8 MB | 82.8 MB | 12 | 497 KB |
| 8,064 | 23.3 MB | 239.6 MB | 242.4 MB | 242.4 MB | 396 | 1,981 KB |

Two runs each at 512 and 2,048 and three at 8,064 gave the same memory figures.
The Phase 1.34 466 MB figure came from a process that had already handled the
smaller populations; a fresh 8,064 process peaks at 242 MB. Retained identity
metadata is about 2 MB. Allocator pressure relief and releasing the writer did
not lower RSS, so the remaining growth (about 27 KB per generation) is peak
reconstruction working memory held by the process, not retained archive
metadata. No archive rewrite was made. Reconstruction times in this debug run
(0.4–40 s) were taken under concurrent load and are not performance results.

## 8. iPhone Duo simulator

**DUO_SIMULATOR_NOT_AVAILABLE.** Installed: Xcode 26.6 (17F113, selected; iOS
Simulator SDK 26.5, macOS SDK 26.5) and Xcode 27.0 RC (27A266a; iOS Simulator
SDK 27.0). Runtimes: iOS 26.5, iOS 27.0. `simctl list devicetypes` shows 44
iPhone types and 0 matching Duo/fold in either Xcode. No substitute profile was
used. iPhone 17 remains the regression baseline.

Future Duo-specific testing needs an official device type and runtime, then:
folded and unfolded layouts, live transitions during forecast display,
size-class and safe-area changes, chart and diagnostics readability in both
states, and state preservation across a fold.

## 9. Gap matrix

Corrected in `PHASE134_GAP_MATRIX.md`: historical frozen Python restoration
versus fresh private verification not performed in Devin, and unsupported
raw transformations kept separate from unsupported model representations.

## 10. Regression results

| Suite | Passed | Failed | Skipped |
|---|---:|---:|---:|
| macOS observational Swift (staged synthetic Core ML fixtures) | 166 | 0 | 0 |
| macOS telemetry Swift | 3 | 0 | 0 |
| iPhone 17 simulator, iOS 26.5 | 166 | 0 | 0 |
| Python portable archive, integrity and parity | 39 | 0 | 7 |
| Scratch `core.autocrlf=true` fixture integrity | 28 files | 0 | — |
| Research isolation (files outside `aegis-*` and `.gitattributes`; HealthKit/insulin additions) | 0 | 0 | — |

The Swift totals include 14 graph-binding, 14 strict-interface/numerical
dependency and 24 segmented archive tests. Python skips need private frozen
models or local history. Historical glucose benchmarks were not rerun, and no
Windows-only suites were run.
