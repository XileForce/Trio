# Execution Plan — Phase 1.17 & 2N

- [x] **Wave 1:** Fix reliability feature extraction & local timezone, reevaluate Methods A–D + Method D shift, strengthen `DisagreementReliabilityArtifact` fingerprint & cross-process array/mask parity.
- [x] **Wave 2:** Strengthen Glooko cache/checksum verification, remove personal name constants, segment-level timestamp alignment audit, build `apple_health_glooko_v2` + 4 observed-bolus features & masks.
- [x] **Wave 3:** Execute bounded matched LightGBM experiment (Arms A/B/C + negative control), evaluate paired 60m primary & secondary endpoints, management-era transfer, missing-context robustness, and disposition.
- [x] **Wave 4:** Enforce warm frozen-epoch verification even on full cache hits + regression test.
- [x] **Wave 5:** Run full validation (`ruff`, `pytest`, `swift test` x2, `execute_gate1a`, isolation), publish docs `67`–`70`, mark track `[x]`, and commit on `aegis`.
