# Track: Phase 1.37 — Local Apple hardware validation

**Status:** Complete for what this Mac can measure. Several capabilities stay pending and are listed below.  
**Branch:** `aegis`  
**Baseline:** `7c4c85851bef43d73f609f1e2a59ef6c691d155a`

Phase 1.36B was not executed separately. It has no track, document, or commit. Phase 1.37 supersedes it.

## Documents

- [Acceptance](../../../aegis-observational/docs/PHASE137_ACCEPTANCE.md)
- [Hardware report](../../../aegis-research/docs/109_PHASE1_37_LOCAL_APPLE_HARDWARE_REPORT.md)
- [Aggregate evidence](../../../aegis-observational/docs/phase137-evidence/hardware_aggregate.json)

## Pending on purpose

- Xcode.app: `XCODE_NOT_INSTALLED`
- Official Duo simulator and folded/unfolded checks: `OFFICIAL_DUO_SIMULATOR_UNAVAILABLE` / `NOT_PERFORMED`
- Swift XCTest, including archive population memory: not compiled (SwiftUI macro plugin)
- Accelerator execution: `ACCELERATOR_EXECUTION_NOT_MEASURED`
- Energy: `ENERGY_DIFFERENCE_INCONCLUSIVE`
- Private migration and personalized parity: `PRIVATE_ARTIFACT_MIGRATION_PENDING` / `NOT_PERFORMED`
- Physical iPhone, independent safety review, prospective validation: not performed

Portfolio RETAINED. Candidates FROZEN. Training, recalibration, and model promotion NONE. Production modifications NONE. Gate 1C `PROSPECTIVE_VALIDATION_PENDING`. Live observation `NOT_AUTHORIZED`. Treatment PROHIBITED.
