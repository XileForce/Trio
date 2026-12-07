# Specification — Phase 0: Workspace Setup & Apple Health Data Audit

## Overview
Establish mechanical safety locks on an isolated local `aegis` branch, bootstrap an isolated Python 3.12 + CUDA PyTorch research environment under `aegis-research/`, and build a memory-bounded streaming parser (`iterparse`) to audit `export.xml` without loading the DOM into memory or exposing PHI.

## Functional Requirements
1. **Mechanical Isolation:**
   - Dedicated local branch `aegis` with `origin` and `upstream` push URLs set to `DISABLED`.
   - Strict `.gitignore` in both repository root and `aegis-research/` blocking `.venv/`, `data_local/`, `exports/`, `models_local/`, `apple_health_export/`, `*.xml`, `*.zip`, `*.parquet`, `*.csv`, `*.sqlite`, `*.db`, `*.pt`, `*.pth`, `*.onnx`, `*.mlmodel`, `*.mlpackage`.
   - Zero modifications to Trio production Swift/Xcode/Fastlane/workflow files.
2. **Python 3.12 + CUDA PyTorch Environment:**
   - Isolated `.venv` using Python 3.12 via `uv`.
   - Pinned lockfiles (`uv.lock` and `requirements.lock.txt`).
   - Verified `pytest` and `torch.cuda.is_available() == True` on local RTX 4060.
3. **Streaming Apple Health Audit (`ml_research/audit_health_export.py`):**
   - Streaming `lxml.etree.iterparse` with immediate element cleanup (`elem.clear(keep_tail=False)` and sibling pruning). Zero DOM `parse()` calls.
   - Supports `.xml` and `.zip` inputs; ignores `export_cda.xml`.
   - Audits Blood Glucose, Insulin Delivery (`HKMetadataKeyInsulinDeliveryReason`), Carbohydrates & Nutrition, and Wearable Context (`Workout` + `WorkoutStatistics`, `HeartRate`, `ActiveEnergyBurned`, `StepCount`, `SleepAnalysis`).
   - Computes per-source counts, units, coarsened date spans (`YYYY-MM-DD`), `creationDate - startDate` write-delay percentiles, pairwise CGM source overlap/duplication, and gap counts.
   - Scrubs owner names from `sourceName` and emits zero raw timestamps (`HH:MM:SS`) or PHI.
4. **Deliverables & Gate 0:**
   - `aegis-research/docs/00_ENVIRONMENT_CHECK.md`
   - `aegis-research/docs/00_HEALTH_EXPORT_AUDIT.md`
   - Stop at Gate 0 (`AWAITING_OWNER_GATE`).

## Out of Scope
- Any Phase 1 Parquet conversion, feature engineering, PK/PD baseline, or ML training.
- Any Phase 2 Swift/SwiftUI, Core ML, or GitHub Actions workflow changes.
