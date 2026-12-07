# Product Definition — Project Aegis v3.0

## Vision
Project Aegis v3.0 is a personalized, experimental machine learning research engine for **Trio** (Personal Use Only), operating strictly in offline research and observational shadow evaluation modes. Its default state is `OFF` (Disabled), and production insulin delivery modifications are strictly prohibited.

## Core Objectives
1. **Phase 0 (Bootstrap & Audit):** Establish mechanical safety locks on an isolated `aegis` branch, verify the Windows + local NVIDIA GPU Python 3.12 ML environment, and perform a memory-bounded streaming audit of Apple Health `export.xml` (verifying sources, units, timestamps, insulin/carb coverage, and CGM write delays).
2. **Phase 1 (Offline Python ML MVP):** Build a streaming XML-to-Parquet pipeline, bi-temporal causal leakage tests, PK/PD physiological baseline, short-horizon forecasting + longer-horizon risk/regime models, and chronological holdout evaluation on Windows + local GPU.
3. **Phase 2 (Aegis Shadow iOS App):** Build a standalone, read-only SwiftUI shadow app (`Aegis Shadow`) for iPhone Duo reading directly from on-device HealthKit, validated via GitHub Actions macOS CI and Core ML numerical parity checks.
4. **Phase 3 (Deferred):** Optional thin read-only Trio fork observational adapter only if HealthKit lacks critical internal Trio fields and Phase 2 proves sustained value.

## Non-Negotiable Safety Boundaries
- Never install, update, restart, or uninstall Trio on the owner's iPhone Duo.
- Never push commits or trigger workflows on the owner's Trio fork (`main` / Browser Build).
- Never modify Trio's therapy settings, active database, dosing algorithm, app identifiers, provisioning profiles, or App Group containers.
- Never commit, log, or upload personal health information (PHI), raw Apple Health exports, Parquet datasets, or personalized model weights.
- Honor every Hard Stop-Gate (`Gate 0`, `Gate 1`, `Gate 2`) for explicit owner review before advancing phases.
