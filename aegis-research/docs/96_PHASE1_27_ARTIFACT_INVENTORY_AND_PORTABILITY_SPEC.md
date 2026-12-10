# Phase 1.27 — Private Artifact Inventory, Profiles & Reproducibility Spec

**Phase:** 1.27 & 2X (`aegis` branch, baseline `863b30bfbafb3d5f243d468c8a6ef9fb5c2661ec`)  
**Backend:** `restic 0.20.0 compiled with go1.27.4 on windows/amd64` (Windows-native; no WSL or macOS required)

## 1. Private Artifact Inventory Summary

All private artifacts remain local and gitignored. No raw health records, passwords, or personal timestamps are published.

| Category | Classification | Files | Logical Size |
|---|---|---:|---:|
| `aegis-research/models_local` | Mixed frozen & legacy | 4,457 | 1.936 GiB (`2,078,983,686` B) |
| `aegis-research/data_local/cache` | Regenerable (except 2 bound files) | 28,831 | 20.334 GiB (`21,833,842,082` B) |
| `aegis-research/data_local/freeze` | Irreplaceable frozen (`phase15_epoch`) | 90 | 15.43 MiB (`16,174,546` B) |
| `aegis-research/data_local/models` | Irreplaceable frozen (Arm B/C/N, Method C) | 52 | 17.64 MiB (`18,493,789` B) |
| `aegis-research/data_local/processed` | Regenerable from raw | 9 | 47.03 MiB (`49,312,393` B) |
| `aegis-research/data_local/processed_v2` | Pinned evaluation snapshot | 11 | 47.10 MiB (`49,384,101` B) |
| `aegis-research/data_local/processed_glooko_v2` | Regenerable from raw | 10 | 48.88 MiB (`51,250,057` B) |
| `aegis-research/data_local/phase114_real_eval` | Irreplaceable frozen eval archive | 34 | 14.49 MiB (`15,192,173` B) |
| `aegis-research/data_local/phase119_predictions` | Irreplaceable frozen eval archive | 60 | 4.80 MiB (`5,031,590` B) |
| `aegis-research/data_local/reports` | Irreplaceable registry & manifests | 99 | 2.74 MiB (`2,876,788` B) |
| `apple_health_export` | Irreplaceable raw source | 227 | 3.115 GiB (`3,344,914,587` B) |
| `glooko_export` | Irreplaceable raw source | 12 | 17.41 MiB (`18,254,575` B) |
| `aegis_shadow_export` | Absent | 0 | 0 B |

## 2. Backup Profiles (Deduplicated via Restic)

1. **`frozen_portfolio`** (`14` root paths, `478` files, `111.58 MiB` / `116,995,204` B):  
   Minimum complete set to verify and restore the retained frozen portfolio: all 41 bound freeze files (including the 2 bound `data_local/cache/phase19_wave2/` files), `models_local/phase19_baseline_epoch`, `models_local/frozen_phase1_3`, `data_local/freeze/phase15_epoch`, `data_local/models/{phase119_arm_b_v1,phase119_arm_c_v1,phase119_arm_n_v1,reliability_method_c_v2}`, `phase120_research_freeze_manifest_private.json`, `evaluation_history_registry_private.json`, `processed_v2`, `phase114_real_eval`, and `phase119_predictions`.
2. **`source_data`** (`9` root paths, `375` files, `3.281 GiB` / `3,522,937,071` B):  
   `apple_health_export/`, `glooko_export/`, `data_local/processed*`, and `data_local/reports/` manifests.
3. **`complete_workspace`** (`73` root paths, `5,516` files, `8.494 GiB` / `9,120,452,767` B):  
   `frozen_portfolio` + `source_data` + remaining non-cache `models_local/` and `data_local/` (excluding the 20.33 GiB regenerable `data_local/cache/` unless `--include-regenerable-cache` is passed).

## 3. Windows Dependency Reproducibility Specification

Do **not** copy `.venv/` between machines. Recreate on the target Windows machine via `uv`:

- **Work PC (validated):** `Windows-11-10.0.26300-SP0`, Python `3.12.12`, `numpy 2.5.5`, `lightgbm 4.7.0`, `torch 2.11.0+cu128`, `polars 2.2.0`, `pyarrow 26.0.1`, `scikit-learn 1.9.1`, `NVIDIA GeForce RTX 4060`.
- **Target/Gaming PC note (Python 3.13.9):** `pyproject.toml` pins `requires-python = ">=3.12,<3.13"` for exact work-PC lockfile parity; on another Windows PC, `uv sync` installs Python `3.12.x` automatically via `uv` managed toolchains. GPU/CUDA is **not** required for artifact restoration or CPU verification (`portfolio_and_contract_audit.py` runs on CPU in ~`11.7 s`).

## 4. Phase 1.26 Bounded Audit Corrections & Native Handoff

- **Arm C 7-feature verification:** `portfolio_and_contract_audit.py` now asserts exact ordered equality `arm_c_meta["feature_names"][125:] == list(BOLUS_FEATURE_NAMES)`.
- **Finite coverage guard:** `_parity()` now requires `n_finite_both > 0` and `finite_coverage_ratio >= 0.99`.
- **Method C separation:** Bounds validation (`1536` cells, `ordered_bounds`, `frozen_floor_positive`) is reported separately from `method_c_historical_parity` (`NO_HISTORICAL_REFERENCE_ARRAY_AVAILABLE`).
- **Archive conflict test:** Constructs two individually valid records (each verified independently) with the same `record_id` before asserting conflict rejection.
- **Cached scorecard scope:** Explicitly labeled `scratch_reproducibility_replay`.
- **Privacy redaction:** Exact boundary timestamp removed from `docs/93` and `docs/94` (noting Git history is not rewritten).
- **Native handoff:** Phase 1.26 compatibility matrix and Swift apps remain untouched; no Apple-native execution performed.
