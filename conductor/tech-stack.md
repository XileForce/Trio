# Technology Stack — Project Aegis v3.0

## Phase 0 & Phase 1 (Windows + Local NVIDIA GPU)
- **OS & Shell:** Windows 11 + PowerShell (`pwsh`)
- **Python Environment:** Python 3.12 (`uv` virtual environment at `aegis-research/.venv`)
- **Deep Learning & GPU:** CUDA-enabled PyTorch (`cu128` index, fallback `cu126`) on NVIDIA GeForce RTX 4060 (8188 MiB VRAM)
- **Data & Streaming XML:** `lxml` (`etree.iterparse` streaming), `polars`, `pyarrow`, `pandas`, `numpy`, `pyyaml`
- **Tabular & Classical ML:** `scikit-learn`, `lightgbm`, `xgboost`
- **Testing & Quality:** `pytest`, `pytest-cov`, `ruff`

## Phase 2 (Deferred until Gate 1 Approval)
- **iOS / SwiftUI:** Standalone `Aegis Shadow` Xcode project targeting iPhone Duo (`HealthKit` read-only, `Core ML`)
- **CI / Parity Validation:** GitHub Actions macOS runners (`coremltools` `.mlpackage` conversion & numerical parity suite)
