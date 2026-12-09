# Phase 1.13 — Predictive Intelligence & Trio Complementarity Integrity

**Status:** Completed (Offline Observational Research Only; Zero Retraining)  
**Real Trio Complementarity:** `REAL_TRIO_COMPLEMENTARITY_NOT_MEASURED`

---

## 1. Predictive Intelligence Scorecard (`n = 560` new origins, `26,862` cells)
*(Computed via [intelligence.py](file:///C:/Github/Trio/aegis-research/ml_research/phase113/intelligence.py); cell-weighted and origin-weighted MAEs match within `0.01 mg/dL`)*
- **`calibrated_ensemble`:** `cell_mae = 27.9659`, `origin_mae = 27.9592`, `directional_acc = 84.33%` (`72.77%` @ 30m, `79.04%` @ 60m, `86.36%` @ 120m, `88.10%` @ 240m), `interval_coverage = 87.18%`, `interval_width = 116.3213`.
- **`contextual_lstm`:** `directional_acc = 85.19%` (`89.38%` @ 240m).
- **`lgbm_parent`:** `directional_acc = 82.10%` (`72.77%` @ 30m).

## 2. Circadian Performance Breakdown (`calibrated_ensemble`)

| Local Window | Origins | Cells | MAE | Bias | Large Error `>=50` Rate | Mean Disagreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Morning (`06:00–12:00`) | 128 | 6,129 | 23.4074 | +11.7271 | 8.58% | 9.9966 |
| Afternoon (`12:00–18:00`) | 144 | 6,912 | 27.2992 | -3.1212 | 8.62% | 14.8713 |
| **Evening (`18:00–22:00`)** | **96** | **4,608** | **40.8755** | **-28.7819** | **29.56%** | **15.4179** |
| Overnight (`22:00–06:00`) | 192 | 9,213 | 25.0417 | -10.5636 | 16.25% | 11.0802 |

## 3. Turning-Point Intelligence (Outcome-Defined Retrospective Labels @ 60m)
- `rising_level_off` (`n=24`): `60m MAE = 20.9781`, `bias = +4.3677`, `directional_agreement = 62.50%`
- `rising_fall` (`n=25`): `60m MAE = 30.5892`, `bias = +20.8716`, `directional_agreement = 76.00%`
- `falling_stabilize` (`n=16`): `60m MAE = 32.7167`, `bias = -25.0154`, `directional_agreement = 31.25%`
- `falling_rise` (`n=34`): `60m MAE = 44.0906`, `bias = -44.0906`, `directional_agreement = 44.12%`

## 4. Uncertainty & Disagreement Reliability
- Model disagreement (`|lgbm_parent - contextual_lstm|`) correlates positively with realized absolute error (`r = 0.4654`).
- Risk-vs-coverage selective MAE improves monotonically: `17.5970` (`25%` coverage, disagreement `<= 4.27`) -> `19.5852` (`50%`, `<= 9.44`) -> `22.5867` (`75%`, `<= 18.52`) -> `27.9659` (`100%`).

## 5. Internal LightGBM vs. LSTM Complementarity
- LightGBM leads at `30m` (`16.3597` vs `16.5822`) and `60m` (`23.3613` vs `23.8399`); LSTM leads at `240m` (`34.6415` vs `36.9982`, `65.83%` win rate).
- Equal `0.5/0.5` ensemble beats both parents at `30m` (`16.2279`), `60m` (`23.2904`), and `120m` (`30.6397`). Error correlation ranges from `0.8833` (120m) to `0.9450` (30m).

## 6. Repaired Hybrid Disposition
- `phase111_hybrid_repair_v1` masks `27` training-unavailable features (`15,120` holdout entries masked) and eliminates sentinel explosion (`0` non-finite outputs), but remains inferior (`32.3385` vs `27.9659` MAE) due to absent meal/insulin training history and negative bias (`-12.33`). Retained strictly as research evidence (`promoted = false`).

## 7. Trio Complementarity Integrity Corrections (Wave 5)
- [trio_complementarity.py](file:///C:/Github/Trio/aegis-research/ml_research/phase111/trio_complementarity.py) now verifies `compute_archive_sha256(records)` against `authorization_manifest["archive_sha256"]`, refuses mixed evidence classes, requires `native_forecast_generated_utc` on non-synthetic records, enforces per-target `outcome_available_utc` eligibility, compares full `asdict` records on duplicate checks, and requires `shared_cell_count > 0` before marking any archive measured.
