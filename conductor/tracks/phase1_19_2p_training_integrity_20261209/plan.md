# Execution Plan — Phase 1.19 & 2P

- [x] **Wave 1:** Audit `tabular.mmap` materialization, assess Phase 1.18 impact, and establish verified materialized population.
- [x] **Wave 2:** Implement causal 125-feature reconstruction (`causal_features_125.py`), verify historical parity, and add adversarial tests.
- [x] **Wave 3:** Implement fail-closed Glooko v4 cache & causal coverage (`glooko_v4_causal.py`) + adversarial tests.
- [x] **Wave 4:** Build truthful 5-mode `run_phase119.py` (`prepare`, `fit`, `predict`, `evaluate`, `report`), run corrected bolus experiment, and produce complete horizon-level portfolio leaderboard + specialization/diversity diagnostics.
- [x] **Wave 5:** Audit `reliability_method_c_v2` provenance and 19-channel `context_avail_frac` semantics (`audit_reliability.py`).
- [x] **Wave 6:** Add cache/mode/portfolio unit tests (`test_phase119_cache_and_modes.py`).
- [x] **Waves 7–8:** Run full validation (`ruff`, `pytest`, `swift test` x2, `execute_gate1a`, isolation), publish docs `75`–`78`, mark track `[x]`, and commit on `aegis`.
