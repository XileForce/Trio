# Specification — Phase 1.20 & 2Q: Research Freeze and Independent Evidence Readiness

**Branch:** `aegis`  
**Reviewed Baseline:** `cf4fe3ff05c3a1657b3dcbe7c70e88295e06189a`  
**Operating Mode:** Offline research consolidation & freeze only. Zero new glucose-model training, zero new reliability training, zero production Trio changes, `Gate 1C` pending, treatment prohibited.

## Scope
1. **Wave 1:** Reconcile Phase 1.17 vs 1.19 bolus-context decision rules (`EXPLORATORY_SIGNAL_RETAINED_FOR_INDEPENDENT_EVALUATION`) and preserve `phase119_arm_b_v1` and `phase119_arm_c_v1`.
2. **Wave 2:** Complete prepared-cache verification (`bol_300`, `bol_560`, `mat_mask`, source/contract bindings), model-cache config/early-stopping/runner identity, prediction-cache expected model/horizon/split/shape checks, and retained reference archive provenance.
3. **Wave 3:** Clarify Glooko v4 retrospective coverage assumptions (`548` CGM-only days), enforce fresh-dir parsing in `regenerate_verified_glooko_cache_v4`, and fix reliability fitting cohort (`cal_rows[sel]`).
4. **Waves 4–5:** Create consolidated research freeze manifest (`A–G`), separate retrospective (`14d/20-block`) vs prospective (`28d/50-block`) protocols, `EvaluationHistoryRegistry`, and reusable `new_export_eval.py` (`READY_AWAITING_NEW_OBSERVATIONS`).
5. **Waves 6–7:** Preserve zero-fit/zero-redundant-inference modes, measure batch scaling, add targeted tests, run full validation, publish `docs/79`–`81`, and commit on `aegis`.
