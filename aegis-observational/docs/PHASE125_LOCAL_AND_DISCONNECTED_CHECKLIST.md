# Phase 1.25 / 2V — private and disconnected validation

## Authorized Windows/WSL only: PENDING_LOCAL_EXECUTION

No private workspace was accessed in this phase. Do not transfer models, inputs, private timestamps, forecasts, caches, Python logs or raw test output to Devin or Git. Keep any reports in the trusted local environment; share only reviewed, non-identifying aggregate dispositions if authorized.

1. In the existing local checkout, confirm the intended revision and existing WSL dependencies. Keep the sealed epoch and existing freeze manifest read-only; work on isolated local copies of prediction caches for deliberate corruption tests.
2. Run the existing read-only `verify_research_freeze(..., verify_epoch_tree=True)` for the private receipt and sealed epoch. Match the pinned receipt hash, bound artifact inventory, component IDs, normalization identity, calibration and uncertainty lineage. See [Phase 1.21 evaluator and archive](../../aegis-research/docs/83_PHASE1_21_EVALUATOR_PARITY_AND_SHADOW_ARCHIVE.md).
3. Run the six regressions skipped on the synthetic host, from `aegis-research`, using the authorized local Python:

   ```sh
   python -m pytest -o addopts='' -q -ra \
     tests/test_phase123a_handoff_corrections.py::test_cached_eval_rejects_missing_origins_bg_and_tampered_intervals \
     tests/test_phase120a_eval_completion.py::test_immutable_freeze_rejects_overwrite_and_tampering \
     tests/test_phase120a_eval_completion.py::test_full_portfolio_new_export_eval_synthetic_e2e \
     tests/test_phase121_readiness_and_archive.py::test_new_export_eval_cached_and_report_modes_zero_inference \
     tests/test_phase121_readiness_and_archive.py::test_evaluator_parity_passes_on_workspace_models \
     tests/test_phase122_harness_and_archive.py::test_method_c_identity_check_and_cached_recalculation
   ```

4. Check existing private cached bundles in `evaluate-cached` mode in a local scratch copy: match the frozen hashes and IDs per horizon, exact embedded origin arrays, targets, prediction and uncertainty digests and availability. Confirm zero fits, recalibrations and inference calls in that mode. Classify unsupported legacy evidence as provenance-limited; never recreate missing metadata. See [Phase 1.23A corrections](../../aegis-research/docs/92_PHASE1_23A_APPLE_HANDOFF_CORRECTIONS.md).
5. Record individual pass/fail/skip and preserve freeze/cache hashes before and after. The full-portfolio regression may perform frozen inference over synthetic inputs; do not train, recalibrate or alter the frozen portfolio. If artifact verification fails or a test skips, record the local blocker without replacing private inputs with cloud fixtures.

## Future personalized native parity: NOT_PERFORMED

- Approve an isolated trusted Apple environment and authorize handling, retention and destruction of the minimum local artifacts. Keep private artifacts out of cloud development, telemetry, source control and shared diagnostics.
- Bind the exact sealed checkpoint, exporter, toolchain, package and manifest to the freeze receipt. Review artifact verification and tamper rejection separately from runtime acceptance.
- Reproduce the complete frozen tree feature streams and the contextual 19-channel values plus 19 masks at context 288: exact names/order, time-zone and causal cutoffs, availability, units, missingness, frozen normalization and output inverse transform. Neither the toy affine transform nor placeholder channels establish this.
- Verify component trajectories on identical trusted vectors; compare step/quantile outputs and abstention reasons. Verify ensemble weights, calibrated points and intervals, Method C coefficients/dependency receipts and valid masks, all in the agreed units. Cover short and extended horizons, partial inputs, boundaries, invalid artifacts, stable ordering and unavailable outputs. Preserve FP32 as reference; decide any lower precision separately after reviewing numerical and resource evidence.
- Verify sealed archives and reconciliation with outcomes in a separate artifact. Define numerical thresholds before running, retain model and run identities locally, and keep retrospective parity separate from prospective evidence.

## Future disconnected-device review: NOT_PERFORMED

- Obtain separate review and approval for a dedicated, disconnected research device; never install on the owner’s treatment device. Inspect target/signing entitlements, audit linkage and verify no HealthKit or pump communication, network egress, therapy controls or alerts.
- Verify protected storage and archive attributes and access while unlocked, locked, before first unlock, after reboot and following interrupted writes. Confirm available storage and behavior under denial, low disk, corruption and retention/deletion; check temporary files, exports, app switcher and backups.
- Measure cold/warm latency, resident and peak memory, CPU/accelerator attribution, thermal pressure and energy on the actual isolated hardware. Test cancellation/background/termination and recovery, confirm no partial snapshots are published, and set independently reviewed budgets.
- Review handling of missing data, invalid/unsupported models and protection failures. Keep collection and treatment disabled unless separately authorized. Neither successful simulator API writes nor app screenshots establish physical lock-state protection or on-device performance.
