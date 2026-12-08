# Phase 1.6 research framework

Observational research only. Nothing in this package promotes a model
into treatment, and shadow forecasts are paired alternatives under the
policy Trio already followed. They are not counterfactual treatment outcomes.

## Registry

`ml_research.phase16` registers the Phase 1.5 incumbents: persistence,
damped linear trend, RidgeAR, direct LightGBM, hybrid LightGBM, the
LightGBM ensembles, Chronos-3 Mini zero-shot, and the LightGBM plus
Chronos ensembles. Each entry stores the 13 metadata fields in
`REGISTRY_METADATA_FIELDS`.

Wave 2 adds a Tier A, B, or C challenger with
`ResearchModelRegistry.register_challenger`. Endpoint scoring goes through
`evaluate_endpoints`, which calls the existing forecast metrics. A new
family does not require a new branch in that function.

`cgm_lsm` is `BLOCKED`. `gluformer_nature`, `glucofm_google`, and
`timesfm_3_0` are `DEFERRED`. Each stores a blocker reason, and `build`
refuses to train them. `chronos_3_tiny`, `chronos_3_small`,
`chronos_3_base`, `chronos_2_small`, `chronos_2_base_120m`,
`lstm_compact`, and `patchtst_compact` are reserved Tier A schema slots.
They are `DEFERRED` until a trainable factory replaces that slot.

Optional TCN and GRU references stay registered as references. Their
existing sequence code is unchanged.

## Trajectories

Five-minute paths cover 30, 60, 120, 180, and 240 minutes, at most 48
steps. `joint_sequence` is allowed only when `validated_joint` is set.
`independent_endpoints` scores the steps that were actually predicted.
`recursive_rollout` and `naive_interpolation` return `UNVALIDATED`.

## Native observations and archives

`aegis.native_obs.v1` is an optional read-only contract. Missing,
unknown, unsupported, delayed, and withheld values are not stored as zero.
A real zero uses `observed_zero`.

`aegis.archive.v1` is the shared archive. The synthetic fixture is
`tests/fixtures/synthetic_archive_v1.json`. The offline pipeline validates
the document, links matured outcomes without editing forecasts, compares
native and experimental forecasts, builds chronological examples, and
freezes a reviewed candidate on an untouched partition.

## Tiers and dependencies

`configs/phase16_tiers.yaml` sets Tier 0 through Tier 5. Tier 5 stays
`UNVERIFIED` until a frozen future export exists. Reuse of Phase 1.5
Chronos forecasts is verify-on-read. Those files are not rewritten.
LightGBM forecast matrices are not claimed as reusable caches.

Python extras in `pyproject.toml` separate core tabular ML, sequence
models, foundation models, fine-tuning, and mobile conversion. Native
Swift testing is documented in `requirements-swift.txt` and is not a
Python extra. The working `.venv` is left as the full research environment.

## Gate 1A

`scripts/run_gate1a_evidence.py` executes the seven Gate 1A domains and
writes evidence under `data_local/reports/phase16_gate1a/`. A domain is
`PASS` only after a zero exit code. Missing evidence stays `UNVERIFIED`.
