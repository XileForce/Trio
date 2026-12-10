# Specification — Phase 1.31 & 2AB: Frozen Representation Verification and Performance Handoff

## Objective
Verify the actual frozen Aegis forecasting portfolio (`206` retained LightGBM boosters, 4 short-horizon bundles/manifests, extended 72-feature graphs, contextual LSTM sidecar, composition & Method C) against the Phase 1.30 native contracts, audit integrated treatment masking & 25-slot raw boundaries, investigate the 97.45s tree initialization & archive-scaling bottlenecks, and produce a sanitized handoff for the next macOS track.

## Scope & Boundaries
- Offline verification only; zero new training, recalibration, reliability fitting, or model promotion.
- Zero production Trio, `aegis-observational/`, or `aegis-telemetry/` changes; zero Apple-native execution; zero private thresholds, leaves, or fitted coefficients in Git.
