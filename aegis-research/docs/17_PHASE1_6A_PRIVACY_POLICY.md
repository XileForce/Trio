# Phase 1.6A privacy policy

Owner-authorized publication is limited to aggregate benchmark metrics.
The scanner in `ml_research/privacy.py` enforces the same split on staged
files and on personal output paths.

## Public artifacts

These classes may be committed:

- Aggregate model accuracy metrics
- Benchmark tables and model comparisons
- Aggregate contextual performance
- Aggregate controller-regime comparisons
- Aggregate event-level statistics
- Training and inference performance
- Architecture descriptions
- Engineering acceptance reports
- Owner-approved conclusions

## Private artifacts

These stay outside Git, under `data_local/`, `models_local/`, `exports/`,
or `apple_health_export/`:

- Raw exports
- Individual CGM, insulin, meal, and wearable readings
- Per-window prediction archives and identifiable event timelines
- Personalized physiological coefficients
- Personalized weights and adapters
- Private training caches
- Personal data fingerprints
- Credentials
- Device identifiers

Staged-file scanning rejects those classes by path, extension, filename,
and content. Personal writes must resolve inside a private root. A symlink
or `..` segment that lands on a tracked path is refused. Null bytes in a
path are refused.

Public pretrained checkpoints may be downloaded from verified sources.
Personal data is not uploaded to an external platform or to CI. Approved
aggregate reports already in Git are not rewritten by this policy.
