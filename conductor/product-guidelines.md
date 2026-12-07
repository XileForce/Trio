# Product Guidelines — Project Aegis v3.0

## Clinical Safety & Privacy Posture
- **Zero PHI Exposure:** Never print, log, commit, or embed raw timestamps (`HH:MM:SS`), raw physiological values, device owner names, DOBs, or serials in terminal output, git commits, or documentation.
- **Anonymized Reporting:** Aggregate all audit metrics to counts, units, coarsened calendar dates (`YYYY-MM-DD`), latency quantiles, and scrubbed device labels (`<Owner>'s Apple Watch`).
- **Counterfactual Disclaimer:** Observational shadow accuracy under Trio's live closed-loop insulin delivery does not prove dosing safety or treatment efficacy.

## Engineering & Truthfulness Standards
- **Truthful Reporting:** Never fabricate passing tests, benchmarks, or native macOS/Core ML validation results. Report exact command outputs, sample sizes, and failure modes.
- **Milestone Tagging:** Tag every milestone report with one of: `COMPLETED`, `PARTIAL`, `BLOCKED`, `NATIVE_VALIDATION_REQUIRED`, or `AWAITING_OWNER_GATE`.
- **Phased Discipline:** Execute only the active phase and stop at each Hard Stop-Gate.
