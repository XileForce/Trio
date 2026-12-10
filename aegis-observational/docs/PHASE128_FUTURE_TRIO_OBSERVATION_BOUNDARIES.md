# Future Trio observational integration — design only

Phase 1.28 does not add any production registration, data adapter, entitlement,
runtime hook or collection. The stand-alone synthetic simulator harness is a
verification tool, not a new product. No decision to ship or collect is implied.

## Ownership and dependency direction

The research package owns schema validation, synthetic causal transforms,
point-only graph and Core ML adapters, ensemble/calibration/reliability arithmetic,
missingness, and immutable archive verification. The app shell and synthetic
fixtures are not reusable product layers. Any future candidate package should
keep those dependencies pointing from a research-only caller toward pure
computation and never back into Trio's runtime, pump, settings, upload,
notification or treatment modules. Review the entire dependency graph and
entitlements before allowing it onto any device.

Read-only inspection of the baseline identified sites to **exclude**, not
integration points:

| Production source | Current responsibility | Boundary |
|---|---|---|
| `Trio/Sources/Application/AppDelegate.swift` | Launch crash reporting, foreground telemetry and remote control notifications | Do not piggyback lifecycle, telemetry, push or background callbacks. |
| `Trio/Sources/APS/DeviceDataManager.swift` | Pump/CGM manager lifecycle, BLE heartbeat, pump update and loop recommendation | No subscription, calls, or shared queue on this path. |
| `Trio/Sources/APS/APSManager.swift` | Determine and enact basal/bolus | No forecast input to this path, no recommendation and no fallback. |
| `Trio/Sources/APS/Storage/GlucoseStorage.swift` | Production glucose ingest, storage and updates | Do not introduce observation at ingest, observer callbacks, or writes to the production store. |

Trio is the sole owner of all treatment behavior. A separate research owner
would run consent, retention, review, revocation and export. Operational UI,
notifications, dosing logic, device communication and live sampling are outside
this proposal. First validate offline with synthetic fixtures; personalized
validation, if separately authorized, stays in the owner's controlled environment.

## Candidate data boundary for review

Use immutable and versioned copies only after explicit authorization. A
retrospective research input must identify its units, time zone and UTC offset
provenance, event and data-availability times, prediction origin and input
cutoff, missingness, deduplication rules, channel or feature ordering, and model
and normalization identities. An unavailable measurement stays unavailable.
Revisions cannot silently replace what was visible at the origin; reconcile
outcomes separately after prediction. Do not pass production object graphs,
callbacks, managers or mutable store handles across the boundary.

Research publication would require data minimization, protected local storage
in its own container, cancellation/atomicity, an independent offline integrity
check, explicit consent and review of every disclosure, expiring retention and
deletion, and a user-initiated export with no network background path. Do not
reuse Trio telemetry, sharing or device communications. Archive checksums
detect corruption, not authorship or de-identification. A production-adjacent
review must establish access controls, fixture/checkpoint provenance, replay
protection, third-party exposure, consent withdrawal, and failed/partial
export behavior before testing on authorized disconnected hardware.

## Lifecycle, merge maintenance and gates

Research cannot block or alter Trio startup, foreground/background operation,
loop scheduling, resources needed for treatment, app updates or storage
migrations. Use a separately built, tested and signed research environment;
validate cancellation, lock protection, unavailable resources, restart,
low-space and contention failures there. Neither simulator timings nor file
protection write success establishes physical lock-state safety. Before any
integration proposal, agree on ownership, a separately reviewable package
boundary and dependency allowlist, periodic upstream merge and regression
checks, capability removal and rollback plans, and a no-treatment/no-live-data
review that remains mandatory across merges.

Open requirements: exact owner-side frozen model/feature/normalization,
calibration and Method C verification; independently reviewed research/privacy
protocol and disconnected-device safety check; prospective validation (Gate
1C); no interference verification; independently scored Trio complementarity.
No live observation, no live data adapters, no HealthKit collection or writes,
no pump communication, and no treatment authority.
