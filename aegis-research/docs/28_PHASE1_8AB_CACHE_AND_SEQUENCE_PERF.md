# Phase 1.8A–1.8B cache provenance and sequence construction

Phase 1.8 Wave 1 hardens every cache and resume consumer, then replaces
the repeated causal sequence scan with shared indexes. Prior freeze
epochs and the Phase 1.5 Chronos-3 caches are not rewritten. Personal
arrays stay under `data_local/` and `models_local/`.

## 1. Sequence profile

The reference builder is `build_causal_sequences`. The optimized builder
is `IndexedSequenceBuilder` (`phase18_indexed_full_window_v1`). Both were
timed on the local processed history. Parity on these runs was an exact
float32 match (maximum absolute difference 0, NaNs matching NaNs).

Cold end-to-end, 48 forecast origins, context length 288, contextual
contract: reference 4.799 s, optimized 0.901 s, speedup 5.33×. That cold
time includes wearable indexing and the offset index.

After those indexes exist, the same 48 origins: reference 4.536 s,
optimized 0.206 s, speedup 22.1×. A warm provenance-cache read of the
resulting arrays is about 1.1× either way. The warm cache is checksum
plus array load, not sequence construction.

Exclusive stage seconds on 8 contextual origins at context 288. Child
timers are subtracted from their parents, so the columns sum to the cold
wall time.

| Stage | Reference (s) | Optimized (s) |
| --- | ---: | ---: |
| CGM indexing | 0.0109 | 0.0107 |
| Duplicate and revision resolution | 0.0012 | 0.0010 |
| Wearable indexing | 0.6884 | 0.5941 |
| Workout indexing | 0.0002 | 0.0002 |
| Treatment history | 0 | 0 |
| Calendar features | 0.0049 | 0.0046 |
| Time-zone handling | 0.5940 | 0.0654 |
| Availability filtering | 0.0632 | 0.0199 |
| Sequence slicing | 0.0005 | 0 |
| Python object creation | 0.0304 | 0.0273 |
| Numeric tensor assembly | 0.0031 | 0.0029 |
| Cache serialization | 0.0009 | 0.0009 |

Treatment history is zero on the contextual contract because that
contract does not build insulin or meal channels. A separate
contextual-treatment profile of 4 origins at context 96 spent 0.047 s
(reference) and 0.049 s (optimized) in treatment history, with maximum
absolute difference 0.

The reference cost that grows with the origin count is time-zone
handling: every origin rescans CGM offsets. The optimized path builds
one offset index and reuses it. Wearable indexing remains the main
one-time cost. It runs once per builder, not once per origin.

## 2. Optimized builder

`ml_research.phase18.sequence_builder` keeps one wearable index, one
workout index, and one CGM offset index. Each forecast origin is still a
full window from those indexes. The builder does not stitch a 300-second
suffix. Point-in-time deduplication looks back across the requested
context, so a short suffix can change a bin the suffix never sees.

A shorter context is not a tail slice of a longer window. Forecast
horizon does not enter the input tensor, so one context length serves
every horizon. CGM-only and contextual builds share the indexes. They do
not share a channel slice: a binned glucose value can be missing while
the contextual window still marks that bin observed, and the derived
minutes-since channel follows that mask. Glucose targets match.
Observation masks are contract-specific.

LightGBM feature matrices stay on their own builder. Sequence preparation
is shared across the neural contracts, not merged into that feature matrix.

Chunked memmaps live under `data_local/cache/phase18_sequences/`. A
finished file is reopened only when its provenance key and checksum
match. An interrupted run resumes completed chunks.

## 3. Parity and leakage

`tests/test_phase18_sequence_parity.py` compares the optimized tensors
with `build_causal_sequences` on synthetic rows and on a local history
sample. The synthetic cases cover delayed glucose, a visible revision,
duplicate samples, missing glucose, missing meals, a wearable interval
whose available time is after the event, a workout that becomes visible
only at a later origin, a time-zone offset change, a long context, a
shuffled origin order, an incremental row inserted in event order, and
memmap chunk boundaries. The local sample uses six origins spread through
the processed history at context 32 and one CGM-only origin at context 96.
The wearable preindex matches the reference stream on that history.

The shorter-context test uses a point-in-time chain: a higher-priority
reading just outside the short window suppresses the later reading in the
long window, and the short window keeps the later reading. The short
tensor matches the reference short window and is not the tail of the long
tensor. That is the bitemporal rule. One global series sliced across
origins would leak or erase a revision.

Maximum absolute difference on the profiled local batches and on the
parity tests is 0.

## 4. Cache consumers

`ml_research.phase18.cache_contract` is the only resume path added in
this wave.

| Consumer | Rule |
| --- | --- |
| Exact array load | Opens one `{cache_key}` pair. A missing key is stale. A bad checksum or a field mismatch is corruption. The directory is not scanned. |
| Partial or duplicate manifests | A query missing any provenance field raises. Two manifests with the same full contract raise. |
| Training checkpoint | Missing files are a miss. A weight hash mismatch is corruption. A changed wave, contract, objective, target mode, normalization, spec, train config, or source fingerprint is refused. |
| Optuna | The study name includes the identity of the data fingerprint, objective, search space, and family. Trials with no identity are not loaded. A changed identity opens a different study. Existing Phase 1.6 and Phase 1.7 study names are left in place and are not reused. |
| Historical incumbent | The source file is not rewritten. A seal stores the checksum, the full contract, and the origin vector. A later byte change is corruption. Sealing the same bytes to a second contract raises. |

Wave 3 no longer globs manifests. LightGBM component caches are addressed
by the hash of the saved model files. The ensemble cache is addressed by
the development-only NNLS weight hash. On the sealed Wave 1 cache, every
component file hash matches exactly one manifest. Recomputing that weight
hash from the stored float32 predictions does not match the hash written
from the original float64 fit, and the contextual ensemble has two
manifests. The loader raises instead of taking the first partial match.
The promoted Chronos checkpoint hash matches the promotion record, and
the 14-day holdout median loads from that full provenance key.

Phase 1.6 holdout files and the Phase 1.5 Chronos-3 Mini caches stay in
their original directories. A later read seals them under
`data_local/cache/phase18_incumbent/` and refuses the file if the bytes
or the contract change.

## Broader tensors

Stride-1 eligible origins at context 288 and horizon 48: 408,210.
The first eight eligible origins had a CGM-only versus contextual-prefix
maximum absolute difference of 0. An adversarial fixture still shows the
masks diverging, so the CGM-only tensor is stored as its own memmap
rather than sliced from the contextual file.

| Regime | Origins |
| --- | ---: |
| Trailing 60 days | 16,977 |
| Trailing 92 days | 26,094 |
| Trailing 183 days | 49,169 |
| Trailing 365 days | 95,589 |
| Development (train and calibration) | 329,654 |
| Holdout, stride 1 | 77,838 |
| Bounded 60-day stride 6 | 2,824, separate memmap |

The bounded lattice is not a subset of the stride-1 grid, so it is its
own memmap rather than an index. Horizon does not change these inputs.
Wave 2 can train and score these regimes by row index without rebuilding
the windows.
