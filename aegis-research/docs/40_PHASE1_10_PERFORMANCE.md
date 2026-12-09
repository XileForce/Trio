# Phase 1.10 Wave 1 performance

Wave 1 measures the research loop and removes repeated work that does not change a forecast. The frozen ensemble is not retrained. The feature decision stays `RETAIN_EXISTING_FEATURE_SET`. Rare events stay `INSUFFICIENT_EVIDENCE`. Gate 1C stays `PROSPECTIVE_VALIDATION_PENDING`. The retained contract is unchanged: LightGBM with 72 features, LSTM `lstm_typed_step_v1`, context 288, 19 channels plus 19 masks, packed width 38, 48 steps, 31,177 parameters, weights 0.5/0.5. Context 144 stays rejected.

Profiles use synthetic fixtures. Personal exports, personalized weights, and prior freeze epochs are not read or rewritten for timing.

## 1. Machine

| Item | Value |
| --- | --- |
| OS | Windows 11 10.0.26300 |
| CPU | AMD64 Family 25 Model 97 Stepping 2, 24 logical CPUs |
| Python | 3.12.12 |
| NumPy | 2.5.5 |
| PyTorch | 2.11.0+cu128 |
| GPU | NVIDIA GeForce RTX 4060 |
| VRAM at the batch decision | 17.73 MB allocated, 42.0 MB reserved, 7006.0 MB free, 8187.5 MB total |
| Thread policy | Budget 22. BLAS, LightGBM, and PyTorch each get 7. Tests stay at 1 worker. |
| Precision | fp32 weights. bf16 autocast only when the existing AMP check accepts it. |

A `nvidia-smi` sample taken after the profile had finished was 1% GPU utilization and 4229 MB memory used. That sample is not the peak during a kernel. The batch decision uses the VRAM reading above, taken before the timed inference.

The shared thread policy is not applied at import, and it does not change the thread count stored in a frozen LightGBM booster. A 512-by-512 matrix product was fastest at 2 threads in one noisy sweep (0.0026 s) and at 8 threads in an earlier sweep (0.0032 s). That product is not the policy. The policy exists so the three libraries do not each take all 24 cores.

## 2. Leaderboard

Wall time is one timed call after a warmup. CPU time is process time. RSS is the process resident set. Cumulative fraction is the share of this table, not of a personal training run. Nothing in the table retrains a frozen epoch.

| Stage | Seconds | CPU s | RSS MB | Cumulative fraction |
| --- | ---: | ---: | ---: | ---: |
| Event matching, reference scan | 1.7252 | 1.7188 | 615.9 | 0.7491 |
| LSTM train, pack each batch | 0.2041 | | 2022.0 | 0.8378 |
| LSTM train, indexed packs | 0.1935 | | 2022.0 | 0.9218 |
| Inference, batch 256 reference | 0.0500 | | 2022.0 | 0.9435 |
| Synthetic ingest, 1 day | 0.0304 | | 644.3 | 0.9567 |
| Inference, probed batch 1024 | 0.0205 | | 2022.0 | 0.9656 |
| Bootstrap, fresh draws | 0.0185 | 0.0156 | 617.9 | 0.9736 |
| Bootstrap, reused draws | 0.0152 | 0.0156 | 618.8 | 0.9802 |
| Ensemble mix | 0.0146 | 0.0156 | 618.9 | 0.9866 |
| Event matching, indexed | 0.0094 | 0.0000 | 615.9 | 0.9907 |
| LightGBM fixture, 30 rounds | 0.0085 | 0.1094 | 651.1 | 0.9944 |
| Features, 40 synthetic cutoffs | 0.0056 | | 644.3 | 0.9968 |
| NumPy save and load, 200,128 bytes | 0.0034 | 0.0000 | 618.9 | 0.9983 |
| 48-step residual calibration | 0.0033 | 0.0156 | 618.9 | 0.9997 |
| SHA-256 of 200,000 float32 values | 0.0004 | 0.0000 | 618.9 | 0.9999 |
| JSON report write | 0.0003 | 0.0000 | 618.9 | 1.0000 |

The event fixture is 20,000 origins, a positive label on every fifth origin, and 2,500 episodes. Before this change, that same scan took 1.6972 s. The reference function kept in tree is that scan. Indexed matching is 0.0094 s.

The LSTM fixture is 512 synthetic rows, context 288, hidden size 64, six channels, two epochs, batch 256. Both sides use the same optimizer, loss, seed, and early-stopping rule. The indexed side reads a pack built once. A cold one-epoch run of 768 rows, measured before this change and including startup, took 2.03 s. That is a different measurement from the 0.20 s rows above.

Inference is 8,192 packed windows. The reference is the blocking batch-256 loop. The fast path is the steady call after a probe that bit-matches batch 256 and keeps the fastest of 256, 512, 1024, and 2048 under the VRAM cap. This machine selected 1024. A cold call that forced 1024 on 4,096 rows, without that probe, was slower than batch 256 (0.0316 s versus 0.0237 s), which is why the production path does not take the largest batch that fits.

The prediction-cache probe on an empty directory recorded 1 miss, then 1 hit, then 1 invalidation when the median checksum was replaced. Hashing that bundle is included in the cache tests, not in the table above.

## 3. Targets

| Target | Result | Why |
| --- | --- | --- |
| 2× on the event scan | Hit, 183.5× | The reference walks every episode for every origin. The indexed path binary-searches the episode window and keeps the same claim rule. |
| 2× on batch inference | Hit, 2.44× on 8,192 windows | 0.0500 s at batch 256 versus 0.0205 s at the probed batch of 1024. Outputs match the reference, including NaNs. A pre-change call of 1,024 windows at batch 256, including moving the module back to the CPU, took 0.2989 s. That teardown is not in the 0.0205 s row. |
| 2× on LSTM training | Missed, 1.055× | On this fixture the step is the LSTM, not the pack. Batch size, learning rate, seed, pinball loss, and early stopping are unchanged. A semantic change would be a separate config. Packs larger than 2 GiB are not materialized inside the training process, so a full history still packs each batch. |
| 2× on bootstrap | Missed, 1.22× | The reference was already a vectorized elapsed-time block bootstrap. Reusing masks, residuals, and draws saves 0.0033 s across three paired comparisons. Block length, count, level, and seed are unchanged. There is no IID substitute. |
| Warm report under 30 s | Hit for the synthetic writer | The JSON write is 0.0003 s. That is not a report over a personal history. |
| Warm historical evaluation under 60 s | Not measured | Scoring the frozen epoch again would repeat a prediction this wave is not allowed to redo. The 0.0205 s inference row is a synthetic stand-in, not that evaluation. |
| Unchanged-model validation under 5 min | Hit | Gate 1A finished in 49.8 s with overall PASS. |
| No redundant train or predict | Hit on the stage graph | A report-only config change does not run training. A metric-only change does not run predictions. A challenger change does not rerun the incumbent. Resume starts at the first invalid stage. Dry-run executes nothing. |

## 4. Stages and tiers

The stage order is source snapshot, causal prep, features and sequences, partitions, training, predictions, ensemble, calibration, evaluation, then acceptance. Each slot records its inputs, dependency ids, config, output hash, status, and runtime. Acceptance runs only when the caller sets tier D. Requesting acceptance from another tier raises before any stage runs. A single stage whose upstream is invalid refuses to run and asks for a resume.

| Tier | What it does | Budget | Measured |
| --- | --- | ---: | ---: |
| A | Smoke cache and stage graph, 32 synthetic rows | 30 s | 0.0504 s, hit |
| B | Same path, 128 synthetic rows | 60 s | 0.0624 s, hit |
| C | Score a warm bundle. Does not train. | 60 s | 0.0023 s, hit, cache hit 1 |
| D | Stage graph with acceptance allowed | Acceptance only | 0.0115 s, acceptance ran |

Tier D in the library is the permission to run the acceptance slot. The command-line `--acceptance` flag is rejected unless the tier is D, and only that flag launches Gate 1A. Tiers A through C cannot accept a model.

The command-line runner can execute one stage, the affected downstream stages, a resume, a cache inspect, a dry run, a cold run, or the synthetic profile. The profile writes its JSON under the caller's root and is not part of the git tree.

## 5. Prediction cache

A published bundle is a manifest, a median array, and a quantile array. The identity binds model id, architecture, ordered contract, data fingerprint, preprocessing id, normalization, ordered-origin hash and count, partition, missing-context scenario, precision, implementation version, dependency versions, and the horizon/quantile contract. Origin times are hashed and are not stored. The manifest carries `median_sha256`, `quantiles_sha256`, and `metadata_sha256`. A missing checksum is invalid. Shape, dtype, and little-endian byte order have to match the manifest. The three files appear together when the directory is renamed into place. A directory with arrays and no manifest is not a hit. Two writers take an exclusive lock; a second writer with different bytes for the same key conflicts rather than mixing the files. An interrupted partial directory is not loaded.

Legacy loaders are a different contract. The Wave 3 array loader still treats a missing sidecar as present, so an existing resume does not rescore a frozen run. Those arrays stay unverified. Promoting one requires the full identity and a checksum, and the promotion copies into the new cache. It does not edit the legacy file. A path that names a freeze epoch, a Chronos cache, or a prior phase cache is refused.

The cache tests cover cold and warm parity, a missing key, different weights with the same shape, origin order, feature order, preprocessing, normalization, the same row count with different data, a missing checksum, a corrupt checksum, an interrupted write, concurrent writers, a median/quantile row mismatch, precision, canonical dtype, the legacy loader's missing sidecar, and a frozen-epoch path. All of those tests passed.

## 6. What the speedups do not change

Event matching still uses the same claim key: episode rank, then absolute distance, then index. False alarms are still hits minus the pre-onset, at-onset, and during-episode counts.

Conditioned LightGBM prediction batches horizon rows instead of calling the booster once per step. The booster is row-independent, and the parity test compares the batched result with the old loop. Frozen booster threads are not rewritten.

Training still uses batch 256, AdamW, pinball loss, the caller's learning rate and seed, and the same early-stop comparison of validation loss plus 1e-6. The per-step loss is still read with a host sync so that comparison does not move. Indexed packs call the existing pack function once per unique row. Inference may use a larger batch only after the values match the batch-256 reference on a prefix. CPU inference stays at batch 256.

Score summaries reuse the residual matrix, subgroup masks, and bootstrap index draws. The elapsed-time method name stays `elapsed_time_blocks`. Each draw key uses a fresh generator at the caller's seed, which is the same sequence the previous paired helper produced for that key.

## 7. Verification

Commands ran from `aegis-research` with the project virtualenv. Pins were not changed.

| Check | Result |
| --- | --- |
| `ruff check` | Pass |
| Full pytest | 324 passed, 5 skipped, 0 failed, 117.17 s |
| Cache tests | Pass, including the list in section 5 |
| Gate 1A | PASS in 49.8 s. Domains: privacy enforcement, leakage tests, cache correctness, insulin quality, manifest validation, artifact roundtrip, Trio isolation. |

The five skips are the existing guards for a missing local history, a missing personalized epoch, and a native or mobile export that this host does not run. Tolerances were not widened.

Gate 1A wrote its evidence under `data_local/reports/phase16_gate1a/`. That file is not committed. It records parent `34bbe6c2825a607f3eecc4b311adbd92c0b8a372` because the evidence run happened before this wave's commit. The working tree under test was this wave.

`git diff` against `Trio/`, `LoopKit/`, `TrioTests/`, and `.github/` is empty. No personalized array, weight file, or per-origin prediction is in the commit.
