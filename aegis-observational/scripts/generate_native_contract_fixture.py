"""Create source-backed Phase 1.28 fixtures. No fit or private inputs."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "aegis-research"))

from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.phase115.reliability_estimator import DisagreementReliabilityArtifact
from ml_research.phase17.e2e_restoration import synthetic_tables
from ml_research.phase17.neural_data import apply_channel_stats, observation_mask, pack_typed
from ml_research.phase17.typed_channels import roles_for
from ml_research.phase18.lightgbm_broad import masked_feature_contracts
from ml_research.phase18.restoration import apply_frozen_calibration, blend_equal
from ml_research.phase18.sequence_builder import build_optimized_sequences
from ml_research.phase19.graph import booster_from_text, predict_blend, predict_components

REFERENCES = [
    "features.build_feature_matrix", "availability.resolve_point_in_time_cgm",
    "phase18.lightgbm_broad.masked_feature_contracts", "phase18.sequence_builder.build_optimized_sequences",
    "phase17.neural_data.observation_mask/apply_channel_stats/pack_typed",
    "phase17.typed_channels.roles_for", "phase19.graph.predict_components/predict_blend",
    "phase18.restoration.blend_equal/apply_frozen_calibration",
    "phase115.reliability_estimator.DisagreementReliabilityArtifact.predict_uncertainty",
]

CAUSAL = (
    "bg_now cgm_age_sec bg_delta_5m bg_delta_15m bg_roc_5m bg_roc_15m bg_accel_15m "
    "bg_mean_30m bg_std_30m bg_min_60m bg_max_60m bg_mean_3h bg_std_3h bg_mean_24h bg_std_24h "
    "cgm_count_1h cgm_count_6h local_hour_sin local_hour_cos dow_sin dow_cos "
    "is_overnight_00_06 is_tz_shift_recent_24h is_post_gap_warmup is_anomalous_jump"
).split()


def finite(array):
    a = np.asarray(array)
    if a.ndim == 0:
        return a.item() if np.isfinite(a) else None
    return [finite(row) for row in a]


def observations():
    dst = datetime(2025, 3, 9, 10, tzinfo=timezone.utc)
    midnight = datetime(2025, 3, 10, 7, tzinfo=timezone.utc)
    zone = ZoneInfo("America/Los_Angeles")
    rows = []
    offsets = {}

    def add(when, amount, lag=0, priority=2, shift=False):
        local = when.astimezone(zone)
        event = int(when.timestamp())
        offsets[event] = int(local.utcoffset().total_seconds() / 60)
        rows.append(dict(event=event, available=event + lag, glucose=amount, priority=priority,
                         localHour=local.hour + local.minute / 60, day=local.weekday(), timeZoneShift=shift))

    for i in (-8, -7, -6, -4, -3, -2, -1, 0, 1, 2, 3):
        add(dst + timedelta(minutes=i * 5), 120 + i, shift=(i == 0))
    add(dst - timedelta(minutes=5), 166, 480, 1)
    add(dst - timedelta(minutes=5), 200, 0, 5)
    add(dst - timedelta(minutes=25), 103, 1860, 1)
    add(midnight - timedelta(minutes=5), 126)
    add(midnight, 126)
    add(midnight + timedelta(minutes=5), 132)
    rows = rows[::2][::-1] + rows[1::2]
    ordered = sorted(rows, key=lambda row: row["event"])
    src = dict(event_utc=[r["event"] for r in ordered], available_utc=[r["available"] for r in ordered],
               glucose_mgdl=[r["glucose"] for r in ordered], source_priority=[r["priority"] for r in ordered],
               source_name=["synthetic"] * len(ordered), local_hour=[r["localHour"] for r in ordered],
               day_of_week=[r["day"] for r in ordered], is_tz_shift=[r["timeZoneShift"] for r in ordered],
               utc_offset_min=[offsets[r["event"]] for r in ordered])
    tables = synthetic_tables(0)
    tables["cgm_raw"] = src
    origins = np.array([int(dst.timestamp()) + m * 60 for m in (-60, -10, -5, 0, 3, 7, 15)] +
                       [int(midnight.timestamp()) + m * 60 for m in (-5, 0, 5)], dtype=np.int64)
    return tables, rows, origins


def stump(names, split, threshold, left, right):
    tree = (
        f"Tree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature={split}\nsplit_gain=1\n"
        f"threshold={threshold}\ndecision_type=10\nleft_child=-1\nright_child=-2\n"
        f"leaf_value={left} {right}\nleaf_weight=1 1\nleaf_count=1 1\ninternal_value=0\n"
        "internal_weight=2\ninternal_count=2\nis_linear=0\nshrinkage=1\n\n\n"
    )
    text = (
        f"tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\n"
        f"max_feature_idx={len(names) - 1}\nobjective=regression\nfeature_names={' '.join(names)}\n"
        f"feature_infos={' '.join(['[0:300]'] * len(names))}\ntree_sizes={len(tree)}\n\n{tree}end of trees\n"
    )
    return booster_from_text(text)


def graph_fixture(names, matrix, shift, unavailable):
    keep = [i in (0, 5, 12) for i in range(len(names))]
    subset = [name for name, use in zip(names, keep, strict=True) if use]
    specs = [[0, 120, 100 + shift, 130 + shift], [len(names), 120, 105 + shift, 135 + shift],
             [1, 0, 2 + shift, 7 + shift]]
    indep, cond, resid = [stump(view, *spec) for view, spec in zip(
        [names, names + ["horizon_minutes"], subset], specs, strict=True)]
    ridge = dict(imputer_statistics=[118, 0, 111], scaler_mean=[110, 1, 110],
                 scaler_scale=[8, 2, 4], ridge_coef=[7, 3, -2], ridge_intercept=105 + shift)
    weights = [[0.25, 0.5 - (step % 4) / 16, 0.25 + (step % 4) / 16] for step in range(48)]
    payload = ridge | {"booster_text": resid.model_to_string(), "_booster": resid}
    graph = dict(feature_names=names, independent=[None if i in unavailable else indep for i in range(48)],
                 conditioned=cond, residual_keep=keep, residual=[payload] * 48, weights=weights)
    outputs = predict_components(graph, matrix)
    return dict(specs=specs, keep=keep, ridge=ridge, weights=weights, unavailable=unavailable,
                expected={k: finite(v) for k, v in outputs.items()}), outputs["ensemble"]


def units(name):
    if name.startswith("bg_roc"):
        return "mg/dL/min"
    if name.startswith("bg_") or name.startswith(("est_bgi_", "est_pkpd_delta_")):
        return "mg/dL"
    if name == "cgm_age_sec":
        return "seconds"
    return "source-native"


def generate(coreml_path, offline_kit=None):
    import coremltools as ct

    tables, records, origins = observations()
    matrix, all_names, _ = build_feature_matrix(tables, origins, Phase1Config())
    blocks, names, _ = masked_feature_contracts(tables, origins, Phase1Config())
    long_names = names["contextual"]
    # Not a claim on the private dedicated booster order.
    short_names = [n for n in long_names if not n.startswith(
        ("iob_", "insulin_", "cob_", "carb", "basal_", "bolus_", "fat_", "protein_", "mins_since_last_",
         "est_bgi_", "est_pkpd_"))][:44]
    assert len(short_names) == 44 and len(long_names) == 72
    row_indices = [0, 3, 5]
    long_rows = blocks["contextual"][row_indices]
    schema = lambda identity, cols: dict(identity=identity, names=cols, units=[units(c) for c in cols])
    batch = build_optimized_sequences(tables, origins[row_indices], context_len=288)
    channel_names = list(batch.channel_names)
    raw = batch.values
    roles = roles_for(tuple(channel_names))
    stats = [dict(center=0, scale=1, method="identity") if r.kind == "indicator" else
             dict(center=(i % 7) + 0.25, scale=(i % 5) + 1.5, method="robust")
             for i, r in enumerate(roles)]
    integrated_origins = None
    source_rev = "547dc9f2b"
    if offline_kit is not None:
        spec = json.loads((offline_kit / "structural_spec.json").read_text())
        offline = json.loads((offline_kit / "preprocessing.json").read_text())
        chosen = [1, 4, 5]
        raw = np.asarray(offline["raw"], dtype=np.float32)[chosen]
        channel_names = offline["contextNames"]
        stats = offline["stats"]
        short_names = spec["shortNames"]
        assert spec["extendedNames"] == long_names
        omitted = set(spec["preparedMaskedNames"]) | {"mins_since_last_carb", "insulin_coverage_code"}
        long_rows = np.asarray(offline["featureRows"], dtype=np.float64)[chosen]
        long_rows[:, [i for i, name in enumerate(long_names) if name in omitted]] = np.nan
        integrated_origins = [offline["origins"][i] for i in chosen]
        source_rev = spec["sourceRevision"]
    broad, left = graph_fixture(long_names, long_rows, 0, [6])
    recent, right = graph_fixture(long_names, long_rows, 4, [17])
    parent_weights = [[0.25 + (i % 8) / 16, 0.75 - (i % 8) / 16] for i in range(48)]
    parent = predict_blend(left, right, np.array(parent_weights))

    roles = roles_for(tuple(channel_names))
    observed = observation_mask(raw, roles)
    normalized = apply_channel_stats(raw, observed, roles, stats)
    packed = pack_typed(normalized, observed)
    model = ct.models.MLModel(str(coreml_path), compute_units=ct.ComputeUnit.CPU_ONLY)
    tensor = np.asarray([next(iter(model.predict({"features": p[None]}).values()))[0] for p in packed])
    center, scale = 112.0, 13.0
    # Same inverse transform as phase18.restoration.predict_lstm; package inference comes from Core ML.
    restored = tensor.astype(np.float64)[:, :, 1] * scale + center
    blend = blend_equal(parent, restored)
    offsets = [(i % 4 - 2) / 4 for i in range(48)]
    pads = [1 + (i % 5) / 2 for i in range(48)]
    corrected, low, high = apply_frozen_calibration(blend, {"offsets": offsets, "floor_pads": pads})
    a = [1 + (i % 3) / 4 for i in range(48)]
    b = [0.125 + (i % 2) / 8 for i in range(48)]
    q = [1 + (i % 5) / 4 for i in range(48)]
    deps = {"lgbm": "synthetic_parent_v1", "lstm": "lstm_typed_step_v1"}
    norm = "synthetic_indexed_stats_v1"
    reliability = DisagreementReliabilityArtifact(a, b, q, 48, 0.10, deps, "synthetic_equal_v1",
                                                  norm, "not_fit", "not_fit", "synthetic_no_training")
    rel = reliability.predict_uncertainty(parent, restored, forecast_component_ids=deps, normalization_id=norm)
    return dict(version="phase128_public_synthetic_v1", references=REFERENCES,
                sourceRevision=subprocess.check_output(["git", "rev-parse", source_rev], cwd=ROOT, text=True).strip(),
                **({"integratedOrigins": integrated_origins} if integrated_origins is not None else {}),
                tolerance={"features": 1e-9, "packed": 0, "graph": 1e-9, "fp32": 0.001, "fp16": 0.05,
                           "restored": 0.013, "arithmetic": 0.02},
                shapes={"short": [3, 44], "long": [3, 72], "context": [3, 288, 19], "packed": [3, 288, 38],
                        "output": [3, 48, 3]},
                records=records, cutoffs=origins.tolist(), causalNames=CAUSAL,
                causalExpected=finite(matrix[:, [all_names.index(n) for n in CAUSAL]]),
                shortSchema=schema("phase129_short44" if offline_kit else "synthetic_provisional_short44_v1", short_names),
                shortRows=finite(long_rows[:, [long_names.index(n) for n in short_names]]),
                longSchema=schema("phase18_public_masked72_v1", long_names), longRows=finite(long_rows),
                broad=broad, recent=recent, parentWeights=parent_weights, parent=finite(parent),
                contextNames=channel_names, raw=finite(raw), packed=finite(packed),
                stats=stats, targetCenter=center, targetScale=scale, tensor=finite(tensor), restored=finite(restored),
                blend=finite(blend), offsets=offsets, pads=pads, corrected=finite(corrected), low=finite(low), high=finite(high),
                intercepts=a, slopes=b, multipliers=q, dependencies=deps, normalization=norm,
                errHat=finite(rel["err_hat"]), halfWidth=finite(rel["half_width"]), valid=rel["valid_mask"].tolist(),
                methodLow=finite(corrected - rel["half_width"]), methodHigh=finite(corrected + rel["half_width"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fp32_package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offline-kit", type=Path)
    args = parser.parse_args()
    body = json.dumps(generate(args.fp32_package, args.offline_kit), separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    with args.output.open("x") as stream:
        stream.write(body)
    print("synthetic fixture SHA-256:", hashlib.sha256(body.encode()).hexdigest())


if __name__ == "__main__":
    main()
