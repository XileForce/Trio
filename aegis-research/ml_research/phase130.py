"""Build the public v2 native reference kit without fitting or private inputs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np

from ml_research.artifacts import LoadedFrozenBundle
from ml_research.calibration import AbstentionGate
from ml_research.config import Phase1Config
from ml_research.features import build_feature_matrix
from ml_research.phase17.e2e_restoration import synthetic_tables
from ml_research.phase17.neural_data import apply_channel_stats, observation_mask, pack_typed
from ml_research.phase17.typed_channels import roles_for
from ml_research.phase18.masking import INSULIN_COLUMNS, MEAL_GRAMS, mask_unobserved_treatments
from ml_research.phase18.sequence_builder import build_optimized_sequences
from ml_research.phase129.structural_audit import EXTENDED_72_FEATURE_NAMES, SHORT_44_FEATURE_NAMES

BASELINE = "a2db2fa540310b55d9467a4f6df8d30439e43d1b"
VERSION = "phase130_synthetic_v2"
WEAR_TYPES = dict(hr="HKQuantityTypeIdentifierHeartRate", energy="HKQuantityTypeIdentifierActiveEnergyBurned",
                  steps="HKQuantityTypeIdentifierStepCount", exercise="HKQuantityTypeIdentifierAppleExerciseTime",
                  hrv="HKQuantityTypeIdentifierHeartRateVariabilitySDNN",
                  resting="HKQuantityTypeIdentifierRestingHeartRate", sleep="HKCategoryTypeIdentifierSleepAnalysis")
SPEC_FIELDS = {"version", "sourceRevision", "provenance", "referenceIdentities", "shortNames", "extendedNames",
               "sequenceNames", "preparedMaskedNames", "shortLineages", "featureTolerance", "contextTolerance",
               "treeTolerance", "lightGBMVersion", "scale", "fixtures"}


def plain(value):
    a = np.asarray(value)
    if a.ndim == 0:
        return a.item() if np.isfinite(a) else None
    return [plain(row) for row in a]


def columns(rows, fields):
    return {dest: [r[src] for r in rows] for dest, src in fields.items()}


def preprocessing():
    origin = int(datetime(2025, 3, 9, 10, tzinfo=timezone.utc).timestamp())
    zone = ZoneInfo("America/Los_Angeles")
    glucose = []
    for step in [-288, -287, -54, -21, -13, -8, -7, -5, -3, -2, -1, 0, 1, 2]:
        event = origin + step * 300
        dt = datetime.fromtimestamp(event, zone)
        glucose.append(dict(event=event, available=event, glucose=124 + step % 7, priority=3,
                            localHour=dt.hour + dt.minute / 60, day=dt.weekday(), timeZoneShift=step == 0,
                            offset=int(dt.utcoffset().total_seconds() / 60)))
    glucose.append(glucose[-4] | {"available": origin + 480, "glucose": 170, "priority": 1})
    glucose.append(glucose[-5] | {"available": origin - 550, "glucose": 103, "priority": 2})
    glucose = glucose[::2][::-1] + glucose[1::2]
    def sample(kind, start, end, available, value, category=""):
        return dict(kind=kind, start=origin+start, end=origin+end, available=origin+available,
                    value=value, category=category)
    wear = [
        sample("hr", -1800, -1800, -1800, 60), sample("hr", -590, -590, -580, 84),
        sample("hr", -200, -200, 550, 99), sample("hrv", -5000, -5000, -4999, 31),
        sample("resting", -7600, -7600, -7599, 57),
        sample("energy", -3700, -900, -900, 28), sample("energy", -400, 500, -350, 9),
        sample("steps", -900, -300, -295, 0), sample("steps", -3700, -3100, -3090, 36),
        sample("exercise", -1900, -100, -100, 18),
        sample("sleep", -15000, -9000, -9000, 0, "AsleepCore"),
        sample("sleep", -8900, -7000, -7000, 0, "Awake"),
        sample("sleep", -6800, -5000, -5000, 0, "AsleepREM"),
    ]
    workouts = [sample("workout", -5400, -4500, -4500, 30), sample("workout", -400, 400, -395, 40)]
    manual = [sample("high_fat_meal", -6600, -6600, -6599, 1),
              sample("high_fat_meal", -500, -500, -499, 0), sample("alcohol", -17000, -17000, -16999, 2),
              sample("illness", -70000, -70000, -69999, 3)]
    origins = np.asarray([origin-30000, origin-3600, origin-600, origin-300, origin, origin+600, origin+7200])

    def reference(glucose, wear):
        tables = synthetic_tables(0)
        ordered = sorted(glucose, key=lambda r: r["event"])
        raw = columns(ordered, dict(event_utc="event", available_utc="available", glucose_mgdl="glucose",
                      local_hour="localHour", day_of_week="day", is_tz_shift="timeZoneShift",
                      source_priority="priority", utc_offset_min="offset"))
        raw["source_name"] = ["synthetic"] * len(ordered)
        tables["cgm_raw"] = raw
        tables["wearables"] = columns(sorted(wear, key=lambda r:r["start"]), dict(
            record_type="kind", start_utc="start", end_utc="end", available_utc="available", value="value", category="category"))
        tables["wearables"]["record_type"] = [WEAR_TYPES[k] for k in tables["wearables"]["record_type"]]
        tables["workouts"] = columns(workouts, dict(start_utc="start", end_utc="end", available_utc="available", total_kcal="value"))
        tables["manual_context"] = columns(sorted(manual, key=lambda r:r["start"]),
                                           dict(event_utc="start", available_utc="available", tag="kind", value="value"))
        matrix, names, _ = build_feature_matrix(tables, origins, Phase1Config())
        assert tuple(names) == EXTENDED_72_FEATURE_NAMES
        batch = build_optimized_sequences(tables, origins, context_len=288)
        return matrix, batch

    matrix, batch = reference(glucose, wear)
    changed, changed_batch = reference(
        [r | {"glucose": 212} if r["available"] > origin or r["event"] > origin else r for r in glucose],
        [r | {"value": 201} if r["available"] > origin or r["start"] > origin else r for r in wear])
    np.testing.assert_equal(changed[origins <= origin], matrix[origins <= origin])
    np.testing.assert_equal(changed_batch.values[origins <= origin], batch.values[origins <= origin])
    roles = roles_for(batch.channel_names)
    stat = [dict(center=0, scale=1, method="identity") if r.kind != "value" else
            dict(center=(i % 6) + 0.25, scale=(i % 4) + 1.5, method="robust") for i,r in enumerate(roles)]
    mask = observation_mask(batch.values, roles)
    packed = pack_typed(apply_channel_stats(batch.values, mask, roles, stat), mask)
    prepared = np.array([[0.0 if i % 2 == 0 else 3.0 for i in range(72)]] * 6)
    for row, (meal, insulin) in zip(prepared, [(999,0),(998,1),(997.9,2),(0,3),(np.nan,np.nan),(1,1.99)], strict=True):
        row[EXTENDED_72_FEATURE_NAMES.index("mins_since_last_carb")] = meal
        row[EXTENDED_72_FEATURE_NAMES.index("insulin_coverage_code")] = insulin
    return dict(glucose=glucose, wearables=wear[::-1], workouts=workouts, manual=manual, origins=origins.tolist(),
                featureRows=plain(matrix), contextNames=list(batch.channel_names), raw=plain(batch.values),
                masks=plain(mask), packed=plain(packed), stats=stat, causalCutoff=origin, prepared=plain(prepared),
                masked=plain(mask_unobserved_treatments(prepared, EXTENDED_72_FEATURE_NAMES)))


def synthetic_booster(names, *, depth, variants, objective, base, trees=3, balanced=False):
    """Serialize closed-topology numeric engineering trees; no external text input."""
    assert lgb.__version__ == "4.7.0"
    assert (1 <= depth <= 21 or (balanced and depth == 30)) and 1 <= trees <= 2920
    assert objective in {"regression", "quantile"} and len(set(names)) == len(names)
    bodies = []
    declared = []
    for t in range(trees):
        splits = [(i + t) % len(names) for i in range(depth)]
        thresholds = [119.123456789 if f == 0 else 0.125 + i / 64 for i,f in enumerate(splits)]
        modes = [variants[(i+t) % len(variants)] for i in range(depth)]
        left = [i + 1 if i + 1 < depth else -1 for i in range(depth)]
        right = [-i-2 for i in range(depth)]
        if balanced:
            child = lambda i: i if i < depth else -(i-depth+1)
            left, right = [child(2*i+1) for i in range(depth)], [child(2*i+2) for i in range(depth)]
        values = [base + ((t + i) % 7) / 32 for i in range(depth+1)]
        fields = dict(num_leaves=depth+1, num_cat=0, split_feature=splits, split_gain=[1]*depth,
                      threshold=thresholds, decision_type=[(8 if mode == "NaN" else 0) + (2 if dl else 0) for mode,dl in modes],
                      left_child=left, right_child=right, leaf_value=values, leaf_weight=[1]*(depth+1),
                      leaf_count=[1]*(depth+1), internal_value=[0]*depth, internal_weight=[2]*depth,
                      internal_count=[2]*depth, is_linear=0, shrinkage=1)
        bodies.append(f"Tree={t}\n" + "".join(f"{k}={' '.join(map(str,v)) if isinstance(v,list) else v}\n"
                                             for k,v in fields.items()) + "\n\n")
        declared.append((splits, thresholds, modes, values))
    header = (f"tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nlabel_index=0\n"
              f"max_feature_idx={len(names)-1}\nobjective={objective}\nfeature_names={' '.join(names)}\n"
              f"feature_infos={' '.join(['[0:300]']*len(names))}\ntree_sizes={' '.join(str(len(x.encode('ascii'))) for x in bodies)}\n\n")
    model = lgb.Booster(model_str=header + "".join(bodies) + "end of trees\n")
    dump = model.dump_model()
    assert dump["version"] == "v4" and dump["objective"] == objective and not dump["average_output"]
    assert dump["feature_names"] == names and len(dump["tree_info"]) == trees
    native = []
    for tree, declaration in zip(dump["tree_info"], declared, strict=True):
        splits, thresholds, modes, values = declaration
        nodes = []
        def convert(node):
            idx = len(nodes)
            nodes.append(None)
            if "split_index" not in node:
                assert set(node) <= {"leaf_index", "leaf_value", "leaf_weight", "leaf_count"}
                assert node["leaf_value"] == values[node["leaf_index"]]
                nodes[idx] = dict(id=idx, value=node["leaf_value"])
            else:
                i = node["split_index"]
                assert node["decision_type"] == "<="
                assert (node["split_feature"], node["threshold"], node["missing_type"], node["default_left"]) == (
                    splits[i], thresholds[i], *modes[i])
                lhs = convert(node["left_child"])
                rhs = convert(node["right_child"])
                nodes[idx] = dict(id=idx, feature=node["split_feature"], threshold=node["threshold"],
                                  missing=node["missing_type"], defaultLeft=node["default_left"], left=lhs, right=rhs)
            return idx
        convert(tree["tree_structure"])
        assert len(nodes) == 2 * depth + 1
        native.append(nodes)
    return model, dict(objective=objective, names=names, trees=native)


def models():
    names = list(SHORT_44_FEATURE_NAMES)
    rows = np.full((9,len(names)), np.nan)
    rows[:, names.index("bg_now")] = [116, 120, np.nan, 117, 120, 116, 400, 119.123456789, 0]
    rows[:, names.index("cgm_age_sec")] = [0,60,0,900,60,0,0,0,0]
    rows[5, names.index("is_post_gap_warmup")] = 1
    rows[4, names.index("bg_std_3h")] = 100
    rows[0, names.index("bg_roc_15m")] = 0
    variants = [("NaN", True), ("NaN", False), ("None", False), ("None", True)]
    depth_probes = np.stack((np.zeros(len(names)), np.full(len(names), np.nan), np.ones(len(names))))
    dm, deep = synthetic_booster(names, depth=21, variants=variants, objective="regression", base=30)
    deep.update(rows=plain(depth_probes), expected=plain(dm.predict(depth_probes.astype(np.float32), num_threads=1)))
    bundles = []
    for horizon in (30,60):
        heads = {}
        payload = dict(format="aegis_lgbm_bundle_v2", feature_names=names, calibrator=dict(alpha=0.1, q_hat=1.25))
        for head, objective, base in [("pt","regression",40),("lo","quantile",37),("hi","quantile",43)]:
            m, heads[head] = synthetic_booster(names, depth=3 if horizon == 30 else 5, variants=variants, objective=objective, base=base)
            payload[f"{head}_model_str"] = m.model_to_string()
        cfg = Phase1Config()
        gate = AbstentionGate(cfg, requires_insulin=False, max_width_mgdl=24)
        gate.ood_col_indices = [names.index("bg_std_3h")]
        gate.train_median, gate.train_scale = np.array([5.]), np.array([4.])
        pt, lo, hi, _, reasons = LoadedFrozenBundle(payload, gate).predict(rows)
        bounds = dict(maxAge=cfg.abstention.max_cgm_age_sec, minimum=cfg.abstention.ood_bg_min,
                      maximum=cfg.abstention.ood_bg_max, maxZ=cfg.abstention.ood_z_max, maxWidth=gate.max_width_mgdl,
                      indices=gate.ood_col_indices, medians=[5.], scales=[4.])
        bundles.append(dict(horizon=horizon, identity=f"synthetic_short_{horizon}_v2", units="mg/dL", heads=heads,
                            padding=1.25, alpha=0.1, gate=bounds, expected=plain(np.stack([pt,lo,hi],axis=1)), reasons=reasons))
    gate.max_width_mgdl = 10
    _, _, _, _, narrow = LoadedFrozenBundle(payload, gate).predict(rows)
    _, scale_template = synthetic_booster(list(EXTENDED_72_FEATURE_NAMES), depth=30, variants=variants,
                                          objective="regression", base=0.05, trees=1, balanced=True)
    return dict(deep=deep, short=bundles, rows=plain(rows), narrowReasons=narrow, scaleTemplate=scale_template)


def build(output):
    pre = preprocessing()
    tree = models()
    spec = dict(version=VERSION, sourceRevision=BASELINE, provenance="engineering_synthetic_only",
                referenceIdentities=["features.build_feature_matrix","phase18.masking.mask_unobserved_treatments",
                    "phase18.sequence_builder.build_optimized_sequences","phase17.neural_data",
                    "artifacts.LoadedFrozenBundle.predict","lightgbm.Booster.dump_model/predict"],
                shortNames=list(SHORT_44_FEATURE_NAMES), extendedNames=list(EXTENDED_72_FEATURE_NAMES),
                sequenceNames=pre["contextNames"], preparedMaskedNames=list(MEAL_GRAMS + INSULIN_COLUMNS),
                shortLineages=["frozen_phase1_3","phase15_epoch"], featureTolerance=1e-8, contextTolerance=1e-7,
                treeTolerance=1e-9, lightGBMVersion=lgb.__version__,
                scale=dict(graphs=2, boostersPerGraph=97, treesPerGraph=2920, nodesPerGraph=178120), fixtures={})
    output.mkdir(exist_ok=True)
    for filename, data in [("preprocessing.json",pre),("models.json",tree)]:
        body = (json.dumps(data, sort_keys=True, separators=(",",":"), allow_nan=False) + "\n").encode()
        (output/filename).write_bytes(body)
        spec["fixtures"][filename] = hashlib.sha256(body).hexdigest()
    validate_spec(spec)
    (output/"structural_spec.json").write_text(json.dumps(spec, indent=2, sort_keys=True)+"\n")


def validate_spec(spec):
    if (set(spec) != SPEC_FIELDS or spec["version"] != VERSION or spec["sourceRevision"] != BASELINE
            or spec["provenance"] != "engineering_synthetic_only" or spec["shortNames"] != list(SHORT_44_FEATURE_NAMES)
            or spec["extendedNames"] != list(EXTENDED_72_FEATURE_NAMES)
            or set(spec["scale"]) != {"graphs","boostersPerGraph","treesPerGraph","nodesPerGraph"}
            or set(spec["fixtures"]) != {"preprocessing.json","models.json"}):
        raise ValueError("Not a permitted public structural specification")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
