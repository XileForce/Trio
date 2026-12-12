#!/usr/bin/env python3
"""Generate the synthetic graph-binding fixture set (aegis.graph_binding.v1).

Independence contract: this Python implementation reads the artifact bytes it
writes, computes their SHA-256 digests with hashlib, and emits the trusted
binding contract plus its receipt. The Swift loader never derives expected
identities from the artifacts it checks; it receives this manifest and the
receipt independently. All values are synthetic engineering fixtures.
"""

import hashlib
import json
from pathlib import Path

ROOT = (
    Path(__file__).resolve().parent.parent
    / "Tests"
    / "Fixtures"
    / "graph_binding_v1"
)

NAMES72 = [f"f{i}" for i in range(72)]
KEEP = [i < 46 for i in range(72)]
SUBSET = [n for n, k in zip(NAMES72, KEEP) if k]
SCHEMA_ID = "synthetic_extended_schema_v1"
DEPENDENCY_ID = "synthetic_residual_stats_v1"


def stump(feature, threshold, left_value, right_value, names):
    return {
        "objective": "regression",
        "names": [f"Column_{i}" for i in range(len(names))],
        "trees": [
            [
                {
                    "id": 0,
                    "feature": feature,
                    "threshold": threshold,
                    "missing": "NaN",
                    "defaultLeft": True,
                    "left": 1,
                    "right": 2,
                },
                {"id": 1, "value": left_value},
                {"id": 2, "value": right_value},
            ]
        ],
    }


def artifact(artifact_id, names, booster):
    return {
        "version": "aegis.synthetic_point.v1",
        "provenance": "engineering_synthetic_only",
        "precision": "float32_inputs_float64_tree",
        "artifactID": artifact_id,
        "schemaID": SCHEMA_ID,
        "semanticNames": names,
        "booster": booster,
    }


def write_json(path, payload):
    data = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    path.write_bytes(data)
    return data


def sha(data):
    return hashlib.sha256(data).hexdigest()


RESIDUAL_WIDTH = len(SUBSET)


def write_numerical_dependencies(contract, contract_sha, horizons):
    """Trusted synthetic numerical specification (independent of the loader).

    Binds residual statistics, imputation, scaling, projection, intercepts and
    horizon component weights to the contract's manifest, graph and generation.
    """
    residuals = [
        {
            "horizonMinutes": h,
            "residualDependencyID": DEPENDENCY_ID,
            "imputer": [0.0] * RESIDUAL_WIDTH,
            "mean": [0.0] * RESIDUAL_WIDTH,
            "scale": [1.0] * RESIDUAL_WIDTH,
            "coefficients": [0.01] * RESIDUAL_WIDTH,
            "intercept": 0.0,
        }
        for h in horizons
    ]
    spec = {
        "version": "aegis.graph_numerical_dependencies.v1",
        "manifestID": contract["manifestID"],
        "graphID": contract["graphID"],
        "generation": contract["generation"],
        "contractSHA256": contract_sha,
        "horizons": horizons,
        "keepIndices": [i for i, k in enumerate(KEEP) if k],
        "componentWeights": [[0.4, 0.3, 0.3] for _ in horizons],
        "residuals": residuals,
    }
    data = write_json(ROOT / "numerical_dependencies_v1.json", spec)
    (ROOT / "numerical_dependencies_v1.receipt").write_text(sha(data) + "\n")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "independent_a": artifact(
            "synthetic_independent_a_v1",
            NAMES72,
            stump(0, 100.0, 1.0, 2.0, NAMES72),
        ),
        "independent_b": artifact(
            "synthetic_independent_b_v1",
            NAMES72,
            stump(1, 50.0, 3.0, 4.0, NAMES72),
        ),
        "conditioned": artifact(
            "synthetic_conditioned_v1",
            NAMES72 + ["horizon_minutes"],
            stump(2, 10.0, 5.0, 6.0, NAMES72 + ["horizon_minutes"]),
        ),
        "residual": artifact(
            "synthetic_residual_v1", SUBSET, stump(3, 5.0, 7.0, 8.0, SUBSET)
        ),
    }
    digests = {}
    for key, payload in artifacts.items():
        data = write_json(ROOT / f"{key}.json", payload)
        digests[key] = sha(data)

    horizons = list(range(5, 245, 5))
    assert len(horizons) == 48
    components = []
    for horizon in horizons:
        key = "independent_b" if horizon == 10 else "independent_a"
        components.append(
            {
                "role": "independent",
                "horizonMinutes": horizon,
                "artifactID": artifacts[key]["artifactID"],
                "artifactSHA256": digests[key],
                "schemaID": SCHEMA_ID,
                "residualDependencyID": None,
            }
        )
    for horizon in horizons:
        components.append(
            {
                "role": "residual",
                "horizonMinutes": horizon,
                "artifactID": artifacts["residual"]["artifactID"],
                "artifactSHA256": digests["residual"],
                "schemaID": SCHEMA_ID,
                "residualDependencyID": DEPENDENCY_ID,
            }
        )
    components.append(
        {
            "role": "conditioned",
            "horizonMinutes": None,
            "artifactID": artifacts["conditioned"]["artifactID"],
            "artifactSHA256": digests["conditioned"],
            "schemaID": SCHEMA_ID,
            "residualDependencyID": None,
        }
    )
    contract = {
        "version": "aegis.graph_binding.v1",
        "manifestID": "synthetic_graph_binding_manifest_v1",
        "graphID": "synthetic_broad_graph_v1",
        "generation": "synthetic_generation_1",
        "schemaID": SCHEMA_ID,
        "components": components,
    }
    contract_bytes = write_json(ROOT / "contract.json", contract)
    (ROOT / "contract.receipt").write_text(sha(contract_bytes) + "\n")
    # generation-2 variant of independent_a for mixed-generation rejection:
    # identical structure, different leaf values, hence different sha256.
    gen2 = artifact(
        "synthetic_independent_a_v1",
        NAMES72,
        stump(0, 100.0, 1.5, 2.5, NAMES72),
    )
    write_json(ROOT / "independent_a_gen2.json", gen2)
    meta = {
        "schemaNames": NAMES72,
        "keep": KEEP,
        "schemaID": SCHEMA_ID,
        "dependencyID": DEPENDENCY_ID,
        "artifactDigests": digests,
        "contractSHA256": sha(contract_bytes),
    }
    write_json(ROOT / "meta.json", meta)
    write_numerical_dependencies(contract, sha(contract_bytes), horizons)
    print("wrote fixture set; contract sha256:", sha(contract_bytes))


if __name__ == "__main__":
    main()
