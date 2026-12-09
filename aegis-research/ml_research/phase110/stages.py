"""Incremental stage graph for one research run.

Report text does not train. Metric settings do not predict. A challenger
edit does not retrain the incumbent. Resume starts at the first invalid
stage. Only an acceptance-enabled graph may run acceptance.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

STAGE_ORDER: tuple[str, ...] = (
    "source_snapshot",
    "causal_prep",
    "features_sequences",
    "partitions",
    "training",
    "predictions",
    "ensemble",
    "calibration",
    "evaluation",
    "acceptance",
)

_SLOTS: dict[str, tuple[str, ...]] = {
    "source_snapshot": ("body",),
    "causal_prep": ("body",),
    "features_sequences": ("body",),
    "partitions": ("body",),
    "training": ("incumbent", "challenger"),
    "predictions": ("incumbent", "challenger"),
    "ensemble": ("body",),
    "calibration": ("body",),
    "evaluation": ("metrics", "report"),
    "acceptance": ("body",),
}

_DEPS: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {
    ("source_snapshot", "body"): (),
    ("causal_prep", "body"): (("source_snapshot", "body"),),
    ("features_sequences", "body"): (("causal_prep", "body"),),
    ("partitions", "body"): (("features_sequences", "body"),),
    ("training", "incumbent"): (("partitions", "body"),),
    ("training", "challenger"): (("partitions", "body"),),
    ("predictions", "incumbent"): (("training", "incumbent"),),
    ("predictions", "challenger"): (("training", "challenger"),),
    ("ensemble", "body"): (
        ("predictions", "incumbent"),
        ("predictions", "challenger"),
    ),
    ("calibration", "body"): (("ensemble", "body"),),
    ("evaluation", "metrics"): (("calibration", "body"),),
    ("evaluation", "report"): (("evaluation", "metrics"),),
    ("acceptance", "body"): (("evaluation", "metrics"),),
}

_CONFIG_KEYS: dict[tuple[str, str], tuple[str, ...]] = {
    ("source_snapshot", "body"): ("snapshot",),
    ("causal_prep", "body"): ("snapshot", "causal"),
    ("features_sequences", "body"): ("snapshot", "causal", "features"),
    ("partitions", "body"): (
        "snapshot",
        "causal",
        "features",
        "partitions",
    ),
    ("training", "incumbent"): (
        "snapshot",
        "causal",
        "features",
        "partitions",
        "incumbent",
    ),
    ("training", "challenger"): (
        "snapshot",
        "causal",
        "features",
        "partitions",
        "challenger",
    ),
    ("predictions", "incumbent"): ("predictions",),
    ("predictions", "challenger"): ("predictions",),
    ("ensemble", "body"): ("ensemble",),
    ("calibration", "body"): ("calibration",),
    ("evaluation", "metrics"): ("metrics",),
    ("evaluation", "report"): ("report",),
    ("acceptance", "body"): ("acceptance",),
}

Hook = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]


class AcceptanceRefused(RuntimeError):
    """Acceptance was requested from a tier that cannot grant it."""


class UpstreamInvalid(RuntimeError):
    """The requested stage depends on an invalid upstream stage."""


def default_hook(
    stage: str, actions: dict[str, str], config: dict[str, Any]
) -> dict[str, Any]:
    """Record that a slot ran. The payload is the stage name, not a forecast."""
    del config
    return {
        slot: {"stage": stage, "slot": slot}
        for slot, verb in actions.items()
        if verb == "run"
    }


class StageGraph:
    def __init__(
        self,
        root: Path,
        config: dict[str, Any],
        *,
        hooks: Hook | None = None,
        allow_acceptance: bool = False,
        mode: str = "synthetic",
    ) -> None:
        if mode not in ("synthetic", "research"):
            raise ValueError(f"Unknown stage graph mode: {mode}")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.config = dict(config)
        self.hooks = hooks or default_hook
        self.allow_acceptance = bool(allow_acceptance)
        self.mode = mode
        self.path = self.root / "stage_graph.json"

    def plan(self, *, cold: bool = False) -> dict[str, Any]:
        stored = self._load()
        outputs: dict[tuple[str, str], str | None] = {}
        stages: dict[str, Any] = {}
        for stage in STAGE_ORDER:
            slots: dict[str, Any] = {}
            for slot in _SLOTS[stage]:
                deps = _DEPS[(stage, slot)]
                dep_ids = {
                    f"{name}.{item}": outputs[(name, item)]
                    for name, item in deps
                }
                slot_hash = _slot_hash(self.config, stage, slot, dep_ids)
                previous = (
                    stored.get("stages", {})
                    .get(stage, {})
                    .get("slots", {})
                    .get(slot)
                )
                action, reason = _decide(
                    previous, slot_hash, cold=cold, root=self.root
                )
                if action == "reuse" and previous is not None:
                    outputs[(stage, slot)] = previous.get("output_hash")
                else:
                    outputs[(stage, slot)] = None
                slots[slot] = {
                    "action": action,
                    "reason": reason,
                    "dependency_ids": dep_ids,
                    "config_hash": slot_hash,
                }
            stages[stage] = {"slots": slots}
        return {
            "cold": cold,
            "mode": self.mode,
            "stages": stages,
            "resume_at": _resume_at(stages),
        }

    def execute(
        self,
        *,
        only: str | None = None,
        downstream: bool = False,
        dry_run: bool = False,
        cold: bool = False,
        resume: bool = False,
    ) -> dict[str, Any]:
        if only is not None and only not in STAGE_ORDER:
            raise ValueError(f"Unknown stage {only}.")
        plan = self.plan(cold=cold)
        if dry_run:
            plan["executed"] = []
            plan["acceptance"] = (
                "allowed" if self.allow_acceptance else "refused"
            )
            return plan
        if only == "acceptance" and not self.allow_acceptance:
            raise AcceptanceRefused("Only tier D runs acceptance.")
        chosen = _selection(
            plan, only=only, downstream=downstream, resume=resume
        )
        wanted_acceptance = "acceptance" in chosen
        if not self.allow_acceptance:
            if only == "acceptance":
                raise AcceptanceRefused("Only tier D runs acceptance.")
            chosen = [stage for stage in chosen if stage != "acceptance"]
        executed: list[str] = []
        for stage in chosen:
            if self._run_stage(plan, stage, cold=cold):
                executed.append(stage)
        fresh = self.plan(cold=False)
        fresh["executed"] = executed
        if "acceptance" in executed:
            fresh["acceptance"] = "ran"
        elif wanted_acceptance:
            fresh["acceptance"] = "refused"
        else:
            fresh["acceptance"] = "not_requested"
        return fresh

    def inspect(self) -> dict[str, Any]:
        return {"stored": self._load(), "plan": self.plan()}

    def affected_by(self, namespace: str, value: Any) -> list[str]:
        """Stages that would run if one config namespace changed."""
        config = dict(self.config)
        config[namespace] = value
        other = StageGraph(
            self.root,
            config,
            hooks=self.hooks,
            allow_acceptance=self.allow_acceptance,
            mode=self.mode,
        )
        plan = other.plan()
        return [stage for stage in STAGE_ORDER if _stage_runs(plan, stage)]

    def _run_stage(
        self, plan: dict[str, Any], stage: str, *, cold: bool
    ) -> bool:
        actions = {
            slot: spec["action"]
            for slot, spec in plan["stages"][stage]["slots"].items()
        }
        if all(verb == "reuse" for verb in actions.values()):
            return False
        started = time.perf_counter()
        payload = self.hooks(stage, actions, self.config)
        elapsed = round(time.perf_counter() - started, 6)
        stored = self._load()
        stage_state = stored.setdefault("stages", {}).setdefault(
            stage, {"slots": {}}
        )
        stage_state["runtime_sec"] = elapsed
        live = self._output_ids(stored)
        for slot, verb in actions.items():
            if verb == "reuse":
                continue
            if slot not in payload:
                raise RuntimeError(f"{stage}.{slot} ran without an output.")
            slot_payload = payload[slot]
            if self.mode == "research":
                _require_research_payload(stage, slot, slot_payload)
            deps = _DEPS[(stage, slot)]
            dep_ids = {
                f"{name}.{item}": live[(name, item)] for name, item in deps
            }
            if any(value is None for value in dep_ids.values()):
                raise RuntimeError(
                    f"{stage}.{slot} ran before its dependencies."
                )
            output_hash = _sha(slot_payload)
            live[(stage, slot)] = output_hash
            artifacts = (
                slot_payload.get("artifacts", [])
                if isinstance(slot_payload, dict)
                else []
            )
            stage_state["slots"][slot] = {
                "slot_hash": _slot_hash(self.config, stage, slot, dep_ids),
                "output_hash": output_hash,
                "dependency_ids": dep_ids,
                "artifacts": artifacts,
                "schema": (
                    slot_payload.get("schema")
                    if isinstance(slot_payload, dict)
                    else None
                ),
                "ordered_origins_sha256": (
                    slot_payload.get("ordered_origins_sha256")
                    if isinstance(slot_payload, dict)
                    else None
                ),
                "origin_count": (
                    slot_payload.get("origin_count")
                    if isinstance(slot_payload, dict)
                    else None
                ),
                "mode": self.mode,
                "status": "valid",
                "runtime_sec": elapsed,
                "invalidation": None,
            }
        if cold:
            stage_state["cold"] = True
        self._save(stored)
        return True

    def _output_ids(
        self, stored: dict[str, Any]
    ) -> dict[tuple[str, str], str | None]:
        found: dict[tuple[str, str], str | None] = {}
        for stage in STAGE_ORDER:
            for slot in _SLOTS[stage]:
                record = (
                    stored.get("stages", {})
                    .get(stage, {})
                    .get("slots", {})
                    .get(slot)
                )
                if record and record.get("status") == "valid":
                    found[(stage, slot)] = record.get("output_hash")
                else:
                    found[(stage, slot)] = None
        return found

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"stages": {}}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, payload: dict[str, Any]) -> None:
        text = json.dumps(payload, indent=2, sort_keys=True)
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(self.path)


def _decide(
    previous: dict[str, Any] | None,
    slot_hash: str | None,
    *,
    cold: bool,
    root: Path | None = None,
) -> tuple[str, str | None]:
    if cold:
        return "run", "cold"
    if slot_hash is None:
        return "run", "dependency"
    if previous is None or previous.get("status") != "valid":
        return "run", "missing"
    if previous.get("slot_hash") != slot_hash:
        return "run", "config"
    if not previous.get("output_hash"):
        return "run", "missing_output"
    if not _artifacts_valid(previous.get("artifacts", []), root=root):
        return "run", "artifact_invalid"
    return "reuse", None


def _artifacts_valid(artifacts: Any, *, root: Path | None = None) -> bool:
    if not artifacts:
        return True
    if not isinstance(artifacts, list):
        return False
    for entry in artifacts:
        if not isinstance(entry, dict):
            return False
        raw_path = entry.get("path")
        expected_sha = entry.get("sha256")
        if not raw_path or not expected_sha:
            return False
        path = Path(str(raw_path))
        if not path.is_absolute() and root is not None:
            path = root / path
        if not path.is_file():
            return False
        if _file_sha256(path) != str(expected_sha):
            return False
    return True


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _require_research_payload(stage: str, slot: str, payload: Any) -> None:
    if not isinstance(payload, dict):
        raise RuntimeError(
            f"{stage}.{slot} research stage must return a dict payload."
        )
    if set(payload.keys()) == {"stage", "slot"}:
        raise RuntimeError(
            f"{stage}.{slot} returned a metadata-only hook in research mode."
        )
    if not payload.get("content_sha256") and not payload.get("artifacts"):
        raise RuntimeError(
            f"{stage}.{slot} research stage must declare artifacts or "
            "content_sha256."
        )


def _slot_hash(
    config: dict[str, Any],
    stage: str,
    slot: str,
    dep_ids: dict[str, str | None],
) -> str | None:
    if any(value is None for value in dep_ids.values()):
        return None
    body = {
        "config": {
            key: config.get(key) for key in _CONFIG_KEYS[(stage, slot)]
        },
        "deps": dep_ids,
    }
    return _sha(body)


def _sha(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _stage_runs(plan: dict[str, Any], stage: str) -> bool:
    return any(
        spec["action"] == "run"
        for spec in plan["stages"][stage]["slots"].values()
    )


def _resume_at(stages: dict[str, Any]) -> str | None:
    for stage in STAGE_ORDER:
        slots = stages[stage]["slots"].values()
        if any(spec["action"] == "run" for spec in slots):
            return stage
    return None


def _selection(
    plan: dict[str, Any],
    *,
    only: str | None,
    downstream: bool,
    resume: bool,
) -> list[str]:
    names = list(STAGE_ORDER)
    if only is not None:
        index = names.index(only)
        if any(_stage_runs(plan, name) for name in names[:index]):
            raise UpstreamInvalid(
                f"{only} depends on an earlier invalid stage. Resume instead."
            )
        stop = len(names) if downstream else index + 1
        return names[index:stop]
    if resume:
        start_name = plan.get("resume_at")
        if start_name is None:
            return []
        return names[names.index(str(start_name)) :]
    return names
