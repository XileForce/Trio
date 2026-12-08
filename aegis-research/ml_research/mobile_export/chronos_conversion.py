"""Time-boxed Chronos-3 Mini conversion probes.

The pinned checkpoint is not required. These probes cover the Phase
1.5H blockers on tiny graphs: gather index dtype, the asinh identity,
and rank-2 pad. They do not promote a micro-op success into an iPhone
model, and they do not keep rewriting the full Chronos graph.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from ml_research.mobile_export.conversion_status import (
    missing_conversion_packages,
)

# Cited from Phase 1.5H. Not remeasured: the safetensors file is absent.
PHASE15H_PARAMETERS = 46_430_990
PHASE15H_WEIGHT_BYTES = 92_882_932
CGM_STEP_MINUTES = 5
CONTEXT_24H = 24 * 60 // CGM_STEP_MINUTES
CONTEXT_7D = 7 * CONTEXT_24H


class _GatherFloor(nn.Module):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        position = features[:, :1] * 3.0
        index = torch.clamp(position.floor().long(), 0, 7)
        return torch.gather(features, 1, index)


class _AsinhLog(nn.Module):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.log(features + torch.sqrt(features * features + 1.0))


class _FixedPad(nn.Module):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.pad(features, (0, 4), value=0.0)


class _DynamicRank2Pad(nn.Module):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        width = 8 - features.shape[-1]
        return torch.nn.functional.pad(features, (0, width), value=0.0)


def _failure(exc: BaseException) -> dict[str, Any]:
    return {
        "ok": False,
        "error_type": type(exc).__name__,
        "error": f"{type(exc).__name__}: {exc}"[:1500],
    }


def _convert(module: nn.Module, example: torch.Tensor) -> dict[str, Any]:
    if "coremltools" in missing_conversion_packages():
        return {
            "status": "BLOCKED",
            "ok": False,
            "error": (
                "BLOCKED: coremltools is not installed. This is not a pass."
            ),
        }
    try:
        import coremltools as ct

        traced = torch.jit.trace(
            module.eval(), example, check_trace=False, strict=False
        )
        ct.convert(
            traced,
            source="pytorch",
            inputs=[ct.TensorType(name="features", shape=tuple(example.shape))],
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT32,
        )
        return {
            "ok": True,
            "executed": False,
            "note": "Graph converted to an ML Program. It was not executed.",
        }
    except Exception as exc:  # noqa: BLE001
        return _failure(exc)


def _asinh_numbers() -> dict[str, Any]:
    grid = torch.linspace(-50.0, 50.0, 10001)
    reference = torch.asinh(grid)
    raw = torch.log(grid + torch.sqrt(grid * grid + 1.0))
    magnitude = grid.abs()
    stable = torch.sign(grid) * torch.log(
        magnitude + torch.sqrt(magnitude * magnitude + 1.0)
    )
    inner = magnitude + (magnitude * magnitude) / (
        1.0 + torch.sqrt(1.0 + magnitude * magnitude)
    )
    log1p = torch.sign(grid) * torch.log1p(inner)

    def gap(candidate: torch.Tensor) -> dict[str, float]:
        delta = (reference - candidate).abs()
        return {
            "max_abs": float(delta.max()),
            "rmse": float(torch.sqrt((delta**2).mean())),
        }

    large = torch.tensor([-1e6, -1e8], dtype=torch.float64)
    large_ref = torch.asinh(large)
    large_raw = torch.log(large + torch.sqrt(large * large + 1.0))
    large_gap = (large_ref - large_raw).abs()
    return {
        "identity": "log(x + sqrt(x^2 + 1))",
        "float32_grid": gap(raw),
        "stable_sign_log": gap(stable),
        "existing_log1p_rewrite": gap(log1p),
        "large_negative_float64_max_abs": float(
            torch.nan_to_num(large_gap, nan=1e300).max()
        ),
        "large_negative_overflows": bool(torch.isinf(large_raw).any()),
        "decision": (
            "The requested identity converts as log and sqrt, and it is "
            "the mathematical asinh. On float32 from -50 to 50 its error "
            "is larger than the stable sign/log form already used by "
            "export_safe_numerics, and large negative values overflow. "
            "It does not replace that rewrite. 4-bit palettization is "
            "not applied."
        ),
    }


def _contracts() -> dict[str, Any]:
    return {
        "cgm_24h": {
            "context_steps": CONTEXT_24H,
            "step_minutes": CGM_STEP_MINUTES,
            "rows": 1,
            "covariates": "none",
            "horizon_steps": 12,
            "export_attempted_this_run": False,
        },
        "contextual_7d": {
            "context_steps": CONTEXT_7D,
            "step_minutes": CGM_STEP_MINUTES,
            "rows": "target plus past covariates plus known-future calendar",
            "horizon_steps": 12,
            "context_ratio_versus_24h": CONTEXT_7D / CONTEXT_24H,
            "export_attempted_this_run": False,
            "note": (
                "Parameter count does not grow with context. Activation "
                "memory does. A 7-day trace was not run."
            ),
        },
        "checkpoint_cited_from_phase_1_5h_not_remeasured": {
            "parameters": PHASE15H_PARAMETERS,
            "safetensors_bytes": PHASE15H_WEIGHT_BYTES,
            "weights_present_in_this_checkout": False,
        },
    }


def run_chronos_conversion_probe(
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Probe the known blockers and assign one foundation-model outcome.

    Args:
        out_dir: Unused. Kept so callers can pass the feasibility directory.

    Returns:
        Report whose ``outcome`` is ``MOBILE_EXPORT_BLOCKED``.
    """
    del out_dir
    example = torch.tensor([[0.2, 1.2, 2.2, 3.2, 4.2, 5.2, 6.2, 7.2]])
    short = torch.zeros(1, 4)
    numbers = _asinh_numbers()
    gather = _convert(_GatherFloor(), example)
    asinh_graph = _convert(_AsinhLog(), example)
    fixed_pad = _convert(_FixedPad(), example)
    dynamic_pad = _convert(_DynamicRank2Pad(), short)
    return {
        "status": "MEASURED"
        if "coremltools" not in missing_conversion_packages()
        else "BLOCKED",
        "outcome": "MOBILE_EXPORT_BLOCKED",
        "iphone_compatibility_claimed": False,
        "full_checkpoint_converted": False,
        "torch": torch.__version__,
        "coremltools_tested_torch_ceiling": "2.7.0",
        "version_note": (
            "coremltools 9 documents torch 2.7.0 as its tested ceiling. "
            "This probe uses whatever torch is installed and does not "
            "downgrade the research environment. A micro-op that converts "
            "on this torch does not clear the Phase 1.5H Chronos graph."
        ),
        "contracts": _contracts(),
        "asinh_numerical": numbers,
        "micro_ops": {
            "gather_floor_long": gather,
            "asinh_log_sqrt_graph": asinh_graph,
            "fixed_shape_rank2_pad": fixed_pad,
            "dynamic_rank2_pad": dynamic_pad,
        },
        "external_weights": {
            "checked_on_full_chronos_graph": False,
            "reason": (
                "Pinned Chronos-3 Mini weights are not in this checkout, "
                "so the dynamo ONNX file was not rebuilt. Phase 1.5H "
                "reported a 4,057,252-byte dynamo ONNX file against a "
                "92,882,932-byte safetensors checkpoint. That size gap "
                "has to be rechecked for an external .onnx.data sibling "
                "before an iOS package is specified. Compact-model "
                "external-data behavior is in the sequence report."
            ),
        },
        "why_blocked": [
            "The full Chronos-3 Mini graph was not converted in this run.",
            (
                "Phase 1.5H stopped the rewritten graph on "
                "gather_along_axis with an fp32 index."
            ),
            "Native macOS MLModel execution and iPhone execution were not run.",
            (
                "4-bit palettization stays rejected: "
                "Phase 1.5H max abs was 2.79 mg/dL."
            ),
            (
                "The log(x + sqrt(x^2 + 1)) identity is not "
                "parity-safe at large negative values."
            ),
        ],
    }


def probe_output_dir() -> Path:
    """Default directory argument for callers that want a path."""
    return Path("/tmp/aegis-chronos-probe")
