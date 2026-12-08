"""Trace-time rewrites of Chronos-3 ops Core ML and ONNX reject.

The replacements are the same masked reductions, patch reshape, cumulative
maximum, group minimum, bool ``or``, factory aliases, zero pad, finite
test, same-dtype lower bound, and arcsinh identity the eager model
computes. They are installed only for a trace or an eager parity check,
then restored. They do not make a Linux ML Program an iPhone model.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn


def _nanmean(
    x: torch.Tensor,
    dim: int | None = None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """NaN-skipping mean built from isnan, where, sum, and div."""
    if dtype is not None:
        x = x.to(dtype)
    mask = ~torch.isnan(x)
    filled = torch.where(mask, x, torch.zeros_like(x))
    if dim is None:
        count = mask.to(dtype=x.dtype).sum()
        total = filled.sum()
        mean = total / torch.maximum(count, torch.ones_like(count))
        return torch.where(count > 0, mean, torch.full_like(mean, float("nan")))
    count = mask.to(dtype=x.dtype).sum(dim=dim, keepdim=keepdim)
    total = filled.sum(dim=dim, keepdim=keepdim)
    # ``clamp_min(1)`` traces an integer bound. coremltools 9 asserts the
    # bound dtype matches the count, so the floor is a same-dtype one.
    mean = total / torch.maximum(count, torch.ones_like(count))
    empty = torch.full_like(mean, float("nan"))
    return torch.where(count > 0, mean, empty)


def _arcsinh(x: torch.Tensor) -> torch.Tensor:
    """``arcsinh`` from ``log1p``, ``sqrt``, and ``abs``.

    coremltools 9 registers a PyTorch ``asinh`` converter that calls
    ``mb.asinh``. The MIL ``Builder`` has no ``asinh`` op (it does have
    ``sinh``, ``log``, and ``sqrt``), so that converter raises
    ``AttributeError`` on ``model/instance_norm``. This is the identity
    ``asinh(x) = sign(x) * log1p(|x| + |x|^2 / (1 + sqrt(1 + x^2)))``.
    """
    magnitude = x.abs()
    inner = magnitude + (magnitude * magnitude) / (
        1 + torch.sqrt(1 + magnitude * magnitude)
    )
    return torch.sign(x) * torch.log1p(inner)


def _factory_size(size: tuple[Any, ...]) -> tuple[Any, ...]:
    if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)):
        return tuple(size[0])
    return size


def _new_ones(
    self: torch.Tensor,
    *size: Any,
    dtype: torch.dtype | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """``new_ones`` as ``ones``. coremltools 9 converts ``ones`` only."""
    device = kwargs.get("device", self.device)
    return torch.ones(
        *_factory_size(size),
        dtype=self.dtype if dtype is None else dtype,
        device=device,
    )


def _new_zeros(
    self: torch.Tensor,
    *size: Any,
    dtype: torch.dtype | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """``new_zeros`` as ``zeros``. coremltools 9 converts ``zeros`` only."""
    device = kwargs.get("device", self.device)
    return torch.zeros(
        *_factory_size(size),
        dtype=self.dtype if dtype is None else dtype,
        device=device,
    )


def _new_full(
    self: torch.Tensor,
    size: Any,
    fill_value: float,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """``new_full`` as ``full``. coremltools 9 converts ``full`` only."""
    del kwargs
    return torch.full(
        _factory_size((size,)),
        fill_value,
        dtype=self.dtype if dtype is None else dtype,
        device=self.device if device is None else device,
    )


def _pad(
    tensor: torch.Tensor,
    pad: tuple[Any, ...],
    mode: str = "constant",
    value: float | None = None,
) -> torch.Tensor:
    """Pad with Python widths.

    ``horizon - tensor.shape[-1]`` traces as a tensor, and coremltools 9
    refuses dynamic pad on a rank-2 tensor ("Only 1D dynamic padding is
    supported"). The fixed-shape wrapper already aligns the future to the
    output horizon, so that width is 0 and the pad is a no-op. A nonzero
    width is reissued as a constant pad.
    """
    concrete: list[int] = []
    for item in pad:
        if isinstance(item, (int, float)):
            concrete.append(int(item))
        else:
            concrete.append(int(item))
    if all(amount == 0 for amount in concrete):
        return tensor
    if value is None:
        return _PAD_ORIGINAL(tensor, tuple(concrete), mode=mode)
    return _PAD_ORIGINAL(tensor, tuple(concrete), mode=mode, value=value)


_PAD_ORIGINAL = torch.nn.functional.pad


def _clamp_min(
    self: torch.Tensor, min: float | None = None, *args: Any, **kwargs: Any
) -> torch.Tensor:
    """``clamp_min`` as same-dtype ``maximum``.

    coremltools 9 asserts the bound dtype matches the tensor. Chronos
    passes a Python int or float, which traces as a different dtype.
    """
    del kwargs
    if min is None and args:
        min = args[0]
    bound = torch.tensor(min, dtype=self.dtype, device=self.device)
    return torch.maximum(self, bound)


def _isfinite(x: torch.Tensor) -> torch.Tensor:
    """``isfinite`` from ``isnan`` and a finite bound.

    coremltools 9 converts ``isnan`` and has no ``isfinite`` converter.
    The frame token calls ``torch.isfinite`` on the context.
    """
    finite_bound = torch.finfo(torch.float32).max
    magnitude = x.abs()
    return torch.logical_and(~torch.isnan(x), magnitude <= finite_bound)


def _bool_or(self: torch.Tensor, other: object) -> torch.Tensor:
    """Bool ``|`` as ``logical_or``.

    Chronos instance norm writes ``constant | (scale == 0)``. That traces
    as ``aten::__or__``, which coremltools 9 does not implement. ``logical_or``
    is the same predicate on bool tensors and has a converter.
    """
    if self.dtype == torch.bool:
        return torch.logical_or(self, other)
    return _BOOL_OR_ORIGINAL(self, other)


_BOOL_OR_ORIGINAL = torch.Tensor.__or__


def _tensor_nanmean(
    self: torch.Tensor,
    dim: int | None = None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return _nanmean(self, dim=dim, keepdim=keepdim, dtype=dtype)


# Chronos-3 calls cummax only on the trained quantile axis.
_QUANTILE_AXIS = 103


def _axis_length(size: object) -> int:
    """Python length of a dimension, without recording ``aten::Int``."""
    if isinstance(size, int):
        return size
    # ``jit.trace`` presents sizes as 0-dim tensors. ``int(size)`` becomes
    # ``aten::Int``, which coremltools 9 cannot fold when the value is a
    # length-1 array. The quantile axis is the only cummax axis.
    return _QUANTILE_AXIS


def _cummax(self: torch.Tensor, dim: int) -> Any:
    """Cumulative maximum along ``dim`` using maximum, without cummax."""
    if dim < 0:
        dim += self.ndim
    order = [i for i in range(self.ndim) if i != dim] + [dim]
    moved = self.permute(*order)
    acc = moved[..., :1]
    parts = [acc]
    steps = _axis_length(moved.shape[-1])
    for i in range(1, steps):
        acc = torch.maximum(acc, moved[..., i : i + 1])
        parts.append(acc)
    values = torch.cat(parts, dim=-1)
    inverse = [0] * len(order)
    for index, axis in enumerate(order):
        inverse[axis] = index
    values = values.permute(*inverse)
    indices = torch.zeros(values.shape, dtype=torch.long, device=values.device)
    return torch.return_types.cummax((values, indices))


def _reshape_patch(patch: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Reshape a divisible series into non-overlapping patches.

    Chronos-3 Mini uses ``input_patch_stride == input_patch_size``, so
    ``Tensor.unfold`` is a reshape. Core ML has no ``unfold`` converter.
    """
    patch_size = patch.patch_size
    if patch.patch_stride != patch_size:
        raise RuntimeError(
            "Export reshape requires patch stride equal to patch size, "
            f"found stride {patch.patch_stride} and size {patch_size}."
        )
    # Lengths that are not multiples of the patch are left-padded by the
    # eager ``Patch`` module. The export graph only reshapes, so the traced
    # context must already be a multiple of the patch (288 and its 4x
    # upsample are). Reading ``int(x.shape[-1])`` would emit ``aten::Int``.
    return x.reshape(*x.shape[:-1], -1, patch_size)


def _first_observed_position(
    patched_context_mask: torch.Tensor,
    position_ids: torch.Tensor,
    group_ids: torch.Tensor,
    skip_unobserved: bool = False,
) -> torch.Tensor:
    """Group-wise earliest observed patch, without scatter_reduce."""
    first = patched_context_mask.to(dtype=torch.float32).argmax(
        dim=-1, keepdim=True
    )
    position = position_ids.gather(1, first).squeeze(1)
    none = torch.iinfo(position.dtype).max
    has = patched_context_mask.any(dim=-1)
    missing = (
        torch.full_like(position, none)
        if skip_unobserved
        else position_ids[:, 0]
    )
    position = torch.where(has, position, missing)
    same = group_ids[:, None] == group_ids[None, :]
    broadcast = position.unsqueeze(0).expand_as(same)
    big = torch.full_like(broadcast, none)
    vals = torch.where(same, broadcast, big)
    per_group = vals.amin(dim=-1)
    if not skip_unobserved:
        return per_group
    fallback = position_ids[:, -1]
    return torch.where(per_group == none, fallback, per_group)


def patch_coreml_length1_scalar_cast() -> None:
    """Squeeze length-1 constant casts before coremltools calls ``int()``.

    coremltools 9 ``_cast`` does ``dtype(x.val)`` for a folded constant.
    A length-1 NumPy value (batch 1 ``Tensor.int`` / ``aten::Int``) is not a
    0-d array, so ``int(array)`` raises ``TypeError``. The integer is the
    same value either way. This does not add an ``aten::Int`` converter for
    symbolic sizes.
    """
    import coremltools.converters.mil.frontend.torch.ops as torch_ops
    import numpy as np

    if getattr(torch_ops, "_aegis_length1_cast", False):
        return
    mb = torch_ops.mb

    def _cast(context, node, dtype, dtype_name):  # type: ignore[no-untyped-def]
        inputs = torch_ops._get_inputs(context, node, expected=1)
        value = inputs[0]
        if not (
            len(value.shape) == 0 or np.all([dim == 1 for dim in value.shape])
        ):
            raise ValueError(
                "input to cast must be either a scalar or a length 1 tensor"
            )
        if value.can_be_folded_to_const():
            raw = value.val
            if isinstance(raw, np.ndarray):
                raw = raw.reshape(-1)[0].item()
            if isinstance(raw, dtype):
                result = value
            else:
                result = mb.const(val=dtype(raw), name=node.name)
        elif len(value.shape) > 0:
            squeezed = mb.squeeze(x=value, name=node.name + "_item")
            result = mb.cast(x=squeezed, dtype=dtype_name, name=node.name)
        else:
            result = mb.cast(x=value, dtype=dtype_name, name=node.name)
        context.add(result, node.name)

    torch_ops._cast = _cast
    torch_ops._aegis_length1_cast = True


def register_coreml_arcsinh_alias() -> None:
    """Map traced ``aten::arcsinh`` onto coremltools' ``asinh`` converter.

    Torch names the op ``arcsinh``. coremltools 9 registers the MIL ``asinh``
    converter under ``asinh`` only. The converter body is unchanged.
    """
    from coremltools.converters.mil.frontend.torch.torch_op_registry import (
        _TORCH_OPS_REGISTRY,
    )

    converter = _TORCH_OPS_REGISTRY.get_func("asinh")
    if converter is None:
        return
    if _TORCH_OPS_REGISTRY.get_func("arcsinh") is None:
        _TORCH_OPS_REGISTRY.set_func_by_name(converter, "arcsinh")


@contextmanager
def export_safe_numerics(model: nn.Module) -> Iterator[None]:
    """Install Core ML-friendly numerics, then restore the originals.

    Args:
        model: Loaded Chronos-3 module whose ``patch.forward`` is replaced.

    Yields:
        None. The rewrites are active inside the ``with`` block.
    """
    import chronos.chronos3.model as chronos_model

    original_torch_nanmean = torch.nanmean
    original_tensor_nanmean = torch.Tensor.nanmean
    original_cummax = torch.Tensor.cummax
    original_or = torch.Tensor.__or__
    original_new_ones = torch.Tensor.new_ones
    original_new_zeros = torch.Tensor.new_zeros
    original_new_full = torch.Tensor.new_full
    original_pad = torch.nn.functional.pad
    original_clamp_min = torch.Tensor.clamp_min
    original_isfinite = torch.isfinite
    original_arcsinh = torch.arcsinh
    original_asinh = getattr(torch, "asinh", None)
    original_patch = model.patch.forward
    original_first = chronos_model._first_observed_position

    def _patched_forward(x: torch.Tensor) -> torch.Tensor:
        return _reshape_patch(model.patch, x)

    torch.nanmean = _nanmean  # type: ignore[assignment]
    torch.Tensor.nanmean = _tensor_nanmean  # type: ignore[method-assign]
    torch.Tensor.cummax = _cummax  # type: ignore[method-assign]
    torch.Tensor.__or__ = _bool_or  # type: ignore[method-assign]
    torch.Tensor.new_ones = _new_ones  # type: ignore[method-assign]
    torch.Tensor.new_zeros = _new_zeros  # type: ignore[method-assign]
    torch.Tensor.new_full = _new_full  # type: ignore[method-assign]
    torch.nn.functional.pad = _pad  # type: ignore[assignment]
    torch.Tensor.clamp_min = _clamp_min  # type: ignore[method-assign]
    torch.isfinite = _isfinite  # type: ignore[assignment]
    torch.arcsinh = _arcsinh  # type: ignore[assignment]
    if original_asinh is not None:
        torch.asinh = _arcsinh  # type: ignore[assignment]
    model.patch.forward = _patched_forward  # type: ignore[method-assign]
    chronos_model._first_observed_position = _first_observed_position
    try:
        yield
    finally:
        torch.nanmean = original_torch_nanmean  # type: ignore[assignment]
        torch.Tensor.nanmean = original_tensor_nanmean  # type: ignore[method-assign]
        torch.Tensor.cummax = original_cummax  # type: ignore[method-assign]
        torch.Tensor.__or__ = original_or  # type: ignore[method-assign]
        torch.Tensor.new_ones = original_new_ones  # type: ignore[method-assign]
        torch.Tensor.new_zeros = original_new_zeros  # type: ignore[method-assign]
        torch.Tensor.new_full = original_new_full  # type: ignore[method-assign]
        torch.nn.functional.pad = original_pad  # type: ignore[assignment]
        torch.Tensor.clamp_min = original_clamp_min  # type: ignore[method-assign]
        torch.isfinite = original_isfinite  # type: ignore[assignment]
        torch.arcsinh = original_arcsinh  # type: ignore[assignment]
        if original_asinh is not None:
            torch.asinh = original_asinh  # type: ignore[assignment]
        model.patch.forward = original_patch  # type: ignore[method-assign]
        chronos_model._first_observed_position = original_first
