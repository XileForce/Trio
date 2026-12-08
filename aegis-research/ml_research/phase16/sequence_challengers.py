"""Compact LSTM and explicit-attention PatchTST challengers.

PatchTST uses matmul attention with patch counts fixed on the module.
``nn.TransformerEncoder`` and ``nn.MultiheadAttention`` are not used:
Workstream C found that the stock encoder emits ``aten::Int`` and Core ML
conversion stops, while the same sizes with explicit matmul export.
Compact LSTM stays on ``nn.LSTM``, which converted in that probe.

Both heads emit a joint 5-minute path. Quantiles are ordered with a
softplus gap around the median. Missing inputs are a mask channel, not a
silent zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml_research.phase16.framework import (
    RESEARCH_ONLY,
    ForecastDistribution,
    ResearchInputContract,
    ResearchModelRegistry,
    ResearchModelSpec,
    ResearchTrainingConfig,
)

QUANTILES: tuple[float, ...] = (0.05, 0.5, 0.95)
STEP_MINUTES = 5


def set_torch_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pack_channels(history: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Value plus mask. An observed zero stays distinct from a missing bin."""
    values = np.asarray(history, dtype=np.float32)
    mask = np.asarray(observed, dtype=np.float32)
    if values.shape != mask.shape:
        raise ValueError("History and mask shapes differ.")
    filled = np.where(mask > 0.0, values, 0.0).astype(np.float32)
    return np.stack([filled, mask], axis=-1)


class _ExplicitAttentionBlock(nn.Module):
    """One pre-norm block. Patch count and head width are Python ints."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_patches: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must divide evenly across heads.")
        self.n_heads = int(n_heads)
        self.d_head = int(d_model // n_heads)
        self.n_patches = int(n_patches)
        self.scale = float(self.d_head) ** -0.5
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        hidden = self.norm1(tokens)
        query, key, value = self.qkv(hidden).chunk(3, dim=-1)
        query = query.reshape(
            -1, self.n_patches, self.n_heads, self.d_head
        ).permute(0, 2, 1, 3)
        key = key.reshape(
            -1, self.n_patches, self.n_heads, self.d_head
        ).permute(0, 2, 1, 3)
        value = value.reshape(
            -1, self.n_patches, self.n_heads, self.d_head
        ).permute(0, 2, 1, 3)
        scores = torch.matmul(query, key.transpose(-1, -2)) * self.scale
        weights = torch.softmax(scores, dim=-1)
        mixed = torch.matmul(weights, value)
        mixed = mixed.permute(0, 2, 1, 3).reshape(
            -1, self.n_patches, self.n_heads * self.d_head
        )
        tokens = tokens + self.drop(self.proj(mixed))
        tokens = tokens + self.drop(self.ff(self.norm2(tokens)))
        return tokens


class ExplicitPatchTST(nn.Module):
    """Compact PatchTST with a direct multi-horizon quantile head."""

    def __init__(
        self,
        n_channels: int,
        context_length: int,
        patch_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        horizon: int,
        channel_independent: bool,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if context_length % patch_size != 0:
            raise ValueError("Context length must be a multiple of patch size.")
        if n_layers < 1:
            raise ValueError("PatchTST depth must be at least 1.")
        self.n_channels = int(n_channels)
        self.context_length = int(context_length)
        self.patch_size = int(patch_size)
        self.n_patches = int(context_length // patch_size)
        self.d_model = int(d_model)
        self.horizon = int(horizon)
        self.n_quantiles = len(QUANTILES)
        self.channel_independent = bool(channel_independent)
        self.patch_proj: nn.Linear | None
        self.channel_proj: nn.Linear | None
        if channel_independent:
            self.patch_proj = None
            self.channel_proj = nn.Linear(patch_size, d_model)
        else:
            self.patch_proj = nn.Linear(patch_size * n_channels, d_model)
            self.channel_proj = None
        self.blocks = nn.ModuleList(
            [
                _ExplicitAttentionBlock(
                    d_model, n_heads, self.n_patches, dropout
                )
                for _ in range(n_layers)
            ]
        )
        width = (
            d_model
            if n_channels == 1 or not channel_independent
            else (d_model * 2)
        )
        self.token_width = int(width)
        self.head = nn.Linear(
            self.n_patches * self.token_width, horizon * self.n_quantiles
        )

    def _tokens(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.channel_independent:
            assert self.channel_proj is not None
            patches = inputs.reshape(
                -1, self.n_patches, self.patch_size, self.n_channels
            ).permute(0, 3, 1, 2)
            flat = patches.reshape(-1, self.n_patches, self.patch_size)
            tokens = self.channel_proj(flat)
            for block in self.blocks:
                tokens = block(tokens)
            tokens = tokens.reshape(
                -1, self.n_channels, self.n_patches, self.d_model
            )
            glucose = tokens[:, :1]
            if self.n_channels == 1:
                return glucose[:, 0]
            covariates = tokens[:, 1:].mean(dim=1)
            return torch.cat([glucose[:, 0], covariates], dim=-1)
        assert self.patch_proj is not None
        patches = inputs.reshape(
            -1, self.n_patches, self.patch_size * self.n_channels
        )
        tokens = self.patch_proj(patches)
        for block in self.blocks:
            tokens = block(tokens)
        return tokens

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        tokens = self._tokens(inputs)
        flat = tokens.reshape(-1, self.n_patches * self.token_width)
        raw = self.head(flat).reshape(-1, self.horizon, self.n_quantiles)
        median = raw[:, :, 1:2]
        low = median - F.softplus(raw[:, :, 0:1])
        high = median + F.softplus(raw[:, :, 2:3])
        return torch.cat([low, median, high], dim=-1)


class CompactLSTM(nn.Module):
    """Single-layer or stacked LSTM with the same quantile head."""

    def __init__(
        self,
        n_channels: int,
        hidden: int,
        n_layers: int,
        horizon: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError("LSTM depth must be at least 1.")
        self.horizon = int(horizon)
        self.n_quantiles = len(QUANTILES)
        self.lstm = nn.LSTM(
            input_size=n_channels,
            hidden_size=hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden, horizon * self.n_quantiles)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        _outputs, (hidden, _cell) = self.lstm(inputs)
        raw = self.head(hidden[-1]).reshape(-1, self.horizon, self.n_quantiles)
        median = raw[:, :, 1:2]
        low = median - F.softplus(raw[:, :, 0:1])
        high = median + F.softplus(raw[:, :, 2:3])
        return torch.cat([low, median, high], dim=-1)


def _pinball(
    pred: torch.Tensor,
    target: torch.Tensor,
    sample_weight: torch.Tensor | None,
) -> torch.Tensor:
    quantiles = pred.new_tensor(QUANTILES).view(1, 1, -1)
    err = target.unsqueeze(-1) - pred
    loss = torch.maximum(quantiles * err, (quantiles - 1.0) * err)
    finite = torch.isfinite(target)
    loss = torch.where(finite.unsqueeze(-1), loss, torch.zeros_like(loss))
    if sample_weight is None:
        denom = finite.sum().clamp_min(1).to(loss.dtype) * loss.shape[-1]
        return loss.sum() / denom
    weights = sample_weight.to(loss.dtype).view(-1, 1, 1)
    weighted = loss * weights
    denom = (finite.unsqueeze(-1).to(loss.dtype) * weights).sum().clamp_min(1.0)
    return weighted.sum() / denom


@dataclass
class SequenceFitConfig:
    """Local knobs for one compact sequence fit."""

    seed: int = 42
    max_epochs: int = 8
    patience: int = 2
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    context_length: int = 144
    horizon: int = 48
    hidden: int = 32
    n_layers: int = 1
    dropout: float = 0.1
    patch_size: int = 16
    d_model: int = 32
    n_heads: int = 4
    channel_independent: bool = False
    use_bf16: bool = True


class _SequenceForecaster:
    """Shared chronological fit for the compact sequence models."""

    name = "sequence"
    family = "sequence"

    def __init__(self, config: SequenceFitConfig) -> None:
        self.config = config
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.mean = 0.0
        self.std = 1.0
        self.y_mean = 0.0
        self.y_std = 1.0
        self.net: nn.Module | None = None
        self.best_val = float("inf")
        self.epochs_ran = 0
        self.stopped_early = False

    def _scale(self, features: np.ndarray, fit: bool) -> np.ndarray:
        out = np.asarray(features, dtype=np.float32).copy()
        if out.ndim != 3:
            raise ValueError("Sequence features must be (N, L, C).")
        if fit:
            observed = out[:, :, 1] > 0.0
            vals = out[:, :, 0][observed]
            if vals.size == 0:
                self.mean, self.std = 0.0, 1.0
            else:
                self.mean = float(np.mean(vals))
                self.std = float(np.std(vals) + 1e-6)
        out[:, :, 0] = (out[:, :, 0] - self.mean) / self.std
        out[:, :, 0] = np.where(out[:, :, 1] > 0.0, out[:, :, 0], 0.0)
        return out

    def _fit_target_scale(self, labels: np.ndarray) -> None:
        finite = labels[np.isfinite(labels)]
        if finite.size == 0:
            self.y_mean, self.y_std = 0.0, 1.0
            return
        self.y_mean = float(finite.mean())
        self.y_std = float(finite.std() + 1e-6)

    def _standardize_targets(self, labels: np.ndarray) -> np.ndarray:
        out = np.asarray(labels, dtype=np.float32).copy()
        finite = np.isfinite(out)
        out[finite] = (out[finite] - np.float32(self.y_mean)) / np.float32(
            self.y_std
        )
        return out

    def _new_net(self, n_channels: int) -> nn.Module:
        raise NotImplementedError

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        sample_weight: np.ndarray | None = None,
        on_epoch: Any | None = None,
        resume: bool = False,
    ) -> _SequenceForecaster:
        cfg = self.config
        set_torch_seed(cfg.seed)
        x_all = np.asarray(features, dtype=np.float32)
        y_all = np.asarray(labels, dtype=np.float32)
        if x_all.shape[1] != cfg.context_length:
            raise ValueError("Feature length does not match context_length.")
        if y_all.shape[1] != cfg.horizon:
            raise ValueError("Label horizon does not match the head.")
        n = x_all.shape[0]
        split = max(1, int(n * 0.85))
        if split >= n:
            split = max(1, n - 1)
        if resume and self.net is None:
            raise RuntimeError("resume requires an existing network.")
        x_fit = self._scale(x_all[:split], fit=not resume)
        x_val = self._scale(x_all[split:], fit=False)
        if not resume:
            self._fit_target_scale(y_all[:split])
        y_fit = self._standardize_targets(y_all[:split])
        y_val = self._standardize_targets(y_all[split:])
        weights = None
        if sample_weight is not None:
            weights = np.asarray(sample_weight, dtype=np.float32)
            if weights.shape[0] != n:
                raise ValueError("Sample weight length does not match rows.")
        w_fit = None if weights is None else weights[:split]
        if not resume:
            self.net = self._new_net(x_all.shape[-1]).to(self.device)
        else:
            assert self.net is not None
            self.net = self.net.to(self.device)
        opt = torch.optim.AdamW(
            self.net.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        best_state: dict[str, torch.Tensor] | None = None
        self.best_val = float("inf")
        stale = 0
        use_bf16 = (
            cfg.use_bf16
            and self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        x_val_t = torch.from_numpy(x_val)
        y_val_t = torch.from_numpy(y_val)
        for epoch in range(cfg.max_epochs):
            self.net.train()
            order = np.random.permutation(x_fit.shape[0])
            for start in range(0, x_fit.shape[0], cfg.batch_size):
                batch = order[start : start + cfg.batch_size]
                xb = torch.from_numpy(x_fit[batch]).to(self.device)
                yb = torch.from_numpy(y_fit[batch]).to(self.device)
                wb = None
                if w_fit is not None:
                    wb = torch.from_numpy(w_fit[batch]).to(self.device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=use_bf16,
                ):
                    loss = _pinball(self.net(xb), yb, wb)
                loss.backward()
                opt.step()
            val_loss = self._val_loss(x_val_t, y_val_t, use_bf16)
            self.epochs_ran = epoch + 1
            if on_epoch is not None:
                on_epoch(epoch, val_loss)
            if val_loss + 1e-6 < self.best_val:
                self.best_val = val_loss
                stale = 0
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.net.state_dict().items()
                }
            else:
                stale += 1
                if stale >= cfg.patience:
                    self.stopped_early = True
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def _val_loss(
        self, x_val: torch.Tensor, y_val: torch.Tensor, use_bf16: bool
    ) -> float:
        assert self.net is not None
        if x_val.shape[0] == 0:
            return float("inf")
        self.net.eval()
        total = 0.0
        count = 0
        with torch.no_grad():
            for start in range(0, x_val.shape[0], self.config.batch_size):
                xb = x_val[start : start + self.config.batch_size].to(
                    self.device
                )
                yb = y_val[start : start + self.config.batch_size].to(
                    self.device
                )
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=use_bf16,
                ):
                    loss = _pinball(self.net(xb), yb, None)
                total += float(loss.item()) * xb.shape[0]
                count += int(xb.shape[0])
        return total / max(count, 1)

    def predict_quantiles(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.net is None:
            raise RuntimeError("Sequence model has not been fit.")
        scaled = self._scale(features, fit=False)
        self.net.eval()
        parts: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, scaled.shape[0], self.config.batch_size):
                xb = torch.from_numpy(
                    scaled[start : start + self.config.batch_size]
                ).to(self.device)
                parts.append(self.net(xb).float().cpu().numpy())
        quantiles = np.concatenate(parts, axis=0).astype(np.float64)
        quantiles = quantiles * self.y_std + self.y_mean
        point = quantiles[:, :, 1]
        low = quantiles[:, :, 0]
        high = quantiles[:, :, 2]
        return point, low, high, quantiles

    def predict_distribution(
        self, features: np.ndarray, step: int
    ) -> ForecastDistribution:
        point, low, high, _quantiles = self.predict_quantiles(features)
        mask = features[:, -1, 1] > 0.0
        abstained = ~mask
        pt = point[:, step].copy()
        lo = low[:, step].copy()
        hi = high[:, step].copy()
        pt[abstained] = np.nan
        lo[abstained] = np.nan
        hi[abstained] = np.nan
        return ForecastDistribution(
            point=pt,
            quantiles={0.05: lo, 0.5: pt.copy(), 0.95: hi},
            abstained=abstained,
        )

    def state_payload(self) -> dict[str, Any]:
        if self.net is None:
            raise RuntimeError("Sequence model has not been fit.")
        return {
            "family": self.family,
            "config": self.config.__dict__.copy(),
            "mean": self.mean,
            "std": self.std,
            "y_mean": self.y_mean,
            "y_std": self.y_std,
            "state_dict": {
                key: value.detach().cpu()
                for key, value in self.net.state_dict().items()
            },
            "best_val": self.best_val,
            "epochs_ran": self.epochs_ran,
            "stopped_early": self.stopped_early,
        }


class CompactLSTMForecaster(_SequenceForecaster):
    name = "lstm_compact"
    family = "LSTM"

    def _new_net(self, n_channels: int) -> nn.Module:
        cfg = self.config
        return CompactLSTM(
            n_channels=n_channels,
            hidden=cfg.hidden,
            n_layers=cfg.n_layers,
            horizon=cfg.horizon,
            dropout=cfg.dropout,
        )


class CompactPatchTSTForecaster(_SequenceForecaster):
    name = "patchtst_compact"
    family = "PatchTST"

    def _new_net(self, n_channels: int) -> nn.Module:
        cfg = self.config
        return ExplicitPatchTST(
            n_channels=n_channels,
            context_length=cfg.context_length,
            patch_size=cfg.patch_size,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            horizon=cfg.horizon,
            channel_independent=cfg.channel_independent,
            dropout=cfg.dropout,
        )


def load_sequence_forecaster(path: str | Path) -> _SequenceForecaster:
    """Reload a compact checkpoint. The file stays a local research weight."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    family = str(payload["family"])
    config = SequenceFitConfig(**dict(payload["config"]))
    if family == "LSTM":
        model: _SequenceForecaster = CompactLSTMForecaster(config)
    elif family == "PatchTST":
        model = CompactPatchTSTForecaster(config)
    else:
        raise ValueError(f"Unknown sequence family: {family}")
    model.mean = float(payload["mean"])
    model.std = float(payload["std"])
    model.y_mean = float(payload["y_mean"])
    model.y_std = float(payload["y_std"])
    model.best_val = float(payload["best_val"])
    model.epochs_ran = int(payload["epochs_ran"])
    model.stopped_early = bool(payload["stopped_early"])
    model.net = model._new_net(2)
    model.net.load_state_dict(payload["state_dict"])
    model.net.to(model.device)
    model.net.eval()
    return model


def _sequence_contract(context: int) -> ResearchInputContract:
    horizons = (30, 60, 120, 180, 240)
    return ResearchInputContract(
        schema_id="causal_sequence_v1",
        feature_groups=("cgm_sequence", "missingness", "past_covariates"),
        context_length=context,
        horizon_minutes=horizons,
        native_contract_version="aegis.native_obs.v1",
        column_index=(("glucose", 0), ("glucose_observed", 1)),
    )


def _sequence_spec(
    model_id: str,
    family: str,
    architecture_version: str,
    context: int,
) -> ResearchModelSpec:
    contract = _sequence_contract(context)
    return ResearchModelSpec(
        model_id=model_id,
        family=family,
        architecture_version=architecture_version,
        checkpoint_revision="none",
        training_state="from_scratch",
        input_schema=contract.schema_id,
        feature_groups=contract.feature_groups,
        context_length=context,
        horizon=(30, 60, 120, 180, 240),
        personalization_method="full_fit",
        artifact_format="torch_state_dict",
        runtime_requirements=("torch",),
        research_only_restrictions=RESEARCH_ONLY,
        mobile_export_contract="NATIVE_VALIDATION_REQUIRED",
        tier="A",
        incumbent=False,
        trajectory_kind="joint_sequence",
        input_contract=contract,
    )


def register_sequence_challengers(
    registry: ResearchModelRegistry,
    *,
    context_length: int = 144,
) -> None:
    """Replace the reserved LSTM and PatchTST slots with trainable specs."""

    def lstm_factory(
        spec: ResearchModelSpec, training: ResearchTrainingConfig
    ) -> CompactLSTMForecaster:
        del spec
        cfg = SequenceFitConfig(
            seed=training.seed,
            max_epochs=training.max_epochs or 8,
            context_length=context_length,
        )
        return CompactLSTMForecaster(cfg)

    def patch_factory(
        spec: ResearchModelSpec, training: ResearchTrainingConfig
    ) -> CompactPatchTSTForecaster:
        del spec
        cfg = SequenceFitConfig(
            seed=training.seed,
            max_epochs=training.max_epochs or 8,
            context_length=context_length,
        )
        return CompactPatchTSTForecaster(cfg)

    registry.register_challenger(
        _sequence_spec(
            "lstm_compact", "LSTM", "lstm_compact_v1", context_length
        ),
        lstm_factory,
    )
    registry.register_challenger(
        _sequence_spec(
            "patchtst_compact",
            "PatchTST",
            "patchtst_explicit_mha_v1",
            context_length,
        ),
        patch_factory,
    )


def build_multivariate_sequence(*args: Any, **kwargs: Any) -> Any:
    """Causal LSTM and PatchTST channels. Missing treatment is not zero."""
    from ml_research.phase17.sequence_contract import (
        build_causal_sequences,
    )

    return build_causal_sequences(*args, **kwargs)
