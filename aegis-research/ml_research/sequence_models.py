"""GPU-accelerated 1D Causal TCN challenger for multi-year Cohort 2."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class _CausalConvBlock(nn.Module):
    """Left-padded causal 1D residual block."""

    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size, dilation=dilation
        )
        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size, dilation=dilation
        )
        self.drop = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0))
        h = F.gelu(self.conv1(h))
        h = self.drop(h)
        h = F.pad(h, (self.pad, 0))
        h = F.gelu(self.conv2(h))
        return x + self.drop(h)


class _TCNNet(nn.Module):
    """Compact 3-block causal TCN outputting (q05, point, q95)."""

    def __init__(self, in_channels: int, hidden: int = 32) -> None:
        super().__init__()
        self.proj = nn.Conv1d(in_channels, hidden, kernel_size=1)
        self.blocks = nn.Sequential(
            _CausalConvBlock(hidden, kernel_size=3, dilation=1),
            _CausalConvBlock(hidden, kernel_size=3, dilation=2),
            _CausalConvBlock(hidden, kernel_size=3, dilation=4),
        )
        self.head = nn.Linear(hidden, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        h = self.proj(x)
        h = self.blocks(h)
        last = h[:, :, -1]
        return self.head(last)


def _pinball_loss(
    pred: torch.Tensor, target: torch.Tensor, q: float
) -> torch.Tensor:
    err = target - pred
    return torch.mean(torch.maximum(q * err, (q - 1.0) * err))


class CausalTCNForecaster:
    """PyTorch 1D Causal TCN trained on CUDA RTX 4060 (or CPU fallback)."""

    name = "CausalTCN_GPU"

    def __init__(
        self,
        seq_len: int = 36,
        epochs: int = 12,
        batch_size: int = 512,
        lr: float = 1e-3,
    ) -> None:
        self.seq_len = seq_len
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.net: _TCNNet | None = None

    @staticmethod
    def build_sequence_tensor(
        x_2d: np.ndarray, seq_len: int = 36
    ) -> np.ndarray:
        """Build causal sliding windows (N, C, seq_len) with zero leakage."""
        n, c = x_2d.shape
        x_clean = np.nan_to_num(x_2d, nan=0.0).astype(np.float32)
        out = np.zeros((n, c, seq_len), dtype=np.float32)
        for i in range(n):
            start = max(0, i - seq_len + 1)
            win = x_clean[start : i + 1]
            length = win.shape[0]
            out[i, :, seq_len - length :] = win.T
        return out

    def fit(self, x_seq: np.ndarray, y: np.ndarray) -> CausalTCNForecaster:
        """Train TCN on train sequences using internal tail for early stop."""
        torch.manual_seed(42)
        n = x_seq.shape[0]
        split = max(1, int(0.85 * n))
        x_tr, y_tr = x_seq[:split], y[:split]
        x_va, y_va = x_seq[split:], y[split:]

        self.mean = np.mean(x_tr, axis=(0, 2), keepdims=True)
        self.std = np.std(x_tr, axis=(0, 2), keepdims=True) + 1e-6

        x_tr_n = ((x_tr - self.mean) / self.std).astype(np.float32)
        x_va_n = ((x_va - self.mean) / self.std).astype(np.float32)

        self.net = _TCNNet(in_channels=x_seq.shape[1], hidden=32).to(
            self.device
        )
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr)
        ds = TensorDataset(
            torch.from_numpy(x_tr_n),
            torch.from_numpy(y_tr.astype(np.float32)),
        )
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        best_val = float("inf")
        best_state = None
        x_va_t = torch.from_numpy(x_va_n).to(self.device)
        y_va_t = torch.from_numpy(y_va.astype(np.float32)).to(self.device)

        for _ in range(self.epochs):
            self.net.train()
            for bx, by in loader:
                bx = bx.to(self.device)
                by = by.to(self.device)
                opt.zero_grad()
                out = self.net(bx)
                loss = (
                    F.huber_loss(out[:, 1], by, delta=10.0)
                    + _pinball_loss(out[:, 0], by, 0.05)
                    + _pinball_loss(out[:, 2], by, 0.95)
                )
                loss.backward()
                opt.step()

            if len(x_va) > 0:
                self.net.eval()
                with torch.no_grad():
                    v_out = self.net(x_va_t)
                    v_loss = float(
                        F.huber_loss(v_out[:, 1], y_va_t, delta=10.0).item()
                    )
                if v_loss < best_val:
                    best_val = v_loss
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in self.net.state_dict().items()
                    }

        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict_quantiles(
        self, x_seq: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (point, q05, q95) predictions."""
        assert self.net is not None and self.mean is not None
        assert self.std is not None
        x_n = ((x_seq - self.mean) / self.std).astype(np.float32)
        self.net.eval()
        preds: list[np.ndarray] = []
        with torch.no_grad():
            for st in range(0, len(x_n), 2048):
                bx = torch.from_numpy(x_n[st : st + 2048]).to(self.device)
                preds.append(self.net(bx).cpu().numpy())
        arr = np.concatenate(preds, axis=0)
        pt = arr[:, 1].astype(np.float64)
        lo = np.minimum(arr[:, 0].astype(np.float64), pt)
        hi = np.maximum(arr[:, 2].astype(np.float64), pt)
        return pt, lo, hi


class _GRUNet(nn.Module):
    """Compact 1-layer GRU outputting (q05, point, q95)."""

    def __init__(self, in_channels: int, hidden: int = 32) -> None:
        super().__init__()
        self.gru = nn.GRU(in_channels, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L) -> (B, L, C)
        out, _ = self.gru(x.transpose(1, 2))
        return self.head(out[:, -1, :])


class CompactGRUForecaster(CausalTCNForecaster):
    """Compact PyTorch GRU challenger trained on CUDA RTX 4060."""

    name = "CompactGRU_GPU"

    def fit(self, x_seq: np.ndarray, y: np.ndarray) -> CompactGRUForecaster:
        """Train compact GRU on train sequences."""
        torch.manual_seed(42)
        n = x_seq.shape[0]
        split = max(1, int(0.85 * n))
        x_tr, y_tr = x_seq[:split], y[:split]
        x_va, y_va = x_seq[split:], y[split:]

        self.mean = np.mean(x_tr, axis=(0, 2), keepdims=True)
        self.std = np.std(x_tr, axis=(0, 2), keepdims=True) + 1e-6

        x_tr_n = ((x_tr - self.mean) / self.std).astype(np.float32)
        x_va_n = ((x_va - self.mean) / self.std).astype(np.float32)

        self.net = _GRUNet(in_channels=x_seq.shape[1], hidden=32).to(  # type: ignore[assignment]
            self.device
        )
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr)
        ds = TensorDataset(
            torch.from_numpy(x_tr_n),
            torch.from_numpy(y_tr.astype(np.float32)),
        )
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        best_val = float("inf")
        best_state = None
        x_va_t = torch.from_numpy(x_va_n).to(self.device)
        y_va_t = torch.from_numpy(y_va.astype(np.float32)).to(self.device)

        for _ in range(self.epochs):
            self.net.train()
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                opt.zero_grad()
                out = self.net(bx)
                loss = (
                    F.huber_loss(out[:, 1], by, delta=10.0)
                    + _pinball_loss(out[:, 0], by, 0.05)
                    + _pinball_loss(out[:, 2], by, 0.95)
                )
                loss.backward()
                opt.step()

            if len(x_va) > 0:
                self.net.eval()
                with torch.no_grad():
                    v_loss = float(
                        F.huber_loss(
                            self.net(x_va_t)[:, 1], y_va_t, delta=10.0
                        ).item()
                    )
                if v_loss < best_val:
                    best_val = v_loss
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in self.net.state_dict().items()
                    }
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self
