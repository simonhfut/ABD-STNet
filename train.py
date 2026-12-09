# -*- coding: utf-8 -*-
"""ABD-STNet: Adaptive Baseline-Deviation Spatio-Temporal Network.

End-to-end forecasting with node-adaptive decomposition, a baseline branch
with fixed local propagation, and a deviation branch with local and dynamic
propagation. The hotspot head provides auxiliary supervision only.

Includes data loading, model definition, auxiliary losses, training, and
validation/test evaluation. Internal routine/burst identifiers are retained
for compatibility with the original implementation.
See README.md for input formats and execution commands.
"""

import os
import math
import json
import time
import random
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# -----------------------------
# Utils
# -----------------------------

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def rmse_np(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size > 0 else float("nan")


def mae_np(x: np.ndarray) -> float:
    return float(np.mean(np.abs(x))) if x.size > 0 else float("nan")


def probability_to_logit(value: float) -> float:
    value = min(max(float(value), 1e-4), 1.0 - 1e-4)
    return math.log(value / (1.0 - value))


@contextmanager
def preserve_torch_rng_state():
    """Initialize an ablation-only module without shifting backbone RNG order.

    This keeps shared backbone parameters identical across controlled variants
    for the same seed. Differences therefore come from the enabled component
    rather than accidental re-initialization downstream.
    All model modules are constructed on CPU before ``model.to(device)``, so the
    CPU RNG state is the relevant state to preserve here.
    """
    state = torch.get_rng_state()
    try:
        yield
    finally:
        torch.set_rng_state(state)


@dataclass
class SplitInfo:
    train_samples: int
    val_samples: int
    test_samples: int
    train_target_dates: Tuple[str, str]
    val_target_dates: Tuple[str, str]
    test_target_dates: Tuple[str, str]


# -----------------------------
# window data helpers
# -----------------------------

def encode_category_dir(name: str) -> str:
    """Encode Chinese category name into the #Uxxxx folder style used by processed MSTEM data."""
    return "".join(f"#U{ord(ch):04x}" for ch in str(name))


def resolve_dataset_dir(processed_root: str, dataset: str) -> str:
    candidates = [dataset]
    for ds in candidates:
        path = os.path.join(processed_root, ds)
        if os.path.isdir(path):
            return path
    raise FileNotFoundError(
        f"Cannot find dataset directory for dataset={dataset}. Tried {candidates} under {processed_root}."
    )


def resolve_category_dir(dataset_dir: str, category: str) -> str:
    """Resolve exact/encoded/case-insensitive category folder under one dataset directory."""
    category = str(category)
    dirs = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]

    if category in dirs:
        return os.path.join(dataset_dir, category)
    for d in dirs:
        if d.strip() == category.strip():
            return os.path.join(dataset_dir, d)

    enc = encode_category_dir(category)
    if enc in dirs:
        return os.path.join(dataset_dir, enc)

    for d in dirs:
        if d.lower() == category.lower():
            return os.path.join(dataset_dir, d)

    event_index_path = os.path.join(dataset_dir, "event_index.csv")
    if os.path.exists(event_index_path):
        try:
            df = pd.read_csv(event_index_path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(event_index_path, encoding="gbk")
        name_col = None
        for cand in ["event_name", "category", "name"]:
            if cand in df.columns:
                name_col = cand
                break
        if name_col is not None:
            names = df[name_col].astype(str).tolist()
            for nm in names:
                if nm == category or nm.strip() == category.strip():
                    enc2 = encode_category_dir(nm)
                    if enc2 in dirs:
                        return os.path.join(dataset_dir, enc2)
                    if nm in dirs:
                        return os.path.join(dataset_dir, nm)

    raise FileNotFoundError(
        f"Cannot resolve category folder for category={category} under {dataset_dir}. Existing dirs={dirs[:30]}"
    )


def _load_npy_required(folder: str, name: str) -> np.ndarray:
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing required file: {path}")
    return np.load(path)


def normalize_x_shape(x: np.ndarray, grid_h: int, grid_w: int, input_len: int, name: str) -> np.ndarray:
    """Return X as [B,T,H,W] from MSTEM-window X, usually [B,H,W,T]."""
    if x.ndim != 4:
        raise ValueError(f"{name} must be 4-D, got shape={x.shape}")
    if x.shape[1] == input_len and x.shape[2] == grid_h and x.shape[3] == grid_w:
        out = x
    elif x.shape[1] == grid_h and x.shape[2] == grid_w and x.shape[3] == input_len:
        out = np.transpose(x, (0, 3, 1, 2))
    else:
        raise ValueError(
            f"Cannot infer {name} shape. Got {x.shape}; expected [B,T,H,W] or [B,H,W,T] "
            f"with T={input_len}, H={grid_h}, W={grid_w}."
        )
    return out.astype(np.float32)


def normalize_y_shape(y: np.ndarray, grid_h: int, grid_w: int, name: str) -> np.ndarray:
    if y.ndim != 3:
        raise ValueError(f"{name} must be 3-D [B,H,W], got shape={y.shape}")
    if y.shape[1] != grid_h or y.shape[2] != grid_w:
        raise ValueError(f"{name} shape mismatch: got {y.shape}, expected [B,{grid_h},{grid_w}]")
    return y.astype(np.float32)


def infer_grid_and_input_len(folder: str, args) -> Tuple[int, int, int]:
    x_train_raw = _load_npy_required(folder, "X_train.npy")
    if x_train_raw.ndim != 4:
        raise ValueError(f"X_train.npy must be 4-D, got {x_train_raw.shape}")

    input_len = int(args.input_len)
    grid_h = int(args.grid_h)
    grid_w = int(args.grid_w)

    if input_len <= 0:
        input_len = int(x_train_raw.shape[-1])
    if grid_h <= 0 or grid_w <= 0:
        if x_train_raw.shape[-1] == input_len:
            grid_h, grid_w = int(x_train_raw.shape[1]), int(x_train_raw.shape[2])
        elif x_train_raw.shape[1] == input_len:
            grid_h, grid_w = int(x_train_raw.shape[2]), int(x_train_raw.shape[3])
        else:
            raise ValueError(f"Cannot infer grid size from X_train shape={x_train_raw.shape}, input_len={input_len}")
    return int(grid_h), int(grid_w), int(input_len)


def build_split_info_from_date_index(dataset_dir: str, input_len: int, n_train: int, n_val: int, n_test: int) -> SplitInfo:
    date_path = os.path.join(dataset_dir, "date_index.csv")
    total = n_train + n_val + n_test
    if not os.path.exists(date_path):
        return SplitInfo(n_train, n_val, n_test, ("unknown", "unknown"), ("unknown", "unknown"), ("unknown", "unknown"))
    try:
        df = pd.read_csv(date_path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(date_path, encoding="gbk")
    if "date" not in df.columns:
        return SplitInfo(n_train, n_val, n_test, ("unknown", "unknown"), ("unknown", "unknown"), ("unknown", "unknown"))
    dates = pd.to_datetime(df["date"]).tolist()
    target_dates = dates[input_len: input_len + total]
    if len(target_dates) < total:
        return SplitInfo(n_train, n_val, n_test, ("unknown", "unknown"), ("unknown", "unknown"), ("unknown", "unknown"))

    def dr(start: int, length: int) -> Tuple[str, str]:
        if length <= 0:
            return ("empty", "empty")
        return (str(pd.Timestamp(target_dates[start]).date()), str(pd.Timestamp(target_dates[start + length - 1]).date()))

    return SplitInfo(
        train_samples=n_train,
        val_samples=n_val,
        test_samples=n_test,
        train_target_dates=dr(0, n_train),
        val_target_dates=dr(n_train, n_val),
        test_target_dates=dr(n_train + n_val, n_test),
    )


def build_target_dow_from_date_index(
    dataset_dir: str,
    input_len: int,
    n_train: int,
    n_val: int,
    n_test: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Return target day-of-week arrays (Monday=0, ..., Sunday=6).

    The target calendar is known at forecasting time and therefore does not leak
    the target count.  When date_index.csv is absent or incomplete, a consistent
    modulo-7 fallback is used so public datasets without calendar metadata remain
    runnable.
    """
    total = int(n_train + n_val + n_test)
    fallback = (np.arange(total, dtype=np.int64) + int(input_len)) % 7
    all_dow = fallback
    source = "sequential_mod7_fallback"

    date_path = os.path.join(dataset_dir, "date_index.csv")
    if os.path.exists(date_path):
        try:
            try:
                df = pd.read_csv(date_path, encoding="utf-8-sig")
            except UnicodeDecodeError:
                df = pd.read_csv(date_path, encoding="gbk")
            if "date" in df.columns:
                dates = pd.to_datetime(df["date"], errors="coerce")
                target_dates = dates.iloc[input_len: input_len + total]
                if len(target_dates) == total and not target_dates.isna().any():
                    all_dow = target_dates.dt.dayofweek.to_numpy(dtype=np.int64)
                    source = "date_index.csv"
        except Exception:
            # Calendar context is helpful but must never make the original data
            # pipeline unusable. The deterministic fallback preserves alignment.
            all_dow = fallback
            source = "sequential_mod7_fallback"

    a = int(n_train)
    b = int(n_train + n_val)
    return all_dow[:a], all_dow[a:b], all_dow[b:], source


def load_mstem_window_data(processed_root: str, dataset: str, category: str, args):
    dataset_dir = resolve_dataset_dir(processed_root, dataset)
    category_dir = resolve_category_dir(dataset_dir, category)
    grid_h, grid_w, input_len = infer_grid_and_input_len(category_dir, args)

    x_train = normalize_x_shape(_load_npy_required(category_dir, "X_train.npy"), grid_h, grid_w, input_len, "X_train")
    y_train = normalize_y_shape(_load_npy_required(category_dir, "Y_train.npy"), grid_h, grid_w, "Y_train")
    x_val = normalize_x_shape(_load_npy_required(category_dir, "X_val.npy"), grid_h, grid_w, input_len, "X_val")
    y_val = normalize_y_shape(_load_npy_required(category_dir, "Y_val.npy"), grid_h, grid_w, "Y_val")
    x_test = normalize_x_shape(_load_npy_required(category_dir, "X_test.npy"), grid_h, grid_w, input_len, "X_test")
    y_test = normalize_y_shape(_load_npy_required(category_dir, "Y_test.npy"), grid_h, grid_w, "Y_test")

    split_info = build_split_info_from_date_index(
        dataset_dir=dataset_dir,
        input_len=input_len,
        n_train=len(x_train),
        n_val=len(x_val),
        n_test=len(x_test),
    )
    dow_train, dow_val, dow_test, calendar_source = build_target_dow_from_date_index(
        dataset_dir=dataset_dir,
        input_len=input_len,
        n_train=len(x_train),
        n_val=len(x_val),
        n_test=len(x_test),
    )
    meta = {
        "dataset_dir": dataset_dir,
        "category_dir": category_dir,
        "grid_h": grid_h,
        "grid_w": grid_w,
        "input_len": input_len,
        "calendar_source": calendar_source,
    }
    return (
        x_train, y_train, dow_train,
        x_val, y_val, dow_val,
        x_test, y_test, dow_test,
        split_info, meta,
    )


class MStemWindowDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, target_dow: np.ndarray):
        self.x = x.astype(np.float32)
        self.y = y.astype(np.float32)
        self.target_dow = np.asarray(target_dow, dtype=np.int64)
        if len(self.x) != len(self.y) or len(self.x) != len(self.target_dow):
            raise ValueError(
                f"X/Y/DOW sample mismatch: X={self.x.shape}, Y={self.y.shape}, "
                f"DOW={self.target_dow.shape}"
            )

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.x[idx]),
            torch.from_numpy(self.y[idx]),
            torch.tensor(self.target_dow[idx], dtype=torch.long),
        )


# -----------------------------
# Model components
# -----------------------------


class CausalConv1d(nn.Module):
    """Left-padded 1-D convolution that never uses future steps."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size=kernel_size, dilation=dilation
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class WindowStatBuilder(nn.Module):
    """Eight node-wise descriptors used only by the burst branch."""
    def __init__(self, input_len: int):
        super().__init__()
        self.input_len = int(input_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,H,W], raw counts
        b, t, h, w = x.shape
        n = h * w
        raw = x.reshape(b, t, n)
        z = torch.log1p(torch.clamp(raw, min=0.0))
        last = z[:, -1]
        mean = z.mean(dim=1)
        maxv = z.max(dim=1).values
        std = z.std(dim=1, unbiased=False)
        nonzero_ratio = (raw > 0).float().mean(dim=1)
        mid = max(1, t // 2)
        trend = z[:, mid:].mean(dim=1) - z[:, :mid].mean(dim=1)
        recent_len = min(3, t)
        recent_nonzero = (raw[:, -recent_len:] > 0).float().mean(dim=1)
        burst = maxv - mean
        return torch.stack(
            [last, mean, maxv, std, nonzero_ratio, trend, recent_nonzero, burst],
            dim=-1,
        )


def build_local_neighbor_adj(grid_h: int, grid_w: int) -> torch.Tensor:
    """Row-normalized four-neighbor grid graph without self loops."""
    n = grid_h * grid_w
    adj = torch.zeros(n, n, dtype=torch.float32)
    for r in range(grid_h):
        for c in range(grid_w):
            i = r * grid_w + c
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                rr, cc = r + dr, c + dc
                if 0 <= rr < grid_h and 0 <= cc < grid_w:
                    adj[i, rr * grid_w + cc] = 1.0
    return adj / adj.sum(dim=-1, keepdim=True).clamp_min(1.0)


def topk_row_softmax(score: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0 or k >= score.size(-1):
        return F.softmax(score, dim=-1)
    topv, topi = torch.topk(score, k=k, dim=-1)
    masked = torch.full_like(score, float('-inf'))
    masked.scatter_(-1, topi, topv)
    return F.softmax(masked, dim=-1)


class DemandDecomposition(nn.Module):
    """Learnable node-wise 7-day smoother: log-count = routine + burst residual."""
    def __init__(self, num_nodes: int, kernel_size: int = 7):
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(f'smooth_kernel must be a positive odd integer, got {kernel_size}')
        self.num_nodes = int(num_nodes)
        self.kernel_size = int(kernel_size)
        self.smoother = nn.Conv1d(
            self.num_nodes,
            self.num_nodes,
            kernel_size=self.kernel_size,
            padding=self.kernel_size // 2,
            groups=self.num_nodes,
            bias=False,
        )
        with torch.no_grad():
            self.smoother.weight.fill_(1.0 / self.kernel_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, h, w = x.shape
        n = h * w
        z = torch.log1p(torch.clamp(x.reshape(b, t, n), min=0.0))
        low = self.smoother(z.transpose(1, 2)).transpose(1, 2)
        low = low[:, :t]
        high = z - low
        return z, low, high


class WeeklyStableContext(nn.Module):
    """Interpretable two-week summary folded into the routine encoder."""
    def __init__(self, input_len: int, d_model: int, week_size: int = 7, dropout: float = 0.1):
        super().__init__()
        self.week_size = int(week_size)
        self.required_len = 2 * self.week_size
        if input_len < self.required_len:
            raise ValueError(
                f'WeeklyStableContext requires at least {self.required_len} steps, got {input_len}'
            )
        self.proj = nn.Sequential(
            nn.Linear(4, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, z_log: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = z_log[:, -self.required_len:, :]
        old = z[:, :self.week_size, :].mean(dim=1)
        recent = z[:, self.week_size:, :].mean(dim=1)
        diff = recent - old
        feature = torch.stack([old, recent, diff, diff.abs()], dim=-1)
        context = self.proj(feature)
        tokens = torch.stack([old, recent], dim=-1)
        return context, tokens


class LightRoutineTemporalEncoder(nn.Module):
    """One compact temporal block for the smooth routine component."""
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(1, d_model, kernel_size=3, dilation=1),
            nn.GELU(),
            nn.Dropout(dropout),
            CausalConv1d(d_model, d_model, kernel_size=3, dilation=2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x_low: torch.Tensor) -> torch.Tensor:
        # x_low: [B,T,N]
        b, t, n = x_low.shape
        z = x_low.permute(0, 2, 1).reshape(b * n, 1, t)
        z = self.net(z)[:, :, -1]
        return self.norm(z).reshape(b, n, -1)


class NodeAwareRoutineEncoder(nn.Module):
    """Single routine module: temporal pattern + NodeID + day context + local residual."""
    def __init__(
        self,
        grid_h: int,
        grid_w: int,
        d_model: int,
        dropout: float = 0.1,
        local_init_scale: float = 0.1,
        week_stable_init_scale: float = 0.1,
    ):
        super().__init__()
        self.num_nodes = grid_h * grid_w
        self.temporal = LightRoutineTemporalEncoder(d_model=d_model, dropout=dropout)
        self.node_emb = nn.Embedding(self.num_nodes, d_model)
        self.dow_emb = nn.Embedding(7, d_model)
        self.register_buffer('node_ids', torch.arange(self.num_nodes), persistent=False)
        self.register_buffer(
            'local_adj', build_local_neighbor_adj(grid_h, grid_w), persistent=False
        )
        self.context_norm = nn.LayerNorm(d_model)
        self.local_proj = nn.Linear(d_model, d_model)
        self.local_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.local_scale_logit = nn.Parameter(
            torch.tensor(probability_to_logit(local_init_scale), dtype=torch.float32)
        )
        self.week_scale_logit = nn.Parameter(
            torch.tensor(probability_to_logit(week_stable_init_scale), dtype=torch.float32)
        )
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.softplus = nn.Softplus()

    def forward(
        self,
        x_low: torch.Tensor,
        target_dow: Optional[torch.Tensor],
        week_context: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.temporal(x_low)
        b = h.size(0)
        if target_dow is None:
            target_dow = torch.zeros(b, dtype=torch.long, device=h.device)
        target_dow = target_dow.long().to(h.device) % 7

        node = self.node_emb(self.node_ids).unsqueeze(0)
        dow = self.dow_emb(target_dow).unsqueeze(1)
        week_scale = torch.sigmoid(self.week_scale_logit)
        h_common = self.context_norm(h + node + dow + week_scale * week_context)

        local_msg = torch.einsum('ij,bjd->bid', self.local_adj, h_common)
        local_scale = torch.sigmoid(self.local_scale_logit)
        h_local = self.local_norm(h_common + local_scale * self.local_proj(local_msg))
        h_out = self.out_norm(h_local + self.ffn(h_local))
        routine = self.softplus(self.head(h_out).squeeze(-1))
        aux = {
            'routine_common': h_common,
            'routine_local': h_out,
            'local_scale': local_scale,
            'week_stable_scale': week_scale,
        }
        return routine, h_out, aux


class ChangeAwareBurstTemporalEncoder(nn.Module):
    """Encodes residual level, first difference, and positive onset using one TCN."""
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(3, d_model, kernel_size=3, dilation=1),
            nn.GELU(),
            nn.Dropout(dropout),
            CausalConv1d(d_model, d_model, kernel_size=3, dilation=2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.out = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x_high: torch.Tensor) -> torch.Tensor:
        # x_high: [B,T,N]
        b, t, n = x_high.shape
        dx = x_high[:, 1:, :] - x_high[:, :-1, :]
        dx = F.pad(dx, (0, 0, 1, 0))
        positive_dx = F.relu(dx)
        feat = torch.stack([x_high, dx, positive_dx], dim=-1)  # [B,T,N,3]
        feat = feat.permute(0, 2, 3, 1).reshape(b * n, 3, t)
        z = self.net(feat)
        h_last = z[:, :, -1]
        h_mean = z.mean(dim=-1)
        return self.out(torch.cat([h_last, h_mean], dim=-1)).reshape(b, n, -1)


class AdaptiveBurstPropagation(nn.Module):
    """One unified burst module with local and sample-adaptive Top-K propagation."""
    def __init__(
        self,
        grid_h: int,
        grid_w: int,
        d_model: int,
        topk: int = 8,
        dropout: float = 0.1,
        init_scale: float = 0.1,
    ):
        super().__init__()
        self.topk = int(topk)
        self.d_model = int(d_model)
        self.register_buffer(
            'local_adj', build_local_neighbor_adj(grid_h, grid_w), persistent=False
        )
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.local_value = nn.Linear(d_model, d_model)
        self.dynamic_value = nn.Linear(d_model, d_model)
        self.local_proj = nn.Linear(d_model, d_model)
        self.dynamic_proj = nn.Linear(d_model, d_model)
        self.local_scale_logit = nn.Parameter(
            torch.tensor(probability_to_logit(init_scale), dtype=torch.float32)
        )
        self.dynamic_scale_logit = nn.Parameter(
            torch.tensor(probability_to_logit(init_scale), dtype=torch.float32)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        local_msg = torch.einsum('ij,bjd->bid', self.local_adj, self.local_value(h))
        score = torch.matmul(self.q(h), self.k(h).transpose(1, 2)) / math.sqrt(self.d_model)
        dynamic_adj = topk_row_softmax(score, self.topk)
        dynamic_msg = torch.matmul(dynamic_adj, self.dynamic_value(h))

        local_scale = torch.sigmoid(self.local_scale_logit)
        dynamic_scale = torch.sigmoid(self.dynamic_scale_logit)
        msg = (
            local_scale * self.local_proj(local_msg)
            + dynamic_scale * self.dynamic_proj(dynamic_msg)
        )
        out = self.norm1(h + self.dropout(msg))
        out = self.norm2(out + self.ffn(out))
        return out, local_scale, dynamic_scale


class BurstStream(nn.Module):
    """Change-aware temporal encoding followed by one adaptive propagation block."""
    def __init__(
        self,
        grid_h: int,
        grid_w: int,
        d_model: int,
        stat_dim: int = 8,
        topk: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.temporal = ChangeAwareBurstTemporalEncoder(d_model=d_model, dropout=dropout)
        self.stat_emb = nn.Sequential(
            nn.Linear(stat_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.pre_norm = nn.LayerNorm(d_model)
        self.propagation = AdaptiveBurstPropagation(
            grid_h=grid_h,
            grid_w=grid_w,
            d_model=d_model,
            topk=topk,
            dropout=dropout,
        )
        # q is auxiliary supervision only; it does not multiply delta.
        self.q_head = nn.Sequential(
            nn.Linear(d_model * 2 + stat_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
            nn.Sigmoid(),
        )
        self.delta_head = nn.Sequential(
            nn.Linear(d_model * 2 + stat_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        x_high: torch.Tensor,
        stats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        h_t = self.temporal(x_high)
        h_stat = self.stat_emb(stats)
        h = self.pre_norm(h_t + h_stat)
        h_prop, local_scale, dynamic_scale = self.propagation(h)
        q = self.q_head(torch.cat([h_t, h_stat, stats], dim=-1)).squeeze(-1)
        delta = self.delta_head(torch.cat([h_prop, h_t, stats], dim=-1)).squeeze(-1)
        aux = {
            'burst_local_scale': local_scale,
            'burst_dynamic_scale': dynamic_scale,
        }
        return delta, q, h_prop, aux


class DHRV27Model(nn.Module):
    """Simple asymmetric model: routine width=d_model/2, burst width=d_model."""
    def __init__(
        self,
        grid_h: int,
        grid_w: int,
        input_len: int = 14,
        d_model: int = 64,
        dropout: float = 0.1,
        smooth_kernel: int = 7,
        hotspot_topk: int = 8,
        local_init_scale: float = 0.1,
        week_size: int = 7,
        week_stable_init_scale: float = 0.1,
    ):
        super().__init__()
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.num_nodes = self.grid_h * self.grid_w
        self.input_len = int(input_len)
        self.routine_dim = max(16, int(d_model) // 2)
        self.burst_dim = int(d_model)
        self.routine_variant = 'node_aware_local'
        self.patch_stage = 'simple_week_context'

        self.decomp = DemandDecomposition(self.num_nodes, kernel_size=smooth_kernel)
        self.stat_builder = WindowStatBuilder(input_len=input_len)
        self.week_context = WeeklyStableContext(
            input_len=input_len,
            d_model=self.routine_dim,
            week_size=week_size,
            dropout=dropout,
        )
        self.routine = NodeAwareRoutineEncoder(
            grid_h=grid_h,
            grid_w=grid_w,
            d_model=self.routine_dim,
            dropout=dropout,
            local_init_scale=local_init_scale,
            week_stable_init_scale=week_stable_init_scale,
        )
        self.burst = BurstStream(
            grid_h=grid_h,
            grid_w=grid_w,
            d_model=self.burst_dim,
            stat_dim=8,
            topk=hotspot_topk,
            dropout=dropout,
        )
        self.softplus = nn.Softplus()

    def forward(
        self,
        x: torch.Tensor,
        target_dow: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        z_log, x_low, x_high = self.decomp(x)
        stats = self.stat_builder(x)
        week_context, week_tokens = self.week_context(z_log)

        routine_pred, h_r, routine_aux = self.routine(
            x_low, target_dow=target_dow, week_context=week_context
        )
        delta, q, h_b, burst_aux = self.burst(x_high, stats)

        # q remains an auxiliary target. Residual fusion is direct and interpretable.
        hotspot_scale = torch.ones_like(q)
        y_node = self.softplus(routine_pred + delta)
        y = y_node.reshape(x.size(0), self.grid_h, self.grid_w)

        aux = {
            'routine_pred': routine_pred.reshape(x.size(0), self.grid_h, self.grid_w),
            'hotspot_delta': delta.reshape(x.size(0), self.grid_h, self.grid_w),
            'hotspot_gate': q.reshape(x.size(0), self.grid_h, self.grid_w),
            'hotspot_scale': hotspot_scale.reshape(x.size(0), self.grid_h, self.grid_w),
            'x_low': x_low,
            'x_high': x_high,
            'stats': stats,
            'h_r': h_r,
            'h_h': h_b,
            'routine_variant': self.routine_variant,
            'patch_stage': self.patch_stage,
            'week_tokens': week_tokens,
            'week_stable': week_context,
            **routine_aux,
            **burst_aux,
        }
        return y, aux


# -----------------------------
# Loss / Eval
# -----------------------------



def recent_mean_baseline(x: torch.Tensor, recent_days: int = 7) -> torch.Tensor:
    # x: [B,T,H,W]
    k = min(recent_days, x.size(1))
    return x[:, -k:].mean(dim=1)  # [B,H,W]


def balanced_bce_loss(prob: torch.Tensor, label: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Balanced BCE with hard or soft labels in [0, 1].

    For soft exposure-intensity labels, the balancing factors are computed using
    the total soft positive mass and soft negative mass.
    """
    prob = prob.clamp(eps, 1.0 - eps)
    label = label.float().clamp(0.0, 1.0)
    pos = label.sum().clamp_min(1.0)
    neg = (1.0 - label).sum().clamp_min(1.0)
    total = pos + neg
    pos_w = neg / total
    neg_w = pos / total
    loss = -pos_w * label * torch.log(prob) - neg_w * (1.0 - label) * torch.log(1.0 - prob)
    return loss.mean()


def build_topk_hotspot_mask(
    y: torch.Tensor,
    topk_ratio: float = 0.10,
    rank_scope: str = "all_grid",
) -> torch.Tensor:
    """Build a per-sample high-intensity mask.

    ``all_grid`` exactly preserves the old V2.6 rule: rank all grid cells and
    discard selected zeros afterwards. ``sample_nonzero`` ranks only the active
    cells of each sample. At a tied Top-k boundary it assigns the tied cells a
    fractional membership whose total mass equals the remaining Top-k slots;
    this avoids an arbitrary node-index tie break when sparse counts are equal.
    """
    if not 0.0 < float(topk_ratio) <= 1.0:
        raise ValueError(f"topk_ratio must be in (0, 1], got {topk_ratio}")

    b = y.size(0)
    flat = y.reshape(b, -1)
    if rank_scope == "all_grid":
        k = max(1, int(math.ceil(flat.size(1) * topk_ratio)))
        _, idx = torch.topk(flat, k=k, dim=-1)
        label = torch.zeros_like(flat)
        label.scatter_(1, idx, 1.0)
        return (label * (flat > 0).float()).reshape_as(y)

    if rank_scope == "sample_nonzero":
        active = flat > 0
        active_count = active.sum(dim=1)
        k = torch.ceil(active_count.float() * float(topk_ratio)).long().clamp_min(1)

        # Sorting only 64 cells is cheap and permits a different k per sample.
        ranked = flat.masked_fill(~active, float("-inf")).sort(
            dim=1, descending=True
        ).values
        threshold = ranked.gather(1, (k - 1).unsqueeze(1)).squeeze(1)
        above = active & (flat > threshold.unsqueeze(1))
        tied = active & (flat == threshold.unsqueeze(1))

        remaining = (k - above.sum(dim=1)).clamp_min(0).float()
        tie_count = tied.sum(dim=1).clamp_min(1).float()
        tie_membership = (remaining / tie_count).unsqueeze(1)
        label = above.float() + tied.float() * tie_membership
        return label.reshape_as(y)

    raise ValueError(
        f"Unknown hotspot_rank_scope={rank_scope}; "
        "choices=['all_grid', 'sample_nonzero']"
    )


def build_hotspot_label(
    y: torch.Tensor,
    mode: str = "exposure_intensity",
    topk_ratio: float = 0.10,
    rank_scope: str = "all_grid",
) -> torch.Tensor:
    """q supervision: zero=0, ordinary nonzero=0.5, high intensity=1."""
    if mode == "nonzero":
        return (y > 0).float()
    if mode == "topk":
        return build_topk_hotspot_mask(y, topk_ratio, rank_scope)
    if mode == "exposure_intensity":
        nonzero = (y > 0).float()
        topk = build_topk_hotspot_mask(y, topk_ratio, rank_scope)
        return (0.5 * nonzero + 0.5 * topk).clamp(0.0, 1.0)
    raise ValueError(f"Unknown hotspot_label={mode}")


def compute_total_loss(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    target_dow: torch.Tensor,
    args,
) -> Tuple[torch.Tensor, Dict[str, float], torch.Tensor, Dict[str, torch.Tensor]]:
    pred, aux = model(x, target_dow=target_dow)
    pred_loss = F.mse_loss(pred, y)
    total = pred_loss

    routine_loss = torch.tensor(0.0, device=x.device)
    if args.lambda_routine > 0:
        baseline = recent_mean_baseline(x, recent_days=args.routine_baseline_days)
        routine_loss = F.smooth_l1_loss(aux["routine_pred"], baseline)
        total = total + args.lambda_routine * routine_loss

    hotspot_loss = torch.tensor(0.0, device=x.device)
    if args.lambda_hotspot > 0:
        label = build_hotspot_label(
            y,
            mode=args.hotspot_label,
            topk_ratio=args.hotspot_topk_ratio,
            rank_scope=args.hotspot_rank_scope,
        )
        hotspot_loss = balanced_bce_loss(aux["hotspot_gate"], label)
        total = total + args.lambda_hotspot * hotspot_loss

    loss_dict = {
        "pred_loss": float(pred_loss.detach().cpu()),
        "routine_loss": float(routine_loss.detach().cpu()),
        "hotspot_loss": float(hotspot_loss.detach().cpu()),
        "total_loss": float(total.detach().cpu()),
    }
    return total, loss_dict, pred, aux


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    nonzero_threshold: float = 0.5,
    hotspot_label: str = "exposure_intensity",
    hotspot_topk_ratio: float = 0.10,
    hotspot_rank_scope: str = "all_grid",
) -> Dict[str, float]:
    model.eval()
    preds, trues = [], []
    gates, gate_targets, scales, routines, deltas = [], [], [], [], []
    router_weights = []
    router_names = None
    week_stable_scales = []
    for x, y, target_dow in loader:
        x = x.to(device)
        y = y.to(device)
        target_dow = target_dow.to(device)
        pred, aux = model(x, target_dow=target_dow)
        preds.append(pred.detach().cpu().numpy())
        trues.append(y.detach().cpu().numpy())
        gates.append(aux["hotspot_gate"].detach().cpu().numpy())
        gate_targets.append(build_hotspot_label(
            y,
            mode=hotspot_label,
            topk_ratio=hotspot_topk_ratio,
            rank_scope=hotspot_rank_scope,
        ).detach().cpu().numpy())
        scales.append(aux.get("hotspot_scale", aux["hotspot_gate"]).detach().cpu().numpy())
        routines.append(aux["routine_pred"].detach().cpu().numpy())
        deltas.append(aux["hotspot_delta"].detach().cpu().numpy())
        if "router_weight" in aux:
            router_weights.append(aux["router_weight"].detach().cpu().numpy())
            router_names = tuple(aux.get("router_expert_names", ()))
        if "week_stable_scale" in aux:
            week_stable_scales.append(float(aux["week_stable_scale"].detach().cpu()))

    pred = np.concatenate(preds, axis=0)
    true = np.concatenate(trues, axis=0)
    gate = np.concatenate(gates, axis=0)
    gate_target = np.concatenate(gate_targets, axis=0)
    scale = np.concatenate(scales, axis=0)
    routine = np.concatenate(routines, axis=0)
    delta = np.concatenate(deltas, axis=0)
    gate_clipped = np.clip(gate, 1e-6, 1.0 - 1e-6)
    gate_bce = -np.mean(
        gate_target * np.log(gate_clipped)
        + (1.0 - gate_target) * np.log(1.0 - gate_clipped)
    )

    err = pred - true
    mask = true > 0
    high_threshold = np.percentile(true[mask], 90) if mask.sum() > 0 else np.inf
    high_mask = true >= high_threshold if np.isfinite(high_threshold) else np.zeros_like(true, dtype=bool)

    # Discrete occurrence metrics: useful for zero-inflated event prediction.
    pred_nz = pred >= nonzero_threshold
    true_nz = true > 0
    tp = int(np.logical_and(pred_nz, true_nz).sum())
    fp = int(np.logical_and(pred_nz, ~true_nz).sum())
    fn = int(np.logical_and(~pred_nz, true_nz).sum())
    tn = int(np.logical_and(~pred_nz, ~true_nz).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    true_zero_rate = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    metrics = {
        "MAE": mae_np(err),
        "RMSE": rmse_np(err),
        "Nonzero_MAE": mae_np(err[mask]),
        "Nonzero_RMSE": rmse_np(err[mask]),
        "High90_MAE": mae_np(err[high_mask]),
        "High90_RMSE": rmse_np(err[high_mask]),
        "Nonzero_Count": int(mask.sum()),
        "High90_Count": int(high_mask.sum()),
        "Nonzero_Precision": float(precision),
        "Nonzero_Recall": float(recall),
        "Nonzero_F1": float(f1),
        "True_Zero_Rate": float(true_zero_rate),
        "Pred_Mean": float(pred.mean()),
        "True_Mean": float(true.mean()),
        "Routine_Mean": float(routine.mean()),
        "Delta_Mean": float(delta.mean()),
        "Gate_Mean": float(gate.mean()),
        "Gate_Target_Mean": float(gate_target.mean()),
        "Gate_Target_MAE": float(np.mean(np.abs(gate - gate_target))),
        "Gate_Target_BCE": float(gate_bce),
        "Hotspot_Scale_Mean": float(scale.mean()),
        "Week_Stable_Scale": float(np.mean(week_stable_scales)) if week_stable_scales else 0.0,
    }
    if mask.sum() > 0:
        metrics["Gate_Mean_TrueNonzero"] = float(gate[mask].mean())
        metrics["Scale_Mean_TrueNonzero"] = float(scale[mask].mean())
    zero_mask = ~mask
    if zero_mask.sum() > 0:
        metrics["Gate_Mean_TrueZero"] = float(gate[zero_mask].mean())
        metrics["Scale_Mean_TrueZero"] = float(scale[zero_mask].mean())

    if router_weights:
        rw = np.concatenate(router_weights, axis=0)  # [B,N,K]
        if not router_names or len(router_names) != rw.shape[-1]:
            router_names = tuple(f"expert_{i}" for i in range(rw.shape[-1]))
        flat_mask = mask.reshape(mask.shape[0], -1)
        flat_high = high_mask.reshape(high_mask.shape[0], -1)
        flat_zero = ~flat_mask
        for k, name in enumerate(router_names):
            values = rw[..., k]
            prefix = f"Router_{str(name).title()}"
            metrics[f"{prefix}_Mean"] = float(values.mean())
            if flat_mask.sum() > 0:
                metrics[f"{prefix}_TrueNonzero"] = float(values[flat_mask].mean())
            if flat_zero.sum() > 0:
                metrics[f"{prefix}_TrueZero"] = float(values[flat_zero].mean())
            if flat_high.sum() > 0:
                metrics[f"{prefix}_TrueHigh90"] = float(values[flat_high].mean())
        entropy = -(rw * np.log(np.clip(rw, 1e-8, 1.0))).sum(axis=-1)
        metrics["Router_Entropy_Mean"] = float(entropy.mean())
        metrics["Router_MaxWeight_Mean"] = float(rw.max(axis=-1).mean())
    return metrics


# -----------------------------
# Train
# -----------------------------

def train_one_run(args) -> Dict[str, float]:
    set_seed(args.seed)
    device = torch.device(args.device if (torch.cuda.is_available() or "cpu" in args.device) else "cpu")
    ensure_dir(args.output_dir)

    (
        x_train, y_train, dow_train,
        x_val, y_val, dow_val,
        x_test, y_test, dow_test,
        split_info, meta,
    ) = load_mstem_window_data(
        processed_root=args.processed_root,
        dataset=args.dataset,
        category=args.category,
        args=args,
    )
    args.grid_h = meta["grid_h"]
    args.grid_w = meta["grid_w"]
    args.input_len = meta["input_len"]

    train_ds = MStemWindowDataset(x_train, y_train, dow_train)
    val_ds = MStemWindowDataset(x_val, y_val, dow_val)
    test_ds = MStemWindowDataset(x_test, y_test, dow_test)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, drop_last=False)

    n_nodes = args.grid_h * args.grid_w
    if args.hotspot_topk <= 0:
        args.hotspot_topk = min(8, n_nodes)

    model = DHRV27Model(
        grid_h=args.grid_h,
        grid_w=args.grid_w,
        input_len=args.input_len,
        d_model=args.d_model,
        dropout=args.dropout,
        smooth_kernel=args.smooth_kernel,
        hotspot_topk=args.hotspot_topk,
        local_init_scale=args.local_init_scale,
        week_size=args.week_patch_size,
        week_stable_init_scale=args.week_stable_init_scale,
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)

    run_name = (
        f"{args.dataset}_{args.category}_asym_simple_"
        f"q-{args.hotspot_rank_scope}_dhrv27_seed{args.seed}"
    )
    safe_run_name = run_name.replace("/", "_").replace(" ", "_")
    ckpt_path = os.path.join(args.output_dir, safe_run_name + "_best.pt")
    log_path = os.path.join(args.output_dir, safe_run_name + "_log.csv")
    result_path = os.path.join(args.output_dir, safe_run_name + "_metrics.json")

    print("=" * 80)
    print(
        f"[ABD-STNet] dataset={args.dataset} "
        f"category={args.category} q_scope={args.hotspot_rank_scope}"
    )
    print(f"[DATA] category_dir={meta['category_dir']}")
    print(f"[DATA] target_calendar={meta['calendar_source']} (Monday=0, Sunday=6)")
    print(f"[DATA] X_train={x_train.shape}, Y_train={y_train.shape}, X_val={x_val.shape}, Y_val={y_val.shape}, X_test={x_test.shape}, Y_test={y_test.shape}")
    print(f"[SPLIT] {split_info}")
    print(
        f"[MODEL] routine_dim={model.routine_dim}, burst_dim={model.burst_dim}, "
        f"smooth_kernel={args.smooth_kernel}, hotspot_topk={args.hotspot_topk}, "
        f"routine=node_aware_local, burst=change_tcn+local_dynamic_topk, "
        f"week_size={args.week_patch_size}, local_init_scale={args.local_init_scale}, "
        f"parameters={parameter_count:,}"
    )
    print(
        f"[LOSS] pred=mse, lambda_routine={args.lambda_routine}, "
        f"lambda_hotspot={args.lambda_hotspot}, hotspot_label={args.hotspot_label}, "
        f"hotspot_rank_scope={args.hotspot_rank_scope}"
    )
    print(f"[SELECTION] validation {args.monitor} (lower is better)")
    print(f"[CKPT] {ckpt_path}")
    print("=" * 80)

    best_val = float("inf")
    best_epoch = -1
    patience_count = 0
    logs = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_rows = []
        t0 = time.time()
        for x, y, target_dow in train_loader:
            x = x.to(device)
            y = y.to(device)
            target_dow = target_dow.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, loss_dict, _, _ = compute_total_loss(
                model, x, y, target_dow, args
            )
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            loss_rows.append(loss_dict)

        train_loss = float(np.mean([r["total_loss"] for r in loss_rows]))
        train_pred_loss = float(np.mean([r["pred_loss"] for r in loss_rows]))
        train_routine_loss = float(np.mean([r["routine_loss"] for r in loss_rows]))
        train_hotspot_loss = float(np.mean([r["hotspot_loss"] for r in loss_rows]))

        val_metrics = evaluate(
            model,
            val_loader,
            device,
            nonzero_threshold=args.nonzero_threshold,
            hotspot_label=args.hotspot_label,
            hotspot_topk_ratio=args.hotspot_topk_ratio,
            hotspot_rank_scope=args.hotspot_rank_scope,
        )
        test_metrics = evaluate(
            model,
            test_loader,
            device,
            nonzero_threshold=args.nonzero_threshold,
            hotspot_label=args.hotspot_label,
            hotspot_topk_ratio=args.hotspot_topk_ratio,
            hotspot_rank_scope=args.hotspot_rank_scope,
        ) if args.eval_test_each_epoch else {}
        scheduler.step(val_metrics[args.monitor])

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_pred_loss": train_pred_loss,
            "train_routine_loss": train_routine_loss,
            "train_hotspot_loss": train_hotspot_loss,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            **{f"test_{k}": v for k, v in test_metrics.items()},
            "lr": optimizer.param_groups[0]["lr"],
            "time_sec": time.time() - t0,
        }
        logs.append(row)
        pd.DataFrame(logs).to_csv(log_path, index=False, encoding="utf-8-sig")

        monitor = val_metrics[args.monitor]
        improved = monitor < best_val
        if improved:
            best_val = monitor
            best_epoch = epoch
            patience_count = 0
            torch.save({
                "model_state": model.state_dict(),
                "args": vars(args),
                "split_info": split_info.__dict__,
                "best_epoch": best_epoch,
                "best_val": best_val,
                "monitor": args.monitor,
                "monitor_scope": "nonzero_targets" if args.monitor.startswith("Nonzero_") else ("high_count_targets" if args.monitor.startswith("High90_") else "full_validation_grid"),
            }, ckpt_path)
        else:
            patience_count += 1

        if epoch == 1 or epoch % args.print_every == 0 or improved:
            print(
                f"Epoch {epoch:03d} | loss={train_loss:.6f} pred={train_pred_loss:.6f} "
                f"routine={train_routine_loss:.6f} hot={train_hotspot_loss:.6f} | "
                f"val MAE={val_metrics['MAE']:.4f} RMSE={val_metrics['RMSE']:.4f} "
                f"NZ_MAE={val_metrics['Nonzero_MAE']:.4f} NZ_RMSE={val_metrics['Nonzero_RMSE']:.4f} "
                f"Gate={val_metrics['Gate_Mean']:.3f} | "
                f"best_epoch={best_epoch} best_{args.monitor}={best_val:.4f}"
            )

        if args.early_stop > 0 and patience_count >= args.early_stop:
            print(f"[EARLY STOP] no improvement for {args.early_stop} epochs.")
            break

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    val_metrics = evaluate(
        model,
        val_loader,
        device,
        nonzero_threshold=args.nonzero_threshold,
        hotspot_label=args.hotspot_label,
        hotspot_topk_ratio=args.hotspot_topk_ratio,
        hotspot_rank_scope=args.hotspot_rank_scope,
    )
    test_metrics = evaluate(
        model,
        test_loader,
        device,
        nonzero_threshold=args.nonzero_threshold,
        hotspot_label=args.hotspot_label,
        hotspot_topk_ratio=args.hotspot_topk_ratio,
        hotspot_rank_scope=args.hotspot_rank_scope,
    )

    result = {
        "dataset": args.dataset,
        "category": args.category,
        "variant": "asymmetric_simple_no_hotspot_gate",
        "routine_variant": "node_aware_local",
        "routine_temporal": "light_tcn",
        "hotspot_temporal": "change_aware_tcn",
        "hotspot_spatial": "local_dynamic_topk",
        "patch_stage": "simple_week_context",
        "hotspot_rank_scope": args.hotspot_rank_scope,
        "parameter_count": parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_monitor": best_val,
        "checkpoint_selection": {
            "metric": args.monitor,
            "scope": "nonzero_targets" if args.monitor.startswith("Nonzero_") else ("high_count_targets" if args.monitor.startswith("High90_") else "full_validation_grid"),
            "mode": "min",
        },
        "split_info": split_info.__dict__,
        "val": val_metrics,
        "test": test_metrics,
        "config": vars(args),
        "data_meta": meta,
    }
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print(f"[BEST] epoch={best_epoch}")
    print(f"[VAL]  MAE={val_metrics['MAE']:.6f}, RMSE={val_metrics['RMSE']:.6f}, "
          f"NZ_MAE={val_metrics['Nonzero_MAE']:.6f}, NZ_RMSE={val_metrics['Nonzero_RMSE']:.6f}, "
          f"High90_MAE={val_metrics['High90_MAE']:.6f}, High90_RMSE={val_metrics['High90_RMSE']:.6f}")
    print(f"[TEST] MAE={test_metrics['MAE']:.6f}, RMSE={test_metrics['RMSE']:.6f}, "
          f"NZ_MAE={test_metrics['Nonzero_MAE']:.6f}, NZ_RMSE={test_metrics['Nonzero_RMSE']:.6f}, "
          f"High90_MAE={test_metrics['High90_MAE']:.6f}, High90_RMSE={test_metrics['High90_RMSE']:.6f}")
    print(f"[GATE] test_mean={test_metrics['Gate_Mean']:.6f}, "
          f"true_nonzero={test_metrics.get('Gate_Mean_TrueNonzero', float('nan')):.6f}, "
          f"true_zero={test_metrics.get('Gate_Mean_TrueZero', float('nan')):.6f}, "
          f"scale_mean={test_metrics.get('Hotspot_Scale_Mean', float('nan')):.6f}")
    print(f"[ROUTINE] week_context_scale={test_metrics.get('Week_Stable_Scale', 0.0):.6f}")
    print(f"[SAVED] {result_path}")
    print("=" * 80)
    return result


# -----------------------------
# Args
# -----------------------------

def build_arg_parser():
    p = argparse.ArgumentParser(
        description="ABD-STNet training and evaluation"
    )
    p.add_argument("--processed_root", type=str, default="data/processed",
                   help="Root directory containing {dataset}/{category}/X_train.npy etc.")
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--category", type=str, required=True)
    p.add_argument("--grid_h", type=int, default=-1, help="Optional. <=0 means infer from X_train.npy")
    p.add_argument("--grid_w", type=int, default=-1, help="Optional. <=0 means infer from X_train.npy")

    # model
    p.add_argument("--input_len", type=int, default=14)
    p.add_argument(
        "--d_model", type=int, default=64,
        help="Burst width. Routine width is automatically d_model//2 (minimum 16)."
    )
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--smooth_kernel", type=int, default=7)
    p.add_argument(
        "--hotspot_topk", type=int, default=-1,
        help="Top-k dynamic burst neighbors; <=0 chooses min(8, number of nodes)."
    )
    p.add_argument(
        "--local_init_scale", type=float, default=0.1,
        help="Initial routine local residual coefficient."
    )
    p.add_argument(
        "--week_patch_size", type=int, default=7,
        help="Week length used by the simple two-week routine context."
    )
    p.add_argument(
        "--week_stable_init_scale", type=float, default=0.1,
        help="Initial routine weekly-context residual coefficient."
    )

    # train
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--lambda_routine", type=float, default=0.1,
                   help="Routine baseline auxiliary loss weight. Set 0 to disable.")
    p.add_argument("--lambda_hotspot", type=float, default=0.1,
                   help="Hotspot gate auxiliary loss weight. Set 0 to disable.")
    p.add_argument("--routine_baseline_days", type=int, default=7)
    p.add_argument("--hotspot_label", type=str, default="exposure_intensity",
                   choices=["nonzero", "topk", "exposure_intensity"])
    p.add_argument("--hotspot_topk_ratio", type=float, default=0.10)
    p.add_argument(
        "--hotspot_rank_scope",
        type=str,
        default="all_grid",
        choices=["all_grid", "sample_nonzero"],
        help=(
            "all_grid preserves old per-sample all-grid Top-k; sample_nonzero "
            "ranks only active cells within each sample and handles ties softly."
        ),
    )
    p.add_argument("--nonzero_threshold", type=float, default=0.5,
                   help="Threshold for occurrence metrics computed from point prediction.")
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--early_stop", type=int, default=30)
    p.add_argument("--monitor", type=str, default="MAE", choices=["RMSE", "MAE", "Nonzero_RMSE", "Nonzero_MAE", "High90_RMSE", "High90_MAE"],
                   help="Checkpoint criterion. Default MAE is computed over the complete validation grid.")
    p.add_argument("--eval_test_each_epoch", action="store_true")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--output_dir", type=str, default="results")
    p.add_argument("--print_every", type=int, default=5)
    return p


if __name__ == "__main__":
    parser = build_arg_parser()
    args = parser.parse_args()
    train_one_run(args)
