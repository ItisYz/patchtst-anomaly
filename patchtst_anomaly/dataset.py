"""PyTorch 侧的数据处理：通道归一化、滑窗数据集、滑窗推理。

与 ``data.py``（纯 numpy 合成数据 / CSV 读取）分开，是为了让数据预览和指标计算
不依赖 torch。这里的核心是两件事：

1. **NormalizationManager**：用训练段的逐通道均值/标准差做归一化，并保存下来，
   推理时必须复用同一份统计量；
2. **窗口划分**：训练用滑动窗口（可指定 stride），推理用重叠滑窗并把每个点上的
   多次重构结果做加权平均（overlap-add）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import Anomaly, TimeSeriesBundle, labels_to_intervals
from .normalization import NormalizationManager


# --------------------------------------------------------------------------- #
# 数据集
# --------------------------------------------------------------------------- #
class WindowDataset(Dataset):
    """把 (T, C) 序列切成 (C, L) 窗口，返回 float32。

    ``stride=1`` 为最密的滑动窗口；数据量大时可以调大 stride 降低单 epoch 成本。
    """

    def __init__(
        self,
        values: np.ndarray,
        context_len: int,
        stride: int = 1,
        drop_last: bool = False,
    ) -> None:
        if values.ndim != 2:
            raise ValueError(f"values 需要是 (T, C) 二维数组，收到 {values.shape}")
        self.values = np.ascontiguousarray(values, dtype=np.float32)
        self.context_len = int(context_len)
        self.stride = max(1, int(stride))
        t = self.values.shape[0]
        if t < self.context_len:
            raise ValueError(f"序列长度 {t} 小于 context_len={self.context_len}")
        n = (t - self.context_len) // self.stride + 1
        self.index = np.arange(n, dtype=np.int64) * self.stride
        if drop_last and n > 1:
            self.index = self.index[:-1]

    def __len__(self) -> int:
        return int(self.index.size)

    def __getitem__(self, i: int) -> torch.Tensor:
        start = int(self.index[i])
        window = self.values[start : start + self.context_len]
        return torch.from_numpy(window.T.copy())  # (C, L)

    @property
    def starts(self) -> np.ndarray:
        return self.index


class SegmentDataset(Dataset):
    """不重叠地切成长度为 ``context_len`` 的段（推理 / 校准用）。

    返回 (chunk_id, window)；``chunk_id`` 便于把结果拼回原始时间轴。
    """

    def __init__(self, values: np.ndarray, context_len: int) -> None:
        self.values = np.ascontiguousarray(values, dtype=np.float32)
        self.context_len = int(context_len)
        t = self.values.shape[0]
        if t < self.context_len:
            raise ValueError(f"序列长度 {t} 小于 context_len={self.context_len}")
        self.n_chunks = (t + self.context_len - 1) // self.context_len

    def __len__(self) -> int:
        return int(self.n_chunks)

    def __getitem__(self, i: int) -> Tuple[int, torch.Tensor]:
        start = i * self.context_len
        end = min(start + self.context_len, self.values.shape[0])
        window = self.values[start:end]
        if window.shape[0] < self.context_len:  # 尾部补最后一行
            pad = np.repeat(window[-1:], self.context_len - window.shape[0], axis=0)
            window = np.concatenate([window, pad], axis=0)
        return int(i), torch.from_numpy(window.T.copy())


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = False,
    num_workers: int = 0,
    drop_last: bool = False,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=torch.cuda.is_available(),
    )


# --------------------------------------------------------------------------- #
# 滑动窗口（numpy，便于测试）
# --------------------------------------------------------------------------- #
def make_windows(values: np.ndarray, length: int, stride: int = 1) -> np.ndarray:
    """(T, C) -> (K, C, length) 的滑窗数组（不补尾）。"""
    arr = np.asarray(values)
    t = arr.shape[0]
    if t < length:
        raise ValueError(f"序列长度 {t} 小于窗口长度 {length}")
    starts = np.arange(0, t - length + 1, max(1, stride))
    return np.stack([arr[s : s + length].T for s in starts], axis=0)


def overlapping_windows(values: np.ndarray, length: int, stride: int) -> List[Tuple[int, np.ndarray]]:
    """切重叠窗口：返回 (起点, (C, L) 视图/副本)。尾部不足一块时以最后一个点补齐。"""
    arr = np.asarray(values)
    t = arr.shape[0]
    stride = max(1, int(stride))
    starts = list(range(0, max(1, t - length + 1), stride))
    if not starts:
        starts = [0]
    windows: List[Tuple[int, np.ndarray]] = []
    for s in starts:
        window = arr[s : s + length]
        if window.shape[0] < length:
            window = np.concatenate([window, np.repeat(window[-1:], length - window.shape[0], axis=0)], axis=0)
        windows.append((s, window))
    return windows


# --------------------------------------------------------------------------- #
# 数据装配
# --------------------------------------------------------------------------- #
@dataclass
class PreparedData:
    """训练 / 校准 / 测试三份数据 + 归一化器。"""

    train_ds: WindowDataset
    calib_ds: WindowDataset
    test_values: np.ndarray            # 归一化后的测试序列 (T, C)
    test_bundle: TimeSeriesBundle      # 原始测试序列（含标签、异常区间、真实值）
    normalizer: NormalizationManager
    channels: int

    def train_loader(self, batch_size: int, num_workers: int = 0) -> DataLoader:
        return make_loader(self.train_ds, batch_size, shuffle=True, num_workers=num_workers, drop_last=False)

    def calib_loader(self, batch_size: int, num_workers: int = 0) -> DataLoader:
        return make_loader(self.calib_ds, batch_size, shuffle=False, num_workers=num_workers)


def prepare_bundles(
    train: TimeSeriesBundle,
    calib: TimeSeriesBundle,
    test: TimeSeriesBundle,
    context_len: int,
    train_stride: int = 1,
    calib_stride: int = 1,
) -> PreparedData:
    """归一化 + 建数据集。归一化统计量只来自训练段。"""
    if train.length < context_len:
        raise ValueError(f"训练段长度 {train.length} 小于 context_len={context_len}")
    if calib.length < context_len:
        raise ValueError(f"校准段长度 {calib.length} 小于 context_len={context_len}")
    if test.length < context_len:
        raise ValueError(f"测试段长度 {test.length} 小于 context_len={context_len}")

    normalizer = NormalizationManager.fit(train.values)
    train_norm = normalizer.transform(train.values)
    calib_norm = normalizer.transform(calib.values)
    test_norm = normalizer.transform(test.values)

    train_ds = WindowDataset(train_norm, context_len, stride=train_stride)
    calib_ds = WindowDataset(calib_norm, context_len, stride=calib_stride)
    return PreparedData(
        train_ds=train_ds,
        calib_ds=calib_ds,
        test_values=test_norm,
        test_bundle=test,
        normalizer=normalizer,
        channels=int(train.values.shape[1]),
    )


def intervals_of(bundle: TimeSeriesBundle) -> List[Tuple[int, int]]:
    """点级标签 -> 区间列表（优先使用 bundle.anomalies）。"""
    if bundle.anomalies:
        return [(a.start, a.end) for a in bundle.anomalies]
    return labels_to_intervals(bundle.labels)


__all__ = [
    "Anomaly",
    "NormalizationManager",
    "WindowDataset",
    "SegmentDataset",
    "make_loader",
    "make_windows",
    "overlapping_windows",
    "PreparedData",
    "prepare_bundles",
    "intervals_of",
]
