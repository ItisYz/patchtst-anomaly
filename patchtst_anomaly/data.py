"""合成多变量时序数据：趋势 + 多周期季节 + 通道相关 + 平滑噪声，并注入四类异常。

设计目标
--------
* 训练/验证段：**干净**数据（无异常），用于自监督重构训练与阈值校准；
* 测试段：干净底噪 + 人工注入的异常段，带点级标签与异常区间元信息。
* 随机性全部由 ``np.random.Generator`` 控制，给定 seed 完全可复现。

异常类型
--------
* ``spike``       高频脉冲簇（局部大幅振荡），模拟传感器抖动 / 尖峰干扰；
* ``level_shift`` 均值整体平移，模拟工况切换、标定漂移；
* ``variance``    方差放大，模拟噪声激增 / 接触不良；
* ``pattern``     波形畸变（周期与相位改变），模拟设备行为模式变化。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import DataConfig


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class Anomaly:
    """一条注入异常（区间级标签）。"""

    id: int
    start: int
    end: int                      # 左闭右开
    type: str
    channels: List[int]

    @property
    def length(self) -> int:
        return self.end - self.start

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "start": int(self.start),
            "end": int(self.end),
            "length": int(self.length),
            "type": self.type,
            "channels": [int(c) for c in self.channels],
        }


@dataclass
class TimeSeriesBundle:
    """一段多变量序列 + 元信息。"""

    index: pd.DatetimeIndex
    values: np.ndarray            # (T, C) float32
    labels: np.ndarray            # (T,) int8 点级标签，0/1
    channel_masks: np.ndarray     # (T, C) int8 每个通道是否异常
    anomalies: List[Anomaly]
    name: str = "series"

    @property
    def n_channels(self) -> int:
        return int(self.values.shape[1])

    @property
    def length(self) -> int:
        return int(self.values.shape[0])

    def channel_names(self) -> List[str]:
        return [f"ch{i:02d}" for i in range(self.n_channels)]


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _moving_average_noise(rng: np.random.Generator, n: int, width: int) -> np.ndarray:
    """白噪声做滑动平均，得到平滑的 AR 型噪声，并归一化到单位方差。"""
    white = rng.standard_normal(n + 2 * width)
    kernel = np.ones(width, dtype=np.float64)
    smooth = np.convolve(white, kernel, mode="same")[width : width + n]
    # 三角核的有效标准差：kernel 与 kernel 的卷积在 0 点的值
    var = float(np.sum(np.convolve(kernel, kernel))) / float(width**4)
    return smooth / np.sqrt(max(var, 1e-12))


def _normalize_unit(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    std = float(np.std(x))
    return x / (std + eps)


def _harmonics(rng: np.random.Generator, period: float, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """为一个主周期生成 k 个谐波的幅度与相位。"""
    amps = rng.uniform(0.4, 1.0, size=k) / np.arange(1, k + 1) ** 1.3
    phases = rng.uniform(0.0, 2.0 * np.pi, size=k)
    return amps, phases


# --------------------------------------------------------------------------- #
# 生成器
# --------------------------------------------------------------------------- #
class SyntheticSeriesGenerator:
    """基于配置生成干净序列 / 带异常序列。"""

    def __init__(self, cfg: DataConfig, seed: int = 42) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        c = cfg.n_channels
        # 通道间的低秩载荷矩阵，制造通道相关性
        rank = max(1, min(cfg.channel_rank, c))
        self.loading = self.rng.normal(size=(c, rank)) * 0.7 + np.eye(c, rank) * 0.7
        # 每个通道的季节性参数（主周期 × 谐波）
        self.seasonal_params: List[List[Tuple[np.ndarray, np.ndarray]]] = []
        for _ in range(c):
            per_channel = []
            for period, k in zip(cfg.seasonal_periods, cfg.seasonal_harmonics):
                per_channel.append(_harmonics(self.rng, period, k))
            self.seasonal_params.append(per_channel)
        # 通道的偏置与缩放
        self.channel_bias = self.rng.uniform(-1.0, 1.0, size=c)
        self.channel_scale = self.rng.uniform(0.7, 1.4, size=c)
        # 噪声平滑宽度（约 1/8 主周期，保证低频平滑但不至于抹平季节项）
        self.noise_width = max(3, int(min(cfg.seasonal_periods) / 24))

    # ------------------------------------------------------------------ #
    def generate_clean(self, length: int, part_name: str = "train") -> TimeSeriesBundle:
        """生成一段干净序列（无异常）。"""
        cfg = self.cfg
        c, t = cfg.n_channels, int(length)
        if t <= 0:
            raise ValueError("length 必须为正")

        # 1) 平滑噪声，叠加通道相关性
        rank = max(1, self.loading.shape[1])
        smooth = np.stack(
            [_moving_average_noise(self.rng, t, self.noise_width) for _ in range(rank)], axis=1
        )
        noise = smooth @ self.loading.T
        noise = noise / (noise.std(axis=0, keepdims=True) + 1e-8) * cfg.noise_std

        # 2) 趋势：随机游走低通后归一化
        walk = np.cumsum(self.rng.standard_normal((t, c)), axis=0)
        walk = walk - np.linspace(walk[0], walk[-1], t)  # 去线性漂移，避免整体倾斜
        trend = walk / (np.abs(walk).max(axis=0, keepdims=True) + 1e-8)
        trend = trend * cfg.trend_scale * cfg.seasonal_amplitude

        # 3) 季节项：每个主周期叠加谐波
        tt = np.arange(t, dtype=np.float64)
        seasonal = np.zeros((t, c), dtype=np.float64)
        for ch in range(c):
            for (period, k), (amps, phases) in zip(
                zip(cfg.seasonal_periods, cfg.seasonal_harmonics), self.seasonal_params[ch]
            ):
                for h in range(1, k + 1):
                    seasonal[:, ch] += (
                        amps[h - 1] * np.sin(2.0 * np.pi * h * tt / float(period) + phases[h - 1])
                    )
            seasonal[:, ch] = _normalize_unit(seasonal[:, ch]) * cfg.seasonal_amplitude

        # 4) 合成
        values = seasonal + trend + noise
        values = values * self.channel_scale[None, :]
        # positivity 比例的通道做非负变换，让数据更接近真实传感器读数
        # （偏置取季节幅度量级，使相对波动与其余通道一致）
        n_pos = int(round(cfg.positivity * c))
        if n_pos > 0:
            offset = 5.0 * cfg.seasonal_amplitude
            for ch in range(n_pos):
                values[:, ch] = np.abs(values[:, ch]) * 0.6 + offset
        else:
            values = values + self.channel_bias[None, :]

        index = pd.date_range(start=cfg.start, periods=t, freq=cfg.freq)

        return TimeSeriesBundle(
            index=index,
            values=values.astype(np.float32),
            labels=np.zeros(t, dtype=np.int8),
            channel_masks=np.zeros((t, c), dtype=np.int8),
            anomalies=[],
            name=part_name,
        )

    # ------------------------------------------------------------------ #
    def inject_anomalies(
        self,
        bundle: TimeSeriesBundle,
        rate: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> TimeSeriesBundle:
        """在 bundle 上就地注入异常，返回新的 bundle（不修改入参）。"""
        cfg = self.cfg
        rng = rng or self.rng
        values = bundle.values.astype(np.float64).copy()
        t, c = values.shape
        labels = np.zeros(t, dtype=np.int8)
        masks = np.zeros((t, c), dtype=np.int8)

        # 单条长度在 [min_length, max_length] 均匀采样，段的“位置”随机；
        # 噪声强度由 noise_std 控制，spike 幅度由 spike_strength 控制。
        rate = float(cfg.anomaly_rate if rate is None else rate)
        mean_len = 0.5 * (cfg.min_length + cfg.max_length)
        target = int(round(rate * t / max(mean_len, 1.0)))
        n_anom = int(np.clip(target, cfg.min_anomalies, cfg.max_anomalies))

        # 1) 采样互不重叠的区间（带间隔）
        gap = max(2 * cfg.max_length, 64)
        starts: List[Tuple[int, int]] = []
        tries = 0
        while len(starts) < n_anom and tries < n_anom * 200:
            tries += 1
            length = int(rng.integers(cfg.min_length, cfg.max_length + 1))
            start = int(rng.integers(0, max(1, t - length - 1)))
            end = start + length
            if all(end + gap <= s or start >= e + gap for s, e in starts):
                starts.append((start, end))
        starts.sort()
        if not starts:  # 兜底：序列过短时至少放一个
            length = min(cfg.min_length, t)
            starts = [(t // 2, t // 2 + length)]

        # 2) 逐条注入（类型按权重轮转，保证 demo 中各类异常都出现）
        types = [k for k, w in cfg.anomaly_types.items() if w > 0]
        weights = np.array([cfg.anomaly_types[k] for k in types], dtype=np.float64)
        weights = weights / weights.sum()
        plan: List[str] = []
        while len(plan) < len(starts):
            plan.extend(rng.choice(types, size=len(types), p=weights).tolist())
        plan = plan[: len(starts)]
        rng.shuffle(plan)

        anomalies: List[Anomaly] = []
        for aid, ((start, end), atype) in enumerate(zip(starts, plan)):
            if cfg.anomaly_channels:
                chans = sorted(set(int(x) for x in cfg.anomaly_channels if 0 <= x < c))
            else:
                k_ch = int(rng.integers(1, min(3, c) + 1))
                chans = sorted(rng.choice(c, size=k_ch, replace=False).tolist())
            for ch in chans:
                self._apply_anomaly(values, ch, start, end, atype, rng, cfg)
                masks[start:end, ch] = 1
            labels[start:end] = 1
            anomalies.append(Anomaly(id=aid, start=start, end=end, type=atype, channels=chans))

        return TimeSeriesBundle(
            index=bundle.index,
            values=values.astype(np.float32),
            labels=labels,
            channel_masks=masks,
            anomalies=anomalies,
            name=bundle.name + "-anomalous",
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _apply_anomaly(
        values: np.ndarray,
        ch: int,
        start: int,
        end: int,
        atype: str,
        rng: np.random.Generator,
        cfg: DataConfig,
    ) -> None:
        seg = values[start:end, ch]
        n = end - start
        sigma = float(np.std(values[:, ch])) + 1e-8
        if atype == "spike":
            # 高频振荡的脉冲簇：hann 包络 × 快速正弦 + 随机脉冲
            tt = np.arange(n)
            freq = rng.uniform(0.25, 0.45)  # 归一化频率，肉眼可见的“毛刺”
            envelope = np.hanning(n + 2)[1:-1]
            oscillation = np.sin(2.0 * np.pi * freq * tt + rng.uniform(0, 2 * np.pi))
            sign = rng.choice([-1.0, 1.0])
            seg += (
                sign
                * cfg.spike_strength
                * sigma
                * envelope
                * (0.6 * oscillation + 0.4 * rng.standard_normal(n))
            )
        elif atype == "level_shift":
            offset = cfg.shift_strength * rng.uniform(0.8, 1.5) * sigma * rng.choice([-1.0, 1.0])
            seg += offset
        elif atype == "variance":
            lo, hi = cfg.var_ratio_range
            ratio = rng.uniform(lo, hi)
            seg *= ratio
        elif atype == "pattern":
            # 用更短周期替换原季节项，并使相位跳变
            tt = np.arange(n)
            base_period = float(np.min(cfg.seasonal_periods))
            new_period = base_period * rng.uniform(0.25, 0.6)
            old_shape = values[max(0, start - n) : start, ch]
            scale = float(np.std(old_shape)) + 1e-8
            wave = scale * 2.0 * np.sin(2.0 * np.pi * tt / new_period + rng.uniform(0, np.pi))
            seg += wave
        else:  # pragma: no cover
            raise ValueError(f"未知异常类型: {atype}")


# --------------------------------------------------------------------------- #
# 对外入口
# --------------------------------------------------------------------------- #
def build_synthetic_datasets(
    cfg: DataConfig, seed: int = 42
) -> Dict[str, TimeSeriesBundle]:
    """一次性生成 train / calib / test 三段数据。

    ``train`` 与 ``calib`` 来自同一段干净序列（按时间切分），用于“无异常训练 + 干净校准”；
    ``test`` 为独立生成的干净序列并注入异常。
    """
    gen = SyntheticSeriesGenerator(cfg, seed=seed)
    # 训练段总长 = length_train + length_val（后一段用于验证/校准）
    total = cfg.length_train + cfg.length_val
    clean = gen.generate_clean(total, part_name="trainpool")
    split = cfg.length_train

    train = TimeSeriesBundle(
        index=clean.index[:split],
        values=clean.values[:split],
        labels=np.zeros(split, dtype=np.int8),
        channel_masks=np.zeros((split, cfg.n_channels), dtype=np.int8),
        anomalies=[],
        name="train",
    )
    calib = TimeSeriesBundle(
        index=clean.index[split:],
        values=clean.values[split:],
        labels=np.zeros(total - split, dtype=np.int8),
        channel_masks=np.zeros((total - split, cfg.n_channels), dtype=np.int8),
        anomalies=[],
        name="calib",
    )
    test_clean = gen.generate_clean(cfg.length_test, part_name="test")
    test = gen.inject_anomalies(test_clean)
    return {"train": train, "calib": calib, "test": test}


# --------------------------------------------------------------------------- #
# 真实数据（CSV / NPZ）
# --------------------------------------------------------------------------- #
def load_csv_series(
    path: str,
    time_col: Optional[str] = None,
    value_cols: Optional[Sequence[str]] = None,
    label_col: Optional[str] = None,
    freq: Optional[str] = None,
) -> Tuple[pd.DatetimeIndex, np.ndarray, Optional[np.ndarray]]:
    """读取 CSV：返回 (时间索引, (T, C) 数值矩阵, 可选标签)。"""
    df = pd.read_csv(path)
    if time_col is not None:
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.sort_values(time_col)
        index = pd.DatetimeIndex(df[time_col], name=time_col)
    else:
        index = pd.date_range(start="1970-01-01", periods=len(df), freq=freq or "1min")

    if value_cols:
        cols = list(value_cols)
    else:
        drop = {label_col} if label_col else set()
        cols = [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
    if not cols:
        raise ValueError("未找到数值列，请通过 --value-cols 指定")

    values = df[cols].to_numpy(dtype=np.float64)
    labels = df[label_col].to_numpy(dtype=np.int8) if label_col else None
    return index, values, labels


def sanitize_series(values: np.ndarray, index: Optional[pd.DatetimeIndex] = None) -> np.ndarray:
    """缺失值线性插值 + 去 inf + 补边界，返回 float32。"""
    arr = np.asarray(values, dtype=np.float64).copy()
    if arr.ndim == 1:
        arr = arr[:, None]
    if not np.isfinite(arr).all():
        for ch in range(arr.shape[1]):
            col = pd.Series(arr[:, ch])
            if np.isinf(col).any():
                col = col.replace([np.inf, -np.inf], np.nan)
            if col.isna().any():
                col = col.interpolate(limit_direction="both").fillna(0.0)
            arr[:, ch] = col.to_numpy()
    return arr.astype(np.float32)


def labels_to_intervals(labels: np.ndarray) -> List[Tuple[int, int]]:
    """把点级 0/1 标签转成 [start, end) 区间列表。"""
    y = np.asarray(labels).astype(np.int8).ravel()
    edges = np.diff(np.concatenate([[0], y, [0]]))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def bundle_from_csv(
    path: str,
    name: str = "csv",
    time_col: Optional[str] = None,
    value_cols: Optional[Sequence[str]] = None,
    label_col: Optional[str] = None,
    freq: Optional[str] = None,
) -> TimeSeriesBundle:
    """把 CSV 封装为 TimeSeriesBundle（便于与合成数据共用同一套流程）。"""
    index, values, labels = load_csv_series(path, time_col, value_cols, label_col, freq)
    values = sanitize_series(values, index)
    if labels is None:
        labels = np.zeros(len(values), dtype=np.int8)
    labels = np.asarray(labels, dtype=np.int8).ravel()
    if len(labels) != len(values):
        raise ValueError("label 列长度与数据长度不一致")

    intervals = labels_to_intervals(labels)
    anomalies = [
        Anomaly(id=i, start=s, end=e, type="labeled", channels=list(range(values.shape[1])))
        for i, (s, e) in enumerate(intervals)
    ]
    masks = np.repeat(labels[:, None], values.shape[1], axis=1).astype(np.int8)
    return TimeSeriesBundle(
        index=index, values=values, labels=labels, channel_masks=masks, anomalies=anomalies, name=name
    )


def load_npz_series(path: str) -> TimeSeriesBundle:
    """读取 .npz：支持 values/(T,C)、time/(T,)、label/(T,)，键名大小写不敏感。"""
    payload = np.load(path, allow_pickle=True)
    keys = {k.lower(): k for k in payload.files}
    if "values" in keys:
        values = np.asarray(payload[keys["values"]], dtype=np.float64)
    elif "data" in keys:
        values = np.asarray(payload[keys["data"]], dtype=np.float64)
    else:
        candidates = [
            k for k in payload.files if np.issubdtype(np.asarray(payload[k]).dtype, np.number)
        ]
        if not candidates:
            raise ValueError(f"{path} 中找不到数值数组；请提供键名 values")
        values = np.asarray(payload[candidates[0]], dtype=np.float64)
    values = sanitize_series(values)

    n = values.shape[0]
    if "time" in keys:
        raw_time = payload[keys["time"]]
        index = pd.DatetimeIndex(pd.to_datetime(raw_time))
        if len(index) != n:
            raise ValueError("time 数组长度与 values 不一致")
    else:
        index = pd.date_range("1970-01-01", periods=n, freq="min")

    labels = (
        np.asarray(payload[keys["label"]], dtype=np.int8).ravel()
        if "label" in keys
        else np.zeros(n, dtype=np.int8)
    )
    if labels.shape[0] != n:
        raise ValueError("label 数组长度与 values 不一致")

    intervals = labels_to_intervals(labels)
    anomalies = [
        Anomaly(id=i, start=s, end=e, type="labeled", channels=list(range(values.shape[1])))
        for i, (s, e) in enumerate(intervals)
    ]
    masks = np.repeat(labels[:, None], values.shape[1], axis=1).astype(np.int8)
    return TimeSeriesBundle(
        index=index,
        values=values,
        labels=labels,
        channel_masks=masks,
        anomalies=anomalies,
        name=Path(path).stem,
    )
