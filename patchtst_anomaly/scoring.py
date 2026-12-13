"""异常打分：窗口重构误差 -> 逐点误差 -> 逐通道 z-score -> 通道聚合 -> 平滑 -> 阈值。

打分流程（推理期）
------------------
1. 用重叠滑窗覆盖整条序列，窗口之间做 overlap-add 加权平均，
   得到每个点、每个通道的重构平方误差 ``e[t, c]``；
2. 用**干净校准集**上逐通道误差的均值/标准差做 z-score：
   ``z[t, c] = (e[t, c] - mu_c) / sigma_c``，消除通道间量纲与难度差异；
3. 通道聚合（max / mean / topk）得到逐点异常分 ``s[t]``；
4. 可选平滑（默认尾随平均，**因果**，可直接用于在线检测）；
5. 与阈值比较得到 0/1 报警序列。

所有函数都只依赖 numpy，方便单测；torch 只在 ``score_tensor_batches`` 里出现。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import ScoreConfig
from .metrics import best_f1_threshold, pot_threshold, quantile_threshold


# --------------------------------------------------------------------------- #
# 误差 -> 分数
# --------------------------------------------------------------------------- #
def aggregate_channels(z: np.ndarray, mode: str = "max", topk: int = 2) -> np.ndarray:
    """(T, C) 逐通道分数 -> (T,) 聚合分数。"""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"期望 (T, C)，收到 {z.shape}")
    if mode == "max":
        return z.max(axis=1)
    if mode == "mean":
        return z.mean(axis=1)
    if mode == "topk":
        k = int(np.clip(topk, 1, z.shape[1]))
        part = np.partition(z, -k, axis=1)[:, -k:]
        return part.mean(axis=1)
    raise ValueError(f"未知聚合方式: {mode}")


def smooth_scores(scores: np.ndarray, window: int = 1, mode: str = "trailing") -> np.ndarray:
    """分数平滑。``trailing`` 只使用当前及历史点（因果，线上可用）。"""
    arr = np.asarray(scores, dtype=np.float64).ravel()
    window = int(window)
    if window <= 1 or arr.size == 0:
        return arr.copy()
    if mode == "trailing":
        kernel = np.ones(window, dtype=np.float64) / window
        padded = np.r_[np.full(window - 1, arr[0]), arr]
        return np.convolve(padded, kernel, mode="valid")
    if mode == "centered":
        left = window // 2
        right = window - 1 - left
        padded = np.r_[np.full(left, arr[0]), arr, np.full(right, arr[-1])]
        kernel = np.ones(window, dtype=np.float64) / window
        return np.convolve(padded, kernel, mode="valid")
    raise ValueError(f"未知平滑方式: {mode}")


def overlap_add(
    errors: np.ndarray,
    starts: Sequence[int],
    total_len: int,
    window_len: int,
    weight_mode: str = "uniform",
) -> Tuple[np.ndarray, np.ndarray]:
    """把每个窗口的逐点误差叠加回时间轴，返回 (累加误差, 累加权重)。

    Args:
        errors: (K, C, L) 每个窗口的逐点误差
        starts: (K,) 每个窗口的起点
        total_len: 序列总长
        window_len: 窗长 L
        weight_mode: uniform / triangular（三角窗，中心权重高，受窗口边界影响小）

    Returns:
        (sum_err (T, C), weight_sum (T, 1))
    """
    errors = np.asarray(errors, dtype=np.float64)
    k, c, length = errors.shape
    if length != window_len:
        raise ValueError("errors 的最后一维必须等于 window_len")
    sum_err = np.zeros((int(total_len), c), dtype=np.float64)
    weight_sum = np.zeros((int(total_len), 1), dtype=np.float64)
    if weight_mode == "uniform":
        w = np.ones(window_len, dtype=np.float64)
    elif weight_mode == "triangular":
        w = 1.0 + np.hanning(window_len + 2)[1:-1]
    else:
        raise ValueError(f"未知权重模式: {weight_mode}")
    for i, start in enumerate(starts):
        start = int(start)
        valid = min(window_len, total_len - start)
        if valid <= 0:
            continue
        sum_err[start : start + valid] += errors[i, :, :valid].T * w[:valid, None]
        weight_sum[start : start + valid, 0] += w[:valid]
    return sum_err, weight_sum


@dataclass
class ChannelCalibration:
    """逐通道误差统计量（来自干净校准集）。"""

    mean: np.ndarray
    std: np.ndarray
    n_points: int = 0
    eps: float = 1e-6

    @classmethod
    def fit(cls, errors: np.ndarray, eps: float = 1e-6) -> "ChannelCalibration":
        """errors: (T, C) 或 (N, C) 的逐点平方误差。"""
        arr = np.asarray(errors, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError("errors 需要是 (T, C)")
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        std = np.where(std < eps, max(float(mean.mean()), eps) * 0.1, std)
        return cls(mean=mean, std=np.maximum(std, eps), n_points=int(arr.shape[0]), eps=eps)

    def zscore(self, errors: np.ndarray) -> np.ndarray:
        arr = np.asarray(errors, dtype=np.float64)
        return (arr - self.mean[None, :]) / (self.std[None, :] + self.eps)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "n_points": int(self.n_points),
            "eps": float(self.eps),
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ChannelCalibration":
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float64),
            std=np.asarray(payload["std"], dtype=np.float64),
            n_points=int(payload.get("n_points", 0)),
            eps=float(payload.get("eps", 1e-6)),
        )


@dataclass
class ScoreResult:
    """一次完整打分的结果。"""

    scores: np.ndarray          # (T,) 聚合后的异常分
    raw_scores: np.ndarray      # (T,) 平滑前的聚合分
    channel_scores: np.ndarray  # (T, C) 平滑后的逐通道 z-score
    timestamp: Optional[np.ndarray] = None
    threshold: Optional[float] = None
    predictions: Optional[np.ndarray] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return int(self.scores.shape[0])

    def with_threshold(self, threshold: float) -> "ScoreResult":
        self.threshold = float(threshold)
        self.predictions = (self.scores >= threshold).astype(np.int8)
        return self

    def summary(self) -> Dict[str, Any]:
        pred = self.predictions
        return {
            "length": self.length,
            "threshold": self.threshold,
            "n_alerts": int(pred.sum()) if pred is not None else None,
            "alert_ratio": float(pred.mean()) if pred is not None else None,
            "score_min": float(self.scores.min()),
            "score_max": float(self.scores.max()),
            "score_mean": float(self.scores.mean()),
            "score_p99": float(np.quantile(self.scores, 0.99)),
        }


# --------------------------------------------------------------------------- #
# 阈值选择
# --------------------------------------------------------------------------- #
@dataclass
class ThresholdResult:
    threshold: float
    method: str
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"threshold": float(self.threshold), "method": self.method, **self.meta}


def select_threshold(
    calib_scores: np.ndarray,
    cfg: ScoreConfig,
    labels: Optional[np.ndarray] = None,
) -> ThresholdResult:
    """按配置选择阈值。

    * ``best_f1``：需要 labels（有监督调参；demo 里额外用它算“上限参考”）；
    * ``quantile``：干净分数的高分位数（例如 0.995，等价于 0.5% 误报率）；
    * ``pot``：极值理论，按目标误报率外推阈值；
    * ``none``：返回 +inf，不做报警（只输出分数）。
    """
    scores = np.asarray(calib_scores, dtype=np.float64).ravel()
    method = cfg.threshold_method
    if method == "none":
        return ThresholdResult(float("inf"), "none", {"note": "不做阈值判定"})
    if method == "best_f1":
        if labels is None:
            raise ValueError("threshold_method=best_f1 需要提供 labels")
        y = np.asarray(labels).ravel()
        if y.sum() == 0:
            raise ValueError("best_f1 需要至少一个正样本")
        thresh, f1, metrics = best_f1_threshold(y, scores)
        return ThresholdResult(thresh, "best_f1", {"f1": f1, "point": metrics})
    if method == "quantile":
        return ThresholdResult(
            quantile_threshold(scores, cfg.threshold_quantile),
            "quantile",
            {"quantile": cfg.threshold_quantile},
        )
    if method == "pot":
        payload = pot_threshold(scores, q=cfg.pot_quantile, risk=cfg.pot_risk, method=cfg.pot_method)
        return ThresholdResult(payload.pop("thresh"), "pot", payload)
    raise ValueError(f"未知阈值策略: {method}")


# --------------------------------------------------------------------------- #
# 打分器
# --------------------------------------------------------------------------- #
class AnomalyScorer:
    """把 (误差序列, 校准统计量, 配置) 组合成最终的异常分与报警。"""

    def __init__(self, cfg: ScoreConfig, calibration: Optional[ChannelCalibration] = None) -> None:
        self.cfg = cfg
        self.calibration = calibration

    def score_errors(self, errors: np.ndarray) -> ScoreResult:
        """errors: (T, C) 逐点平方误差（原始尺度）。"""
        if self.calibration is None:
            raise RuntimeError("需要先 fit 或传入 ChannelCalibration")
        z = self.calibration.zscore(errors)
        raw = aggregate_channels(z, mode=self.cfg.aggregation, topk=self.cfg.topk)
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        smooth = smooth_scores(raw, window=self.cfg.smooth_window, mode=self.cfg.smooth_mode)
        chan = np.stack(
            [
                smooth_scores(z[:, c], window=self.cfg.smooth_window, mode=self.cfg.smooth_mode)
                for c in range(z.shape[1])
            ],
            axis=1,
        )
        return ScoreResult(scores=smooth, raw_scores=raw, channel_scores=chan)

    # ------------------------------------------------------------------ #
    @classmethod
    def calibrate(cls, cfg: ScoreConfig, errors: np.ndarray) -> "AnomalyScorer":
        return cls(cfg, ChannelCalibration.fit(errors))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": {
                "stride": self.cfg.stride,
                "aggregation": self.cfg.aggregation,
                "topk": self.cfg.topk,
                "smooth_window": self.cfg.smooth_window,
                "smooth_mode": self.cfg.smooth_mode,
            },
            "calibration": self.calibration.to_dict() if self.calibration else None,
        }


# --------------------------------------------------------------------------- #
# torch 侧：批量计算逐点误差
# --------------------------------------------------------------------------- #
def score_tensor_batches(
    model: Any,
    windows: np.ndarray,
    starts: Sequence[int],
    total_len: int,
    *,
    device: str = "cpu",
    batch_size: int = 128,
    weight_mode: str = "uniform",
) -> Tuple[np.ndarray, np.ndarray]:
    """对一个批次的窗口跑模型，返回 overlap-add 后的 (sum_err, weight_sum)。

    Args:
        model: 已 eval 的 PatchTSTAutoencoder
        windows: (K, C, L) 归一化后的窗口
        starts: (K,) 窗口起点
        total_len: 原始序列长度
    """
    import torch

    windows = np.asarray(windows, dtype=np.float32)
    k, c, length = windows.shape
    sum_err = np.zeros((int(total_len), c), dtype=np.float64)
    weight_sum = np.zeros((int(total_len), 1), dtype=np.float64)
    if weight_mode == "uniform":
        w = np.ones(length, dtype=np.float64)
    elif weight_mode == "triangular":
        w = 1.0 + np.hanning(length + 2)[1:-1]
    else:
        raise ValueError(f"未知权重模式: {weight_mode}")

    with torch.no_grad():
        for i in range(0, k, batch_size):
            batch = torch.from_numpy(windows[i : i + batch_size]).to(device)
            recon = model(batch).reconstruction
            err = ((recon - batch) ** 2).detach().float().cpu().numpy()  # (b, C, L)
            for j in range(err.shape[0]):
                start = int(starts[i + j])
                valid = min(length, total_len - start)
                if valid <= 0:
                    continue
                sum_err[start : start + valid] += err[j, :, :valid].T * w[:valid, None]
                weight_sum[start : start + valid, 0] += w[:valid]
    return sum_err, weight_sum


def finalize_errors(sum_err: np.ndarray, weight_sum: np.ndarray) -> np.ndarray:
    """(sum_err, weight_sum) -> (T, C) 逐点平均平方误差。"""
    denom = np.maximum(weight_sum, 1e-9)
    return sum_err / denom


__all__ = [
    "aggregate_channels",
    "smooth_scores",
    "overlap_add",
    "ChannelCalibration",
    "ScoreResult",
    "ThresholdResult",
    "select_threshold",
    "AnomalyScorer",
    "score_tensor_batches",
    "finalize_errors",
]
