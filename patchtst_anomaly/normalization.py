"""逐通道归一化（不依赖 torch，便于只做数据预览的环境复用）。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class NormalizationManager:
    """逐通道 z-score 归一化（只用训练段统计量，避免信息泄漏）。

    ``mean`` / ``std`` 的形状为 (C,)，推理时必须复用训练时保存的同一份统计量。
    """

    mean: np.ndarray   # (C,)
    std: np.ndarray    # (C,)
    eps: float = 1e-6

    @classmethod
    def fit(cls, values: np.ndarray, eps: float = 1e-6) -> "NormalizationManager":
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"期望 (T, C) 二维数组，收到 {arr.shape}")
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        std = np.where(std < eps, 1.0, std)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32), eps=eps)

    def transform(self, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32)
        return ((arr - self.mean[None, :]) / (self.std[None, :] + self.eps)).astype(np.float32)

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32)
        return (arr * (self.std[None, :] + self.eps) + self.mean[None, :]).astype(np.float32)

    def to_dict(self) -> Dict[str, object]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "eps": float(self.eps)}

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "NormalizationManager":
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float32),
            std=np.asarray(payload["std"], dtype=np.float32),
            eps=float(payload.get("eps", 1e-6)),
        )


__all__ = ["NormalizationManager"]
