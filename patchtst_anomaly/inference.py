"""推理 API：从 checkpoint 恢复模型，对任意多变量序列打分并输出报警区间。

示例
----
>>> from patchtst_anomaly.inference import AnomalyDetector
>>> det = AnomalyDetector.from_checkpoint("runs/demo/checkpoints/best.pt")
>>> result = det.score(values)          # values: (T, C) 原始量纲
>>> result.predictions.sum(), result.threshold
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .config import Config
from .dataset import NormalizationManager, overlapping_windows
from .metrics import labels_to_ranges
from .model import PatchTSTAutoencoder
from .scoring import (
    AnomalyScorer,
    ChannelCalibration,
    ScoreResult,
    finalize_errors,
    score_tensor_batches,
    select_threshold,
)
from .trainer import load_checkpoint
from .utils import save_json

# 让 AnomalyDetector 可以直接接受 "auto"/"cuda" 之类的字符串
def _resolve_device(name: str) -> str:
    if name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return name


@dataclass
class Alert:
    """一个连续的报警区间。"""

    start: int
    end: int                  # 左闭右开
    peak_index: int
    peak_score: float
    mean_score: float

    @property
    def length(self) -> int:
        return self.end - self.start

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": int(self.start),
            "end": int(self.end),
            "length": int(self.length),
            "peak_index": int(self.peak_index),
            "peak_score": float(self.peak_score),
            "mean_score": float(self.mean_score),
        }


def extract_alerts(scores: np.ndarray, predictions: np.ndarray) -> List[Alert]:
    """把 0/1 报警序列转成区间列表。"""
    alerts: List[Alert] = []
    for s, e in labels_to_ranges(predictions):
        seg = np.asarray(scores[s:e], dtype=np.float64)
        peak = int(np.argmax(seg)) + s
        alerts.append(
            Alert(
                start=int(s),
                end=int(e),
                peak_index=peak,
                peak_score=float(scores[peak]),
                mean_score=float(seg.mean()),
            )
        )
    return alerts


class AnomalyDetector:
    """封装：模型 + 归一化 + 通道校准 + 阈值，一条龙打分。"""

    def __init__(
        self,
        model: PatchTSTAutoencoder,
        normalizer: NormalizationManager,
        scorer: AnomalyScorer,
        cfg: Config,
        *,
        device: str = "auto",
        batch_size: int = 256,
        weight_mode: str = "uniform",
        threshold: Optional[float] = None,
        threshold_info: Optional[Dict[str, Any]] = None,
        extras: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model.to(_resolve_device(device)).eval()
        self.normalizer = normalizer
        self.scorer = scorer
        self.cfg = cfg
        self.device = _resolve_device(device)
        self.batch_size = int(batch_size)
        self.weight_mode = weight_mode
        self.threshold = float(threshold) if threshold is not None else float("inf")
        self.threshold_info = threshold_info or {}
        self.extras = extras or {}

    # ------------------------------------------------------------------ #
    # 构造
    # ------------------------------------------------------------------ #
    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        device: str = "auto",
        config: Optional[Config] = None,
        batch_size: int = 256,
        weight_mode: str = "uniform",
    ) -> "AnomalyDetector":
        payload = load_checkpoint(checkpoint, map_location="cpu")
        if config is None:
            # 用 checkpoint 内保存的配置重建（不依赖原 configs 文件）
            from .config import from_dict

            raw = {
                "data": payload.get("data_config", {}),
                "model": payload.get("model_config", {}),
                "train": payload.get("train_config", {}),
                "score": payload.get("score_config", {}),
            }
            config = from_dict(raw)
        model = PatchTSTAutoencoder.from_config(config.model, context_len=int(payload["context_len"]))
        model.load_state_dict(payload["model_state"])
        normalizer = NormalizationManager.from_dict(payload["normalizer"])
        calibration = payload.get("calibration") or {}
        scorer = AnomalyScorer(
            config.score,
            ChannelCalibration.from_dict(calibration["calibration"])
            if "calibration" in calibration
            else None,
        )
        thresh = (payload.get("threshold") or {}).get("threshold")
        return cls(
            model=model,
            normalizer=normalizer,
            scorer=scorer,
            cfg=config,
            device=device,
            batch_size=batch_size,
            weight_mode=weight_mode,
            threshold=thresh,
            threshold_info=payload.get("threshold") or {},
            extras={"channels": payload.get("channels"), "metrics": payload.get("metrics", {})},
        )

    @classmethod
    def from_model(
        cls,
        model: PatchTSTAutoencoder,
        normalizer: NormalizationManager,
        cfg: Config,
        *,
        device: str = "auto",
    ) -> "AnomalyDetector":
        return cls(model, normalizer, AnomalyScorer(cfg.score), cfg, device=device)

    # ------------------------------------------------------------------ #
    # 校准与阈值
    # ------------------------------------------------------------------ #
    def calibrate(self, clean_values: np.ndarray) -> ChannelCalibration:
        """在干净数据上估计逐通道误差分布（z-score 的 mu/sigma）。"""
        errors = self.estimate_errors(clean_values)
        calibration = ChannelCalibration.fit(errors)
        self.scorer.calibration = calibration
        return calibration

    def fit_threshold(
        self,
        scores: np.ndarray,
        labels: Optional[np.ndarray] = None,
        method: Optional[str] = None,
    ) -> float:
        cfg = self.cfg.score
        if method is not None:
            cfg = ScoreConfig(**{**cfg.__dict__, "threshold_method": method})
        result = select_threshold(scores, cfg, labels=labels)
        self.threshold = float(result.threshold)
        self.threshold_info = result.to_dict()
        return self.threshold

    # ------------------------------------------------------------------ #
    # 打分
    # ------------------------------------------------------------------ #
    def estimate_errors(self, values: np.ndarray, chunk: int = 200_000) -> np.ndarray:
        """返回 (T, C) 逐点平均平方误差（原始归一化尺度，非 z-score）。"""
        arr = np.asarray(values, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[0] < self.cfg.data.context_len:
            raise ValueError(
                f"序列长度 {arr.shape[0]} 小于窗口长度 {self.cfg.data.context_len}，无法打分"
            )
        normalized = self.normalizer.transform(arr)
        length = self.cfg.data.context_len
        stride = max(1, min(self.cfg.score.stride, length))
        windows = overlapping_windows(normalized, length, stride)
        starts = [s for s, _ in windows]
        batch_arr = np.stack([w for _, w in windows], axis=0)

        # 分块跑，避免一次性占用过多内存
        sum_err = np.zeros((arr.shape[0], arr.shape[1]), dtype=np.float64)
        weight_sum = np.zeros((arr.shape[0], 1), dtype=np.float64)
        for i in range(0, batch_arr.shape[0], chunk):
            se, ws = score_tensor_batches(
                self.model,
                batch_arr[i : i + chunk],
                starts[i : i + chunk],
                arr.shape[0],
                device=self.device,
                batch_size=self.batch_size,
                weight_mode=self.weight_mode,
            )
            sum_err += se
            weight_sum += ws
        return finalize_errors(sum_err, weight_sum)

    def score(
        self,
        values: np.ndarray,
        *,
        timestamps: Optional[Sequence[Any]] = None,
        labels: Optional[np.ndarray] = None,
    ) -> ScoreResult:
        """对序列打分；若已设置阈值则同时给出 0/1 报警。"""
        errors = self.estimate_errors(values)
        result = self.scorer.score_errors(errors)
        if timestamps is not None:
            if len(timestamps) != result.length:
                raise ValueError("timestamps 长度与序列长度不一致")
            result.timestamp = np.asarray(timestamps, dtype=object)
        if np.isfinite(self.threshold):
            result.with_threshold(self.threshold)
        result.meta = {
            "channels": int(errors.shape[1]),
            "context_len": int(self.cfg.data.context_len),
            "stride": int(self.cfg.score.stride),
            "aggregation": self.cfg.score.aggregation,
            "smooth_window": int(self.cfg.score.smooth_window),
        }
        return result

    # ------------------------------------------------------------------ #
    # 便捷：输出 CSV + 区间 JSON
    # ------------------------------------------------------------------ #
    def export(
        self,
        result: ScoreResult,
        out_dir: str | Path,
        *,
        prefix: str = "predictions",
        extra_columns: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, str]:
        import pandas as pd

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        n = result.length
        data: Dict[str, Any] = {}
        if result.timestamp is not None:
            data["time"] = result.timestamp
        else:
            data["step"] = np.arange(n)
        data["score"] = result.scores
        if result.predictions is not None:
            data["prediction"] = result.predictions
            alerts = extract_alerts(result.scores, result.predictions)
            data["alert_id"] = np.full(n, -1, dtype=np.int32)
            for aid, alert in enumerate(alerts):
                data["alert_id"][alert.start : alert.end] = aid
        else:
            alerts = []
        if extra_columns:
            for k, v in extra_columns.items():
                data[k] = v

        df = pd.DataFrame(data)
        csv_path = out_dir / f"{prefix}.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        payload = {
            "summary": result.summary(),
            "threshold_info": self.threshold_info,
            "alerts": [a.to_dict() for a in alerts],
        }
        json_path = out_dir / f"{prefix}_alerts.json"
        save_json(json_path, payload)
        return {"csv": str(csv_path), "json": str(json_path)}

    # ------------------------------------------------------------------ #
    @property
    def is_calibrated(self) -> bool:
        return self.scorer.calibration is not None


__all__ = ["AnomalyDetector", "Alert", "extract_alerts"]
