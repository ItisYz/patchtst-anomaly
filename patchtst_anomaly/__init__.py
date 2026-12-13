"""patchtst-anomaly: 基于 PatchTST 自编码器的多变量时序异常检测 demo。

公开入口
--------
>>> from patchtst_anomaly import Config, load_config
>>> from patchtst_anomaly.pipeline import run_demo          # 一键端到端
>>> from patchtst_anomaly.inference import AnomalyDetector  # 加载 checkpoint 推理

torch 相关模块采用惰性导入：只做数据预览 / 指标计算时，无需安装 torch。
"""
from __future__ import annotations

from typing import Any

from .config import Config, DataConfig, ModelConfig, ScoreConfig, TrainConfig, load_config, save_config

__version__ = "0.1.0"

__all__ = [
    "Config",
    "DataConfig",
    "ModelConfig",
    "ScoreConfig",
    "TrainConfig",
    "load_config",
    "save_config",
    "run_demo",
    "run_fit",
    "AnomalyDetector",
    "__version__",
]


def __getattr__(name: str) -> Any:  # pragma: no cover - 惰性导入
    if name == "run_demo":
        from .pipeline import run_demo

        return run_demo
    if name == "run_fit":
        from .pipeline import run_fit

        return run_fit
    if name == "AnomalyDetector":
        from .inference import AnomalyDetector

        return AnomalyDetector
    raise AttributeError(f"module {__name__!r} 没有属性 {name!r}")
