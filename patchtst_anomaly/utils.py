"""通用工具函数：随机种子、设备、序列化、计时。"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np

# torch 在部分环境（例如只做数据预览）可能不存在，这里做延迟/容错导入。
try:  # pragma: no cover - 依赖运行环境
    import torch
except Exception:  # noqa: BLE001
    torch = None  # type: ignore[assignment]


def set_seed(seed: int = 42) -> None:
    """固定 python / numpy / torch 的随机源，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def resolve_device(name: str = "auto") -> str:
    """把 'auto' 解析为 cuda / mps / cpu。"""
    if torch is None:
        return "cpu"
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def count_parameters(model: Any) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _to_builtin(obj: Any) -> Any:
    """把 numpy / torch 标量递归转换为可 JSON 序列化的 python 对象。"""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if torch is not None and isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    return obj


def save_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_to_builtin(payload), f, ensure_ascii=False, indent=2)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_npz(path: str | Path, **arrays: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


class Timer:
    """轻量计时器：with Timer() as t: ... ; t.elapsed"""

    def __init__(self) -> None:
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.elapsed = time.perf_counter() - self._t0


class History:
    """训练曲线记录（纯 python，方便直接写 JSON / 画图）。"""

    def __init__(self) -> None:
        self.epochs: list[int] = []
        self.train_loss: list[float] = []
        self.val_loss: list[float] = []
        self.lr: list[float] = []
        self.epoch_time_s: list[float] = []

    def append(self, epoch: int, train_loss: float, val_loss: float, lr: float, secs: float) -> None:
        self.epochs.append(epoch)
        self.train_loss.append(float(train_loss))
        self.val_loss.append(float(val_loss))
        self.lr.append(float(lr))
        self.epoch_time_s.append(float(secs))

    @property
    def best_val_loss(self) -> float:
        return min(self.val_loss) if self.val_loss else float("nan")

    @property
    def best_epoch(self) -> int:
        return int(self.epochs[int(np.argmin(self.val_loss))]) if self.val_loss else -1

    def to_dict(self) -> Dict[str, Iterable[float]]:
        return {
            "epoch": self.epochs,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "lr": self.lr,
            "epoch_time_s": self.epoch_time_s,
        }
