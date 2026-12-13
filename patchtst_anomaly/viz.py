"""可视化：总览、异常样本逐条对比、分数分布、embedding PCA、训练曲线。

中文字体：自动在常见 Windows/macOS/Linux 字体中找一个可用的；找不到时自动
回退为英文标签（图里不会出现方块）。
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")  # 无界面环境也能出图
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from .data import TimeSeriesBundle  # noqa: E402
from .scoring import ScoreResult  # noqa: E402

_CJK_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "PingFang SC",
    "Hiragino Sans GB",
    "Arial Unicode MS",
]
_ASCII_FALLBACK = ["DejaVu Sans", "Arial", "Liberation Sans"]


def configure_matplotlib(cjk: Optional[bool] = None, dpi: int = 140) -> Dict[str, Any]:
    """配置字体与风格，返回 {"cjk": bool, "font": str}。"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen: Optional[str] = None
    for name in _CJK_CANDIDATES:
        if name in available:
            chosen = name
            break
    use_cjk = (chosen is not None) if cjk is None else (cjk and chosen is not None)
    if use_cjk and chosen:
        plt.rcParams["font.sans-serif"] = [chosen] + _ASCII_FALLBACK
    else:
        plt.rcParams["font.sans-serif"] = _ASCII_FALLBACK
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "figure.dpi": dpi,
            "savefig.dpi": dpi,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
            "axes.titlesize": 10,
            "figure.autolayout": True,
        }
    )
    return {"cjk": bool(use_cjk), "font": chosen or _ASCII_FALLBACK[0]}


def _t(en: str, zh: str, cjk: bool) -> str:
    return zh if cjk else en


def _segment_ranges(bundle: TimeSeriesBundle) -> List[Tuple[int, int, str]]:
    return [(a.start, a.end, a.type) for a in bundle.anomalies]


def _shade_anomalies(ax: Any, bundle: TimeSeriesBundle, cjk: bool, label: bool = True) -> None:
    for i, (s, e, atype) in enumerate(_segment_ranges(bundle)):
        ax.axvspan(s, e, color="#ff4d4f", alpha=0.16, lw=0, label=_t("anomaly", "真实异常", cjk) if label and i == 0 else None)


def _line(ax: Any, x: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
    if x.size <= 4000:
        ax.plot(x, y, **kwargs)
    else:
        # 超长序列做包络，避免线条糊成一团
        n_bins = 1500
        edges = np.linspace(x[0], x[-1], n_bins + 1).astype(int)
        lo = np.array([y[a:b].min() for a, b in zip(edges[:-1], edges[1:]) if b > a])
        hi = np.array([y[a:b].max() for a, b in zip(edges[:-1], edges[1:]) if b > a])
        centers = (edges[:-1] + edges[1:]) / 2.0
        ax.fill_between(centers[: lo.size], lo, hi, alpha=0.35, lw=0, **kwargs)
        ax.plot(centers[: lo.size], (lo + hi) / 2.0, lw=0.8, **kwargs)


# --------------------------------------------------------------------------- #
# 图 1：总览（通道 + 分数热力图 + 聚合分数）
# --------------------------------------------------------------------------- #
def plot_overview(
    bundle: TimeSeriesBundle,
    result: ScoreResult,
    threshold: float,
    path: str | Path,
    *,
    cjk: bool = False,
    max_channels: int = 4,
) -> str:
    n_channels = bundle.n_channels
    shown = min(n_channels, max_channels)
    fig = plt.figure(figsize=(16, 2.4 * shown + 4.2))
    gs = fig.add_gridspec(shown + 2, 1, height_ratios=[1] * shown + [1.3, 1.3], hspace=0.35)
    t = np.arange(bundle.length)

    for i in range(shown):
        ax = fig.add_subplot(gs[i])
        _shade_anomalies(ax, bundle, cjk)
        ax.plot(t, bundle.values[:, i], lw=0.7, color="#1f77b4")
        ax.set_ylabel(f"ch{i}")
        ax.set_xlim(0, bundle.length)
        if i == 0:
            ax.set_title(
                _t(
                    f"Test series ({bundle.length} pts, {n_channels} channels; shaded = ground-truth anomalies)",
                    f"测试序列（{bundle.length} 点 / {n_channels} 通道；红色阴影 = 真实异常）",
                    cjk,
                )
            )
            ax.legend(loc="upper right", fontsize=8, ncol=2)

    # 逐通道异常分热力图
    ax = fig.add_subplot(gs[shown])
    z = result.channel_scores.T
    im = ax.imshow(
        z,
        aspect="auto",
        interpolation="nearest",
        cmap="magma",
        extent=[0, bundle.length, n_channels - 0.5, -0.5],
    )
    ax.set_yticks(range(n_channels))
    ax.set_yticklabels([f"ch{i}" for i in range(n_channels)])
    ax.set_title(_t("Per-channel anomaly score (z-score of reconstruction error)", "逐通道异常分（重构误差 z-score）", cjk))
    ax.grid(False)
    fig.colorbar(im, ax=ax, pad=0.01, fraction=0.02)

    # 聚合分数
    ax = fig.add_subplot(gs[shown + 1])
    _shade_anomalies(ax, bundle, cjk, label=False)
    ax.plot(t, result.scores, lw=0.7, color="#722ed1", label=_t("anomaly score", "异常分", cjk))
    if np.isfinite(threshold):
        ax.axhline(threshold, color="#fa8c16", ls="--", lw=1.0, label=f"threshold={threshold:.2f}")
    if result.predictions is not None:
        alerts = np.where(result.predictions == 1)[0]
        if alerts.size:
            ax.scatter(alerts, result.scores[alerts], s=3, color="#ff4d4f", label=_t("alerts", "报警点", cjk))
    ax.set_xlim(0, bundle.length)
    ax.set_xlabel(_t("time step", "时间步", cjk))
    ax.set_title(_t("Aggregated anomaly score", "聚合异常分与阈值", cjk))
    ax.legend(loc="upper right", fontsize=8)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


# --------------------------------------------------------------------------- #
# 图 2：逐条异常放大（解释性最好）
# --------------------------------------------------------------------------- #
def plot_anomaly_cases(
    bundle: TimeSeriesBundle,
    result: ScoreResult,
    path: str | Path,
    *,
    cjk: bool = False,
    top_k: int = 3,
    context_margin: int = 120,
) -> str:
    anomalies = sorted(bundle.anomalies, key=lambda a: a.length, reverse=True)[:top_k]
    if not anomalies:
        raise ValueError("没有异常区间可画")
    n = len(anomalies)
    fig, axes = plt.subplots(n, 2, figsize=(16, 2.8 * n + 1.0), squeeze=False)
    for row, a in enumerate(anomalies):
        start = max(0, a.start - context_margin)
        end = min(bundle.length, a.end + context_margin)
        idx = np.arange(start, end)
        ax = axes[row, 0]
        for ch in a.channels:
            ax.plot(idx, bundle.values[start:end, ch], lw=0.9, label=f"ch{ch}")
        ax.axvspan(a.start, a.end, color="#ff4d4f", alpha=0.15, lw=0)
        ax.axvline(a.start, color="#ff4d4f", ls=":", lw=0.9)
        ax.axvline(a.end, color="#ff4d4f", ls=":", lw=0.9)
        ax.set_title(
            _t(
                f"#{a.id} {a.type} | {a.start}-{a.end} (len={a.length}) | channels={a.channels}",
                f"异常 #{a.id} 类型={a.type} 区间=[{a.start}, {a.end}) 长度={a.length} 通道={a.channels}",
                cjk,
            )
        )
        ax.legend(loc="upper right", fontsize=7)
        ax.set_xlim(start, end)

        ax2 = axes[row, 1]
        ax2.fill_between(idx, 0, result.scores[start:end], color="#722ed1", alpha=0.25)
        ax2.plot(idx, result.scores[start:end], lw=1.0, color="#722ed1")
        ax2.axvspan(a.start, a.end, color="#ff4d4f", alpha=0.10, lw=0)
        if np.isfinite(result.threshold or np.inf):
            ax2.axhline(float(result.threshold), color="#fa8c16", ls="--", lw=1.0)
        if result.predictions is not None:
            hit = idx[result.predictions[idx] == 1]
            if hit.size:
                ax2.scatter(hit, result.scores[hit], s=6, color="#ff4d4f")
        ax2.set_title(_t("anomaly score in this window", "该区间内的异常分", cjk))
        ax2.set_xlim(start, end)

    axes[0, 0].set_ylabel(_t("value", "数值", cjk))
    axes[-1, 0].set_xlabel(_t("time step", "时间步", cjk))
    axes[-1, 1].set_xlabel(_t("time step", "时间步", cjk))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


# --------------------------------------------------------------------------- #
# 图 3：分数分布（正常 vs 异常）+ 阈值
# --------------------------------------------------------------------------- #
def plot_score_distribution(
    bundle: TimeSeriesBundle,
    result: ScoreResult,
    path: str | Path,
    *,
    cjk: bool = False,
) -> str:
    labels = np.asarray(bundle.labels).astype(bool)
    normal = result.scores[~labels]
    anom = result.scores[labels]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
    ax = axes[0]
    bins = np.linspace(float(result.scores.min()), float(result.scores.max()), 80)
    ax.hist(normal, bins=bins, alpha=0.65, label=_t("normal", "正常点", cjk), color="#1f77b4", density=True)
    if anom.size:
        ax.hist(anom, bins=bins, alpha=0.65, label=_t("anomaly", "异常点", cjk), color="#ff4d4f", density=True)
    if np.isfinite(float(result.threshold or np.inf)):
        ax.axvline(float(result.threshold), color="#fa8c16", ls="--", label=_t("threshold", "阈值", cjk))
    ax.set_yscale("log")
    ax.set_xlabel(_t("anomaly score", "异常分", cjk))
    ax.set_ylabel(_t("density (log)", "密度（对数）", cjk))
    ax.set_title(_t("Score distribution: normal vs anomalous points", "异常分分布：正常点 vs 异常点", cjk))
    ax.legend(fontsize=8)

    ax = axes[1]
    if anom.size:
        sorted_anom = np.sort(anom)[::-1]
        ax.plot(np.arange(1, sorted_anom.size + 1), sorted_anom, lw=1.2, color="#ff4d4f", label=_t("anomaly points", "异常点（降序）", cjk))
    if np.isfinite(float(result.threshold or np.inf)):
        ax.axhline(float(result.threshold), color="#fa8c16", ls="--", label=_t("threshold", "阈值", cjk))
    ax.set_xlabel(_t("rank", "排名", cjk))
    ax.set_ylabel(_t("score", "分数", cjk))
    ax.set_title(_t("Anomalous points ranked by score", "异常点分数排序（阈值应切在低分处）", cjk))
    ax.legend(fontsize=8)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


# --------------------------------------------------------------------------- #
# 图 4：EMBEDDING 的 PCA 可视化
# --------------------------------------------------------------------------- #
def pca_2d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    x = x / np.maximum(std, 1e-8)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    return (u[:, :2] * s[:2]).astype(np.float32)


def plot_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    types: Optional[Sequence[str]] = None,
    path: str | Path = "embeddings.png",
    *,
    cjk: bool = False,
) -> str:
    """embeddings: (N, d)；labels: (N,) 0/1；types: 每条样本的异常类型（可空）。"""
    emb = pca_2d(embeddings)
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    y = np.asarray(labels).astype(bool)
    ax.scatter(emb[~y, 0], emb[~y, 1], s=8, alpha=0.45, c="#1f77b4", label=_t("normal", "正常窗口", cjk))
    if y.any():
        ax.scatter(emb[y, 0], emb[y, 1], s=14, alpha=0.85, c="#ff4d4f", label=_t("anomalous", "含异常窗口", cjk))
        if types is not None:
            type_arr = np.asarray(types, dtype=object)
            for tname in sorted({t for t in type_arr[y] if t}):
                mask = y & (type_arr == tname)
                if mask.any():
                    ax.scatter(emb[mask, 0], emb[mask, 1], s=22, alpha=0.9, label=f"{tname}")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title(_t("Patch embeddings projected by PCA", "Patch embedding 的 PCA 投影", cjk))
    ax.legend(fontsize=8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


# --------------------------------------------------------------------------- #
# 图 5：训练曲线
# --------------------------------------------------------------------------- #
def plot_training_curves(history: Dict[str, Sequence[float]], path: str | Path, *, cjk: bool = False) -> str:
    epochs = np.asarray(history["epoch"])
    train = np.asarray(history["train_loss"])
    val = np.asarray(history["val_loss"])
    lr = np.asarray(history["lr"])
    secs = np.asarray(history["epoch_time_s"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))
    ax = axes[0]
    ax.plot(epochs, train, marker="o", ms=2.5, lw=1.2, label=_t("train MSE", "训练 MSE", cjk))
    ax.plot(epochs, val, marker="s", ms=2.5, lw=1.2, label=_t("val MSE", "验证 MSE", cjk))
    best = int(np.argmin(val))
    ax.scatter([epochs[best]], [val[best]], s=60, facecolors="none", edgecolors="#fa8c16", zorder=5, label=_t("best epoch", "最优 epoch", cjk))
    ax.set_xlabel(_t("epoch", "epoch", cjk))
    ax.set_ylabel("MSE")
    ax.set_yscale("log")
    ax.set_title(_t("Reconstruction loss", "重构损失曲线", cjk))
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(epochs, lr, color="#722ed1", lw=1.2, label=_t("learning rate", "学习率", cjk))
    ax.set_xlabel(_t("epoch", "epoch", cjk))
    ax.set_ylabel("LR")
    ax.set_title(_t("Learning rate schedule", "学习率调度", cjk))
    ax2 = ax.twinx()
    ax2.bar(epochs, secs, alpha=0.25, color="#13c2c2", label=_t("epoch time (s)", "单 epoch 耗时(s)", cjk))
    ax2.set_ylabel(_t("seconds", "秒", cjk))
    ax2.grid(False)
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lines, labels, fontsize=8, loc="upper right")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


__all__ = [
    "configure_matplotlib",
    "plot_overview",
    "plot_anomaly_cases",
    "plot_score_distribution",
    "plot_embeddings",
    "plot_training_curves",
    "pca_2d",
]
