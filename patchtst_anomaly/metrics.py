"""评估指标：点级 / 区间级 / 点调整 F1、AUC-ROC、AUC-PR、阈值搜索、POT 阈值。

不依赖 sklearn，全部用 numpy 实现，方便在无 torch 环境里做快速校验。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _as_1d(x: np.ndarray, name: str = "array") -> np.ndarray:
    arr = np.asarray(x).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} 不能为空")
    return arr


def interval_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    """两个 [start, end) 区间的重叠长度。"""
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def labels_to_ranges(labels: np.ndarray) -> List[Tuple[int, int]]:
    """点级 0/1 标签 -> [start, end) 区间列表。"""
    y = _as_1d(labels).astype(np.int8)
    edges = np.diff(np.concatenate([[0], y, [0]]))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def ranges_to_labels(ranges: Sequence[Tuple[int, int]], length: int) -> np.ndarray:
    out = np.zeros(int(length), dtype=np.int8)
    for s, e in ranges:
        out[max(0, s) : min(length, e)] = 1
    return out


def _merge_ranges(ranges: Sequence[Tuple[int, int]], gap: int = 0) -> List[Tuple[int, int]]:
    if not ranges:
        return []
    ordered = sorted((int(s), int(e)) for s, e in ranges)
    merged = [list(ordered[0])]
    for s, e in ordered[1:]:
        if s <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(a, b) for a, b in merged]


# --------------------------------------------------------------------------- #
# 点级指标
# --------------------------------------------------------------------------- #
def point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """点级 precision / recall / f1 / accuracy + 混淆矩阵计数。"""
    y_true = _as_1d(y_true).astype(np.int8)
    y_pred = _as_1d(y_pred).astype(np.int8)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"长度不一致: {y_true.shape} vs {y_pred.shape}")
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
    }


def point_adjust(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """经典的 point-adjust 协议：只要一个真实异常段里有一个点被检出，整段判为命中。"""
    y_true = _as_1d(y_true).astype(np.int8).copy()
    y_pred = _as_1d(y_pred).astype(np.int8).copy()
    for s, e in labels_to_ranges(y_true):
        if y_pred[s:e].any():
            y_pred[s:e] = 1
    return y_pred


# --------------------------------------------------------------------------- #
# 区间级指标（更贴近“故障工单”的业务口径）
# --------------------------------------------------------------------------- #
def range_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    coverage: float = 0.6,
    tolerance: int = 0,
) -> Dict[str, Any]:
    """区间级 precision / recall / f1。

    * 真实区间被判“命中”：预测区间覆盖了它至少 ``coverage`` 比例的点；
    * 预测区间算“有效”：与某个真实区间重叠点数 >= ``coverage`` × 预测长度，
      也接受 ``tolerance`` 个点的边界容差。
    """
    y_true = _as_1d(y_true).astype(np.int8)
    y_pred = _as_1d(y_pred).astype(np.int8)
    true_ranges = labels_to_ranges(y_true)
    pred_ranges = labels_to_ranges(y_pred)

    if tolerance > 0:
        true_ranges = [(max(0, s - tolerance), e + tolerance) for s, e in true_ranges]
        true_ranges = _merge_ranges(true_ranges)

    hit = 0
    matched_pred: set[int] = set()
    for tr in true_ranges:
        need = max(1, int(np.ceil(coverage * (tr[1] - tr[0]))))
        best_idx, best_ov = -1, 0
        for pi, pr in enumerate(pred_ranges):
            ov = interval_overlap(tr, pr)
            if ov > best_ov:
                best_idx, best_ov = pi, ov
        if best_ov >= need:
            hit += 1
            matched_pred.add(best_idx)

    valid = 0
    for pi, pr in enumerate(pred_ranges):
        need = max(1, int(np.ceil(coverage * (pr[1] - pr[0]))))
        if any(interval_overlap(pr, tr) >= need for tr in true_ranges):
            valid += 1

    precision = valid / len(pred_ranges) if pred_ranges else 0.0
    recall = hit / len(true_ranges) if true_ranges else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n_true_ranges": len(true_ranges),
        "n_pred_ranges": len(pred_ranges),
        "hit_ranges": int(hit),
        "valid_ranges": int(valid),
        "range_precision": float(precision),
        "range_recall": float(recall),
        "range_f1": float(f1),
    }


# --------------------------------------------------------------------------- #
# 排序指标
# --------------------------------------------------------------------------- #
def _rankdata(x: np.ndarray) -> np.ndarray:
    """平均秩（处理并列），等价于 scipy.stats.rankdata(method='average')。"""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    sorted_x = x[order]
    i = 0
    while i < x.size:
        j = i
        while j + 1 < x.size and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg
        i = j + 1
    return ranks


def auc_roc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney U 形式的 AUC（允许并列）。"""
    y_true = _as_1d(y_true).astype(np.int8)
    scores = _as_1d(scores).astype(np.float64)
    n_pos = int(y_true.sum())
    n_neg = int(y_true.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _rankdata(scores)
    auc = (ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def auc_pr(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Average Precision（PR 曲线下面积，等价 sklearn average_precision_score）。"""
    y_true = _as_1d(y_true).astype(np.int8)
    scores = _as_1d(scores).astype(np.float64)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y = y_true[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, y.size + 1)
    ap = float(precision[y == 1].sum() / n_pos)
    return ap


# --------------------------------------------------------------------------- #
# 阈值
# --------------------------------------------------------------------------- #
def best_f1_threshold(
    y_true: np.ndarray, scores: np.ndarray
) -> Tuple[float, float, Dict[str, float]]:
    """在给定标签上枚举阈值，返回 (thresh, best_f1, point_metrics)。"""
    y_true = _as_1d(y_true).astype(np.int8)
    scores = _as_1d(scores).astype(np.float64)
    if y_true.sum() == 0:
        raise ValueError("没有正样本，无法搜索 best-F1 阈值")
    order = np.argsort(-scores, kind="mergesort")
    s, y = scores[order], y_true[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / y.sum()
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    # 只在分数变化处作为阈值候选；阈值取该分数的下一个更低值之“中”
    last = np.r_[np.where(np.diff(s) != 0)[0], s.size - 1]
    f1_last = f1[last]
    best_i = int(np.argmax(f1_last))
    idx = int(last[best_i])
    thresh = float(s[idx])
    metrics = point_metrics(y_true, (scores >= thresh).astype(np.int8))
    if f1_last[best_i] > 0:
        metrics = point_metrics(y_true, (scores > thresh).astype(np.int8))
        if metrics["f1"] >= f1_last[best_i]:
            thresh = float(np.nextafter(thresh, np.inf))
        else:
            metrics = point_metrics(y_true, (scores >= thresh).astype(np.int8))
    return thresh, float(metrics["f1"]), metrics


def quantile_threshold(scores: np.ndarray, q: float) -> float:
    if not 0.0 < q < 1.0:
        raise ValueError("quantile 必须在 (0, 1) 内")
    return float(np.quantile(_as_1d(scores).astype(np.float64), q))


# --------------------------------------------------------------------------- #
# POT（Peaks-Over-Threshold）阈值
# --------------------------------------------------------------------------- #
def _gpd_fit_mle(exceedances: np.ndarray) -> Tuple[float, float]:
    """广义帕累托分布 MLE（scipy 可用时用数值优化，否则退化为矩估计）。"""
    y = np.asarray(exceedances, dtype=np.float64)
    mean = float(y.mean())
    var = float(y.var())
    if var <= 1e-18 or mean <= 0:
        return 0.0, max(mean, 1e-9)
    try:
        from scipy import optimize
        from scipy.stats import genpareto

        def nll(theta: np.ndarray) -> float:
            xi, log_sigma = theta
            sigma = np.exp(log_sigma)
            if abs(xi) < 1e-8:
                return float(len(y) * log_sigma + y.sum() / sigma)
            r = 1.0 + xi * y / sigma
            if np.any(r <= 0):
                return 1e10
            return float(len(y) * log_sigma + (1.0 + 1.0 / xi) * np.log(r).sum())

        x0 = np.array([0.1, np.log(mean)])
        res = optimize.minimize(
            nll, x0, method="Nelder-Mead", options={"maxiter": 2000, "xatol": 1e-8, "fatol": 1e-10}
        )
        xi, log_sigma = float(res.x[0]), float(res.x[1])
        sigma = float(np.exp(log_sigma))
        if not np.isfinite(xi) or not np.isfinite(sigma) or sigma <= 0 or xi <= -0.5:
            raise RuntimeError("bad fit")
        # 用 scipy 的分布对象做一次 sanity check
        _ = genpareto.mean(xi, scale=sigma)
        return xi, sigma
    except Exception:  # noqa: BLE001  scipy 缺失或拟合失败 -> 矩估计
        xi = 0.5 * (1.0 - mean**2 / var)
        sigma = 0.5 * mean * (1.0 + mean**2 / var)
        return float(xi), float(max(sigma, 1e-9))


def pot_threshold(
    scores: np.ndarray,
    q: float = 0.98,
    risk: float = 1e-3,
    method: str = "mle",
) -> Dict[str, float]:
    """基于极值理论（GPD）的阈值估计。

    思路：用 ``q`` 分位数作为初始阈值 t0，对超出部分拟合 GPD，再按目标风险
    (误报率) ``risk`` 反解最终阈值：

        F(z) = 1 - (N_t / n) * (1 + xi * (z - t0) / sigma) ** (-1/xi)
        z = t0 + sigma / xi * ((risk * n / N_t) ** (-xi) - 1)

    返回 dict(thresh, t0, xi, sigma, n_exceed, method)。
    """
    arr = _as_1d(scores).astype(np.float64)
    if not 0.0 < q < 1.0:
        raise ValueError("q 必须在 (0, 1) 内")
    t0 = float(np.quantile(arr, q))
    exceed = arr[arr > t0]
    if exceed.size < 10:
        return {"thresh": t0, "t0": t0, "xi": 0.0, "sigma": 0.0, "n_exceed": int(exceed.size), "method": "fallback"}
    y = exceed - t0
    if method == "mom":
        mean, var = float(y.mean()), float(y.var())
        xi = 0.5 * (1.0 - mean**2 / var) if var > 0 else 0.0
        sigma = 0.5 * mean * (1.0 + mean**2 / var) if var > 0 else max(mean, 1e-9)
    else:
        xi, sigma = _gpd_fit_mle(y)
    n, nt = arr.size, exceed.size
    tail_prob = risk * n / nt
    if abs(xi) < 1e-8:
        z = t0 - sigma * float(np.log(tail_prob))
    else:
        z = t0 + sigma / xi * (tail_prob ** (-xi) - 1.0)
    if not np.isfinite(z):
        z = float(arr.max())
    return {
        "thresh": float(z),
        "t0": float(t0),
        "xi": float(xi),
        "sigma": float(sigma),
        "n_exceed": int(nt),
        "method": method,
    }


# --------------------------------------------------------------------------- #
# 组合评估
# --------------------------------------------------------------------------- #
def detection_latency(
    y_true: np.ndarray, y_pred: np.ndarray, tolerance: int = 0
) -> Dict[str, Any]:
    """对每个真实异常段，统计“首个报警点”相对段起点的延迟（点）。"""
    y_true = _as_1d(y_true).astype(np.int8)
    y_pred = _as_1d(y_pred).astype(np.int8)
    out: List[Optional[int]] = []
    for s, e in labels_to_ranges(y_true):
        seg = y_pred[max(0, s - tolerance) : e + tolerance]
        idx = np.where(seg == 1)[0]
        out.append(int(idx[0]) - tolerance if idx.size else None)
    detected = [v for v in out if v is not None]
    return {
        "latency_per_range": out,
        "mean_latency": float(np.mean(detected)) if detected else float("nan"),
        "median_latency": float(np.median(detected)) if detected else float("nan"),
    }


def evaluate(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    point_adjust_enabled: bool = True,
    range_coverage: float = 0.6,
    range_tolerance: int = 0,
    breaks: Optional[Sequence[str]] = None,
    anomalies: Optional[Iterable[Any]] = None,
) -> Dict[str, Any]:
    """完整评估：AUC + 点级 + 点调整 + 区间级 + 延迟 + 分类型召回。"""
    y_true = _as_1d(y_true).astype(np.int8)
    scores = _as_1d(scores).astype(np.float64)
    y_pred = (scores >= threshold).astype(np.int8)

    result: Dict[str, Any] = {
        "threshold": float(threshold),
        "auc_roc": auc_roc(y_true, scores),
        "auc_pr": auc_pr(y_true, scores),
        "point": point_metrics(y_true, y_pred),
        "range": range_metrics(y_true, y_pred, coverage=range_coverage, tolerance=range_tolerance),
    }
    if point_adjust_enabled:
        y_pa = point_adjust(y_true, y_pred)
        result["point_adjusted"] = point_metrics(y_true, y_pa)
    result["latency"] = detection_latency(y_true, y_pred, tolerance=range_tolerance)

    # 分异常类型召回（需要 anomalies 元信息 + 每个点的来源）
    if anomalies is not None and breaks is not None:
        per_type: Dict[str, List[float]] = {}
        for a in anomalies:
            atype = getattr(a, "type", "unknown")
            s, e = int(a.start), int(a.end)
            if e <= s:
                continue
            cov = float(y_pred[s:e].mean())
            per_type.setdefault(atype, []).append(cov)
        result["recall_by_type"] = {
            k: {"n_ranges": len(v), "mean_point_recall": float(np.mean(v)), "ranges": v}
            for k, v in per_type.items()
        }
    return result


def evaluate_unlabeled(scores: np.ndarray, threshold: float) -> Dict[str, Any]:
    """没有标签时的评估：只统计报警侧的统计量（无 P/R/F1）。"""
    scores_arr = _as_1d(scores).astype(np.float64)
    y_pred = (scores_arr >= float(threshold)).astype(np.int8)
    ranges = labels_to_ranges(y_pred)
    return {
        "threshold": float(threshold),
        "labeled": False,
        "n_points": int(scores_arr.size),
        "n_alerts": int(y_pred.sum()),
        "alert_ratio": float(y_pred.mean()),
        "n_alert_ranges": len(ranges),
        "auc_roc": float("nan"),
        "auc_pr": float("nan"),
        "point": {"precision": float("nan"), "recall": float("nan"), "f1": float("nan")},
        "range": {"range_precision": float("nan"), "range_recall": float("nan"), "range_f1": float("nan")},
    }


def flatten_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    """把嵌套指标展平成点号键，便于写 CSV / 表格。"""
    flat: Dict[str, float] = {}

    def walk(prefix: str, node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(f"{prefix}.{k}" if prefix else str(k), v)
        elif isinstance(node, (int, float, np.integer, np.floating)) and not isinstance(node, bool):
            flat[prefix] = float(node)

    walk("", metrics)
    return flat


__all__ = [
    "interval_overlap",
    "labels_to_ranges",
    "ranges_to_labels",
    "point_metrics",
    "point_adjust",
    "range_metrics",
    "auc_roc",
    "auc_pr",
    "best_f1_threshold",
    "quantile_threshold",
    "pot_threshold",
    "detection_latency",
    "evaluate",
    "evaluate_unlabeled",
    "flatten_metrics",
]
