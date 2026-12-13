"""把一次 RunResult 渲染成 Markdown 报告与终端摘要。"""
from __future__ import annotations

import platform
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .pipeline import RunResult


def _pct(x: float, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x * 100:.{digits}f}%"


def _num(x: float, digits: int = 4) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{digits}f}"


def _fmt_time(index: Any, i: int) -> str:
    try:
        return str(index[i])
    except Exception:  # noqa: BLE001
        return f"step {i}"


def _bar(ratio: float, width: int = 20) -> str:
    ratio = float(np.clip(ratio, 0.0, 1.0))
    filled = int(round(ratio * width))
    return "█" * filled + "░" * (width - filled)


def build_markdown_report(
    run: "RunResult",
    intervals: Optional[List[tuple]] = None,
) -> str:
    cfg, m = run.cfg, run.metrics
    point = m.get("point", {})
    pa = m.get("point_adjusted", {})
    rng = m.get("range", {})
    data = run.data_stats
    model = run.model_info
    hist = run.history
    test = data["test"]
    ref = run.reference

    lines: List[str] = []
    lines.append("# PatchTST 多变量时序异常检测报告\n")
    lines.append(
        f"> 自动生成 · {platform.system()} / Python {platform.python_version()} / "
        f"PyTorch {_torch_version()} · 运行目录 `{run.run_dir}`\n"
    )

    # ---------------- 1. 摘要 ---------------- #
    lines.append("## 1. 结果摘要\n")
    labeled = bool(m.get("labeled", True))
    if not labeled:
        lines.append(
            "> 测试段**没有提供标签**，因此不计算 Precision / Recall / F1 / AUC，只输出报警侧统计。\n"
        )
        lines.append("| 指标 | 数值 |")
        lines.append("| --- | ---: |")
        lines.append(f"| 测试段长度 | {m.get('test_points', 0):,} |")
        lines.append(f"| 阈值 | {_num(m.get('threshold'), 3)}（`{run.threshold_info.get('method', '-')}`） |")
        lines.append(f"| 报警点数 | {int(run.result.predictions.sum()) if run.result.predictions is not None else 0:,} |")
        lines.append(
            f"| 报警点占比 | {_pct(run.result.predictions.mean() if run.result.predictions is not None else float('nan'))} |"
        )
        lines.append(f"| 报警区间数 | {len(run.alerts)} |")
        lines.append("")
    else:
        lines.append("| 指标 | 数值 | 说明 |")
        lines.append("| --- | ---: | --- |")
        lines.append(f"| 点级 Precision | {_num(point.get('precision'))} | 报警点里真的是异常的比例 |")
        lines.append(f"| 点级 Recall | {_num(point.get('recall'))} | 异常点被检出的比例 |")
        lines.append(f"| 点级 F1 | **{_num(point.get('f1'))}** | 精确率与召回率的调和平均 |")
        if pa:
            lines.append(f"| Point-adjusted F1 | {_num(pa.get('f1'))} | 常用协议：命中异常段任一点即整段算命中（偏乐观） |")
        lines.append(f"| 区间级 F1 | {_num(rng.get('range_f1'))} | 以“异常事件”为单位统计，更贴近工单口径 |")
        lines.append(f"| AUC-ROC | {_num(m.get('auc_roc'))} | 排序质量（不依赖阈值） |")
        lines.append(f"| AUC-PR | {_num(m.get('auc_pr'))} | 不平衡数据下更敏感的排序指标 |")
        lines.append(f"| 阈值 | {_num(m.get('threshold'), 3)} | 策略：`{m.get('threshold_source', '-')}` |")
        lines.append(
            f"| 报警点占比 | {_pct(run.result.predictions.mean() if run.result.predictions is not None else float('nan'))} "
            "| 测试段中被判为异常的比例 |"
        )
        lines.append("")

    # ---------------- 2. 数据 ---------------- #
    lines.append("## 2. 数据概况\n")
    lines.append("| 分段 | 长度 | 通道 | 异常条数 | 异常点占比 | 用途 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
    lines.append(f"| train | {data['train']['length']:,} | {data['train']['channels']} | 0 | 0% | 自监督重构训练 |")
    lines.append(f"| calib | {data['calib']['length']:,} | {data['calib']['channels']} | 0 | 0% | 验证早停 + 误差校准 + 阈值 |")
    lines.append(
        f"| test | {test['length']:,} | {test['channels']} | {test['n_anomalies']} | {_pct(test['anomaly_ratio'])} | 评估 |"
    )
    lines.append("")
    if test.get("anomaly_types"):
        lines.append("测试段注入的异常类型分布：")
        lines.append("")
        lines.append("| 类型 | 条数 |")
        lines.append("| --- | ---: |")
        for k, v in sorted(test["anomaly_types"].items(), key=lambda kv: -kv[1]):
            lines.append(f"| {k} | {v} |")
        lines.append("")

    # ---------------- 3. 模型 ---------------- #
    lines.append("## 3. 模型结构\n")
    lines.append("```")
    lines.append(model["description"])
    lines.append("```\n")
    lines.append("| 超参 | 取值 |")
    lines.append("| --- | --- |")
    lines.append(f"| context_len (L) | {model['context_len']} |")
    lines.append(f"| patch_len (P) / stride (S) | {model['patch_len']} / {model['patch_stride']} |")
    lines.append(f"| patch 数 (N) | {model['n_patches']} |")
    lines.append(f"| d_model / heads / layers / d_ff | {model['d_model']} / {model['n_heads']} / {model['n_layers']} / {model['d_ff']} |")
    lines.append(f"| 可训练参数 | {model['n_parameters']:,} |")
    lines.append(f"| 通道独立 | {'是' if model['channel_independent'] else '否'} |")
    lines.append("")

    # ---------------- 4. 训练 ---------------- #
    lines.append("## 4. 训练过程\n")
    lines.append("| 项 | 值 |")
    lines.append("| --- | --- |")
    lines.append(f"| 设备 | {run.training.get('device', '-')} |")
    lines.append(f"| epochs（实跑/配置） | {run.training.get('epochs_run', '-')} / {cfg.train.epochs} |")
    lines.append(f"| 最优 epoch | {run.training.get('best_epoch', '-')} |")
    lines.append(f"| 最优 val MSE | {_num(run.training.get('best_val_loss', float('nan')), 6)} |")
    lines.append(f"| 训练耗时 | {run.training.get('train_seconds', 0):.1f}s |")
    if hist.val_loss:
        head = np.mean(hist.val_loss[: min(3, len(hist.val_loss))])
        tail = np.mean(hist.val_loss[-min(3, len(hist.val_loss)) :])
        lines.append(f"| 验证损失变化 | {_num(head, 5)} → {_num(tail, 5)} |")
    lines.append("")

    # ---------------- 5. 阈值与参考 ---------------- #
    lines.append("## 5. 阈值与参考上限\n")
    lines.append(f"* 阈值策略：`{run.threshold_info.get('method', '-')}`，阈值 = **{_num(run.threshold, 3)}**")
    for k, v in run.threshold_info.items():
        if k in {"threshold", "method"}:
            continue
        if isinstance(v, (int, float, str)):
            lines.append(f"  * {k} = {v}")
    lines.append("")
    if ref:
        ref_m = ref.get("metrics", {})
        lines.append(
            "若允许在测试集标签上直接搜 best-F1 阈值，可达到："
            f"F1 = **{_num(ref_m.get('point', {}).get('f1'))}**"
            f"（阈值 {_num(ref.get('threshold'), 3)}，报警点占比 "
            f"{_pct(ref_m.get('point', {}).get('tp', 0) / max(1, test['length']))}）。"
        )
        lines.append("")
        lines.append("> 该数字只作为“排序质量上限”的参考，真实无监督场景不能使用测试标签。")
        lines.append("")

    # ---------------- 6. 分类型召回 ---------------- #
    by_type = m.get("recall_by_type") or {}
    if by_type:
        lines.append("## 6. 分异常类型的检出情况\n")
        lines.append("| 异常类型 | 条数 | 平均点级召回 | |")
        lines.append("| --- | ---: | ---: | --- |")
        for k, v in sorted(by_type.items()):
            rec = v["mean_point_recall"]
            lines.append(f"| {k} | {v['n_ranges']} | {_pct(rec)} | `{_bar(rec)}` |")
        lines.append("")

    # ---------------- 7. 报警区间 ---------------- #
    lines.append("## 7. 报警区间（Top 10，按峰值分数）\n")
    if run.alerts:
        lines.append("| # | 开始 | 结束 | 时长 | 峰值分数 | 平均分数 | 是否命中真实异常 |")
        lines.append("| ---: | --- | --- | ---: | ---: | ---: | :---: |")
        alerts = sorted(run.alerts, key=lambda a: a.peak_score, reverse=True)[:10]
        truth = intervals or []
        for i, a in enumerate(alerts):
            hit = "-"
            if truth:
                matched = any(a.start < e and a.end > s for s, e in truth)
                hit = "✅" if matched else "❌"
            start_label = _fmt_time(run.result.timestamp, a.start) if run.result.timestamp is not None else a.start
            end_label = _fmt_time(run.result.timestamp, a.end - 1) if run.result.timestamp is not None else a.end - 1
            lines.append(
                f"| {i + 1} | {start_label} | {end_label} | {a.length} "
                f"| {_num(a.peak_score, 2)} | {_num(a.mean_score, 2)} | {hit} |"
            )
        lines.append("")
        lines.append(f"共 {len(run.alerts)} 个报警区间。")
        lines.append("")
    else:
        lines.append("没有产生报警区间（阈值过高或没有异常）。\n")

    # ---------------- 8. 产物 ---------------- #
    lines.append("## 8. 产物清单\n")
    lines.append("| 文件 | 内容 |")
    lines.append("| --- | --- |")
    names = {
        "report_md": "本报告",
        "overview": "总览：原始序列 + 逐通道分数热力图 + 聚合分数",
        "anomaly_cases": "异常样本逐条放大对比（最有解释力）",
        "score_distribution": "正常/异常点的分数分布与排序",
        "training_curves": "训练/验证损失、学习率、耗时",
        "embeddings": "patch embedding 的 PCA 投影",
        "predictions_csv": "逐点分数、报警标志、标签、逐通道分数",
        "scores_npz": "numpy 格式的分数矩阵（便于二次分析）",
        "checkpoint": "完整 checkpoint（含配置/归一化/校准/阈值）",
        "torchscript": "TorchScript 模型（部署用）",
    }
    for key, desc in names.items():
        if key in run.artifacts:
            lines.append(f"| `{run.artifacts[key]}` | {desc} |")
    lines.append("")

    # ---------------- 9. 说明 ---------------- #
    lines.append("## 9. 使用须知\n")
    lines.append("1. **阈值必须在干净数据上选**：本 demo 的 `calib` 段没有异常，用它的分数高分位做阈值；")
    lines.append("   上面 best-F1 的参考值只用于说明分数排序有多好。")
    lines.append("2. **point-adjust 协议偏乐观**：工业界常报 PA-F1，但一个点命中就整段算对，容易高估；")
    lines.append("   本报告同时给出点级 F1、区间级 F1 和 AUC，建议以后两者为主。")
    lines.append("3. **重叠滑窗做平均**会略微钝化极短的尖峰，但换来稳定的逐点分数；可用 `score.stride` 调整。")
    lines.append("4. **部署**时只依赖 `checkpoints/final.pt`（含归一化统计量与阈值），用 `AnomalyDetector` 即可复现。")
    lines.append("")
    return "\n".join(lines)


def build_console_summary(run: "RunResult") -> str:
    m = run.metrics
    rr = m.get("range", {})
    lines = ["", "=" * 72, " 检测结果摘要", "=" * 72]
    lines.append(f"  阈值            : {run.threshold:.4f}  ({run.threshold_info.get('method', '-')})")
    if m.get("labeled", True):
        p, r, f1 = m["point"]["precision"], m["point"]["recall"], m["point"]["f1"]
        pa = m.get("point_adjusted", {}).get("f1", float("nan"))
        lines += [
            f"  点级 P / R / F1 : {p:.4f} / {r:.4f} / {f1:.4f}",
            f"  Point-adjust F1 : {pa:.4f}",
            f"  区间 P / R / F1 : {rr.get('range_precision', float('nan')):.4f} / "
            f"{rr.get('range_recall', float('nan')):.4f} / {rr.get('range_f1', float('nan')):.4f}"
            f"  (命中 {rr.get('hit_ranges', 0)}/{rr.get('n_true_ranges', 0)})",
            f"  AUC-ROC / PR    : {m['auc_roc']:.4f} / {m['auc_pr']:.4f}",
        ]
    else:
        lines.append("  测试段无标签：只输出报警统计（不计算 P/R/F1 与 AUC）")
    lines.append(f"  报警区间数      : {len(run.alerts)}")
    if run.reference:
        rm = run.reference.get("metrics", {})
        lines.append(
            f"  [参考] 测试集 best-F1 上限 : {rm.get('point', {}).get('f1', float('nan')):.4f}"
            f"  (阈值 {run.reference['threshold']:.4f}，仅参考)"
        )
    lines.append(f"  产物目录        : {run.run_dir}")
    lines.append("=" * 72)
    return "\n".join(lines)


def _torch_version() -> str:
    try:
        import torch

        return torch.__version__
    except Exception:  # noqa: BLE001
        return "n/a"


__all__ = ["build_markdown_report", "build_console_summary"]
