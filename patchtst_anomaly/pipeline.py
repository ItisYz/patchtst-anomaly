"""端到端流水线：数据 -> 模型 -> 训练 -> 校准 -> 打分 -> 阈值 -> 评估 -> 图表 -> 报告。

对外入口：

* ``run_demo(cfg)``：合成数据一键 demo（无标签训练 + 干净校准 + 注入异常测试）；
* ``run_fit(train_values, test_values, cfg)``：真实数据训练 + 评估，可选标签；
* ``run_from_csv(...)``：从两个 CSV 跑完整流程。

所有产物落在 ``<out_dir>/<run_name>/`` 下，便于复盘。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config, ScoreConfig, save_config
from .data import (
    TimeSeriesBundle,
    build_synthetic_datasets,
    bundle_from_csv,
    labels_to_intervals,
    sanitize_series,
)
from .dataset import NormalizationManager, WindowDataset, prepare_bundles
from .inference import Alert, AnomalyDetector, extract_alerts
from .metrics import evaluate, evaluate_unlabeled, flatten_metrics
from .model import PatchTSTAutoencoder
from .report import build_console_summary, build_markdown_report
from .scoring import AnomalyScorer, ScoreResult, select_threshold
from .trainer import build_model_from_config, export_torchscript, save_checkpoint, train
from .utils import History, Timer, save_json, set_seed
from .viz import (
    configure_matplotlib,
    plot_anomaly_cases,
    plot_embeddings,
    plot_overview,
    plot_score_distribution,
    plot_training_curves,
)


# --------------------------------------------------------------------------- #
# 结果容器
# --------------------------------------------------------------------------- #
@dataclass
class RunResult:
    cfg: Config
    run_dir: Path
    data_stats: Dict[str, Any]
    model_info: Dict[str, Any]
    training: Dict[str, Any]
    history: History
    result: ScoreResult
    threshold: float
    threshold_info: Dict[str, Any]
    metrics: Dict[str, Any]
    reference: Optional[Dict[str, Any]] = None
    alerts: List[Alert] = field(default_factory=list)
    artifacts: Dict[str, str] = field(default_factory=dict)
    elapsed_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_dir": str(self.run_dir),
            "data": self.data_stats,
            "model": self.model_info,
            "training": self.training,
            "threshold": self.threshold_info,
            "metrics": self.metrics,
            "reference": self.reference,
            "alerts": [a.to_dict() for a in self.alerts],
            "score_summary": self.result.summary(),
            "artifacts": self.artifacts,
            "elapsed_s": float(self.elapsed_s),
        }


# --------------------------------------------------------------------------- #
# 辅助
# --------------------------------------------------------------------------- #
def _prepare_run_dir(cfg: Config) -> Path:
    run_dir = Path(cfg.output.out_dir) / cfg.output.run_name
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    # 永远写一份 JSON；有 PyYAML 时再写一份更易读的 YAML（缺库不应阻塞主流程）
    save_config(cfg, run_dir / "config.json")
    try:
        save_config(cfg, run_dir / "config.yaml")
    except ImportError:
        print("[warn] 未安装 PyYAML，本次只保存 config.json")
    return run_dir


def _bundle_stats(name: str, bundle: TimeSeriesBundle) -> Dict[str, Any]:
    type_counts: Dict[str, int] = {}
    for a in bundle.anomalies:
        type_counts[a.type] = type_counts.get(a.type, 0) + 1
    return {
        "name": name,
        "length": int(bundle.length),
        "channels": int(bundle.n_channels),
        "start": str(bundle.index[0]),
        "end": str(bundle.index[-1]),
        "n_anomalies": len(bundle.anomalies),
        "anomaly_points": int(bundle.labels.sum()),
        "anomaly_ratio": float(bundle.labels.mean()),
        "anomaly_types": type_counts,
        "channel_names": bundle.channel_names(),
        "value_mean": [float(x) for x in bundle.values.mean(axis=0)],
        "value_std": [float(x) for x in bundle.values.std(axis=0)],
    }


def _collect_embeddings(
    model: PatchTSTAutoencoder,
    bundle: TimeSeriesBundle,
    normalizer: NormalizationManager,
    cfg: Config,
    device: str,
    max_windows: int = 600,
    batch_size: int = 128,
) -> Optional[Tuple[np.ndarray, np.ndarray, List[str]]]:
    """抽取测试段窗口的 patch embedding（时间维均值池化），用于 PCA 可视化。"""
    values = normalizer.transform(bundle.values)
    length = cfg.data.context_len
    stride = max(cfg.score.stride, int(np.ceil(max(1, bundle.length - length + 1) / max_windows)))
    ds = WindowDataset(values, length, stride=stride)
    if len(ds) == 0:
        return None
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    embeddings: List[np.ndarray] = []
    ranges = [(a.start, a.end, a.type) for a in bundle.anomalies]

    model.eval()
    with torch.no_grad():
        for batch in loader:
            out = model(batch.to(device), return_embeddings=True)
            emb = out.embeddings.mean(dim=2)  # (B, C, d)
            embeddings.append(emb.detach().float().cpu().numpy())
    if not embeddings:
        return None
    emb_arr = np.concatenate(embeddings, axis=0)
    window_labels: List[int] = []
    window_types: List[str] = []
    for start in ds.starts:
        end = start + length
        hit = [t for s, e, t in ranges if s < end and e > start]
        window_labels.append(1 if hit else 0)
        window_types.append(hit[0] if hit else "normal")
    flat = emb_arr.reshape(-1, emb_arr.shape[-1])
    labels = np.repeat(np.asarray(window_labels, dtype=np.int8), emb_arr.shape[1])
    types = np.repeat(np.asarray(window_types, dtype=object), emb_arr.shape[1])
    return flat, labels, [str(t) for t in types]


def _plot_all(
    bundle: TimeSeriesBundle,
    result: ScoreResult,
    history: History,
    run_dir: Path,
    cfg: Config,
    cjk: bool,
    embeddings: Optional[Tuple[np.ndarray, np.ndarray, List[str]]],
) -> Dict[str, str]:
    plots: Dict[str, str] = {}
    plots["training_curves"] = plot_training_curves(
        history.to_dict(), run_dir / "plots" / "training_curves.png", cjk=cjk
    )
    plots["overview"] = plot_overview(
        bundle, result, result.threshold or float("inf"), run_dir / "plots" / "overview.png", cjk=cjk
    )
    plots["score_distribution"] = plot_score_distribution(
        bundle, result, run_dir / "plots" / "score_distribution.png", cjk=cjk
    )
    if bundle.anomalies:
        try:
            plots["anomaly_cases"] = plot_anomaly_cases(
                bundle, result, run_dir / "plots" / "anomaly_cases.png", cjk=cjk
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[viz] anomaly_cases 绘制失败: {exc}")
    if embeddings is not None and cfg.output.save_embeddings:
        try:
            plots["embeddings"] = plot_embeddings(
                embeddings[0], embeddings[1], embeddings[2], run_dir / "plots" / "embeddings_pca.png", cjk=cjk
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[viz] embeddings 绘制失败: {exc}")
    return plots


def _save_outputs(result: ScoreResult, bundle: TimeSeriesBundle, run_dir: Path, cfg: Config) -> Dict[str, str]:
    """保存逐点打分 CSV / NPZ。"""
    paths: Dict[str, str] = {}
    if not cfg.output.save_predictions:
        return paths
    import pandas as pd

    pred = result.predictions if result.predictions is not None else np.zeros(result.length, dtype=np.int8)
    df = pd.DataFrame(
        {
            "time": bundle.index.astype(str),
            "score": result.scores,
            "prediction": pred,
            "label": bundle.labels,
        }
    )
    for ch in range(bundle.n_channels):
        df[f"channel_score_ch{ch}"] = result.channel_scores[:, ch]
    csv_path = run_dir / "predictions.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    paths["predictions_csv"] = str(csv_path)

    npz_path = run_dir / "scores.npz"
    np.savez_compressed(
        npz_path,
        scores=result.scores,
        channel_scores=result.channel_scores,
        predictions=pred,
        labels=bundle.labels,
    )
    paths["scores_npz"] = str(npz_path)
    return paths


def _with_method(cfg: ScoreConfig, method: str) -> ScoreConfig:
    payload = dict(cfg.__dict__)
    payload["threshold_method"] = method
    return ScoreConfig(**payload)


def _threshold_note(cfg: Config, method: str) -> str:
    if method == "quantile":
        return (
            f"分位数阈值 q={cfg.score.threshold_quantile}：假设校准集干净，"
            f"按正常分数的高分位切阈值，误报率约 {(1 - cfg.score.threshold_quantile) * 100:.2f}%。"
        )
    if method == "pot":
        return (
            f"POT 极值阈值：对尾部拟合 GPD，目标误报率 risk={cfg.score.pot_risk}，"
            f"起始分位 q={cfg.score.pot_quantile}。"
        )
    if method == "best_f1":
        return "best-F1 阈值：需要标签，仅用于有监督调参 / 上限参考。"
    return "未启用阈值判定。"


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _run(
    cfg: Config,
    bundles: Dict[str, TimeSeriesBundle],
    *,
    verbose: bool = True,
) -> RunResult:
    cfg.validate()
    t_start = time.perf_counter()
    set_seed(cfg.train.seed)
    run_dir = _prepare_run_dir(cfg)
    font = configure_matplotlib(dpi=cfg.output.dpi)
    cjk = bool(font["cjk"])

    train_b, calib_b, test_b = bundles["train"], bundles["calib"], bundles["test"]
    data_stats = {
        "train": _bundle_stats("train", train_b),
        "calib": _bundle_stats("calib", calib_b),
        "test": _bundle_stats("test", test_b),
        "context_len": cfg.data.context_len,
        "n_patches": cfg.n_patches,
        "font": font,
    }
    if verbose:
        print(
            f"[data] train={train_b.length}x{train_b.n_channels} calib={calib_b.length} "
            f"test={test_b.length} anomalies={len(test_b.anomalies)} "
            f"({data_stats['test']['anomaly_ratio'] * 100:.2f}% points)"
        )

    prepared = prepare_bundles(
        train_b,
        calib_b,
        test_b,
        context_len=cfg.data.context_len,
        train_stride=1,
        calib_stride=max(1, cfg.score.stride // 2),
    )
    train_loader = prepared.train_loader(cfg.train.batch_size, cfg.train.num_workers)
    val_loader = prepared.calib_loader(cfg.train.batch_size, cfg.train.num_workers)

    model = build_model_from_config(cfg)
    model_info = {
        "n_parameters": model.num_parameters(),
        "n_patches": model.n_patches,
        "patch_len": cfg.model.patch_len,
        "patch_stride": cfg.model.patch_stride,
        "d_model": cfg.model.d_model,
        "n_heads": cfg.model.n_heads,
        "n_layers": cfg.model.n_layers,
        "d_ff": cfg.model.d_ff,
        "dropout": cfg.model.dropout,
        "context_len": cfg.data.context_len,
        "channel_independent": cfg.model.channel_independent,
        "description": model.describe(),
    }
    if verbose:
        print(f"[model] {model.describe()}")

    # ---------------- 1) 训练 ---------------- #
    with Timer() as t_train:
        state = train(
            model,
            train_loader,
            val_loader,
            cfg,
            checkpoint_path=run_dir / "checkpoints" / "best.pt",
            normalizer=prepared.normalizer,
            channels=prepared.channels,
            verbose=verbose,
        )
    training = state.to_dict()
    training["wall_seconds"] = t_train.elapsed
    if verbose:
        print(f"[train] {t_train.elapsed:.1f}s, best epoch {state.best_epoch}, val_mse {state.best_val_loss:.5f}")

    # ---------------- 2) 校准 + 打分 ---------------- #
    detector = AnomalyDetector(
        model=model,
        normalizer=prepared.normalizer,
        scorer=AnomalyScorer(cfg.score),
        cfg=cfg,
        device=state.device,
        batch_size=max(64, cfg.train.batch_size * 2),
    )
    with Timer() as t_calib:
        if verbose:
            print(f"[score] calibrating on clean data ({calib_b.length} pts) ...")
        detector.calibrate(calib_b.values)
        calib_scores = detector.score(calib_b.values).scores

    with Timer() as t_test:
        if verbose:
            print(f"[score] scoring test series ({test_b.length} pts) ...")
        result = detector.score(test_b.values, timestamps=test_b.index)
    if verbose:
        print(f"[score] calib={t_calib.elapsed:.2f}s test={t_test.elapsed:.2f}s")

    # ---------------- 3) 阈值 ---------------- #
    method = cfg.score.threshold_method
    labels_for_threshold = None
    threshold_scores = calib_scores
    if method == "best_f1":
        if cfg.score.threshold_source == "test":
            # 显式要求“有监督调参”时才使用测试标签；报告里会标注这不是无监督场景
            threshold_scores = result.scores
            labels_for_threshold = test_b.labels
            print("[threshold] threshold_source=test：使用测试集标签搜 best-F1（仅用于有监督对照）")
        else:
            # 干净校准集没有正样本：自动回退到分位数阈值，避免“无监督却用标签”的悖论
            print("[threshold] best_f1 需要标签，而校准集是干净数据；自动回退到 quantile 阈值")
            cfg = cfg.copy()
            cfg.score.threshold_method = "quantile"
            method = "quantile"
    threshold_res = select_threshold(threshold_scores, cfg.score, labels=labels_for_threshold)
    result.with_threshold(threshold_res.threshold)
    detector.threshold = threshold_res.threshold
    detector.threshold_info = threshold_res.to_dict()
    if verbose:
        print(
            f"[threshold] {threshold_res.method}: {threshold_res.threshold:.3f} "
            f"(alerts={int(result.predictions.sum())})"
        )

    # 参考上限：直接在测试标签上搜 best-F1（只用于说明排序质量）
    reference: Optional[Dict[str, Any]] = None
    if test_b.labels.sum() > 0 and method != "best_f1":
        ref_res = select_threshold(result.scores, _with_method(cfg.score, "best_f1"), labels=test_b.labels)
        ref_metrics = evaluate(
            test_b.labels,
            result.scores,
            threshold=float(ref_res.threshold),
            point_adjust_enabled=cfg.score.point_adjust,
            range_coverage=cfg.score.range_coverage,
            range_tolerance=cfg.score.range_tolerance,
            anomalies=test_b.anomalies,
        )
        reference = {
            "threshold": float(ref_res.threshold),
            "method": "best_f1(on test labels)",
            "meta": ref_res.meta,
            "metrics": ref_metrics,
            "note": "在测试集标签上直接搜阈值，仅作为上限参考，不能用于真实无监督场景",
        }

    # ---------------- 4) 评估 ---------------- #
    has_labels = bool(test_b.labels.sum() > 0)
    if has_labels:
        metrics = evaluate(
            test_b.labels,
            result.scores,
            threshold=threshold_res.threshold,
            point_adjust_enabled=cfg.score.point_adjust,
            range_coverage=cfg.score.range_coverage,
            range_tolerance=cfg.score.range_tolerance,
            anomalies=test_b.anomalies,
        )
    else:
        if verbose:
            print("[eval] 测试段没有标签：跳过 P/R/F1 与 AUC，只输出报警统计")
        metrics = evaluate_unlabeled(result.scores, threshold_res.threshold)
    metrics["labeled"] = has_labels
    metrics["threshold_source"] = cfg.score.threshold_source
    metrics["score_seconds"] = t_test.elapsed
    metrics["calibration_seconds"] = t_calib.elapsed
    metrics["test_points"] = int(test_b.length)
    metrics["n_channels"] = int(test_b.n_channels)
    metrics["context_len"] = int(cfg.data.context_len)
    metrics["n_patches"] = int(cfg.n_patches)

    alerts = extract_alerts(result.scores, result.predictions) if result.predictions is not None else []

    # ---------------- 5) 图表与产物 ---------------- #
    embeddings = _collect_embeddings(model, test_b, prepared.normalizer, cfg, state.device)
    plots = _plot_all(test_b, result, state.history, run_dir, cfg, cjk, embeddings) if cfg.output.save_plots else {}
    artifacts = _save_outputs(result, test_b, run_dir, cfg)
    artifacts.update(plots)

    final_ckpt = run_dir / "checkpoints" / "final.pt"
    save_checkpoint(
        final_ckpt,
        model,
        cfg,
        normalizer=prepared.normalizer,
        channels=prepared.channels,
        context_len=cfg.data.context_len,
        training=training,
        calibration={"calibration": detector.scorer.calibration.to_dict()},
        threshold=threshold_res.to_dict(),
        metrics=metrics,
        extra={"n_patches": model.n_patches, "n_parameters": model.num_parameters()},
    )
    artifacts["checkpoint"] = str(final_ckpt)
    if cfg.output.export_torchscript:
        ts_path = export_torchscript(model, run_dir / "checkpoints" / "model_scripted.pt", cfg.data.context_len)
        if ts_path:
            artifacts["torchscript"] = ts_path

    elapsed = time.perf_counter() - t_start
    run = RunResult(
        cfg=cfg,
        run_dir=run_dir,
        data_stats=data_stats,
        model_info=model_info,
        training=training,
        history=state.history,
        result=result,
        threshold=float(threshold_res.threshold),
        threshold_info=threshold_res.to_dict(),
        metrics=metrics,
        reference=reference,
        alerts=alerts,
        artifacts=artifacts,
        elapsed_s=elapsed,
    )

    # ---------------- 6) 落盘 JSON / Markdown ---------------- #
    save_json(run_dir / "summary.json", {**run.to_dict(), "threshold_note": _threshold_note(cfg, method)})
    save_json(run_dir / "metrics.json", metrics)
    save_json(run_dir / "alerts.json", [a.to_dict() for a in alerts])
    save_json(
        run_dir / "analysis.json",
        {
            "metrics_flat": flatten_metrics(metrics),
            "reference": reference,
            "threshold": threshold_res.to_dict(),
            "data": data_stats,
            "model": model_info,
            "training": {k: v for k, v in training.items() if k != "history"},
        },
    )
    report_path = run_dir / "report.md"
    intervals = [(a.start, a.end) for a in test_b.anomalies]
    report_path.write_text(build_markdown_report(run, intervals=intervals), encoding="utf-8")
    artifacts["report_md"] = str(report_path)
    save_json(run_dir / "summary.json", {**run.to_dict(), "threshold_note": _threshold_note(cfg, method)})

    if verbose:
        print(build_console_summary(run))
        print(f"\n[done] {elapsed:.1f}s -> {run_dir}")
    return run


# --------------------------------------------------------------------------- #
# 公开入口
# --------------------------------------------------------------------------- #
def run_demo(cfg: Optional[Config] = None, verbose: bool = True) -> RunResult:
    """合成数据一键 demo。"""
    cfg = cfg or Config()
    set_seed(cfg.train.seed)
    bundles = build_synthetic_datasets(cfg.data, seed=cfg.train.seed)
    return _run(cfg, bundles, verbose=verbose)


def run_fit(
    train_values: np.ndarray,
    test_values: np.ndarray,
    cfg: Optional[Config] = None,
    *,
    test_labels: Optional[np.ndarray] = None,
    test_index: Optional[Any] = None,
    verbose: bool = True,
) -> RunResult:
    """真实数据训练 + 评估。

    训练段按 ``calib_ratio`` 切成 ``train``（前段，自监督训练）与 ``calib``（后段，
    验证早停 + 误差校准 + 阈值选择）；测试段独立。
    """
    import pandas as pd

    from .data import Anomaly

    cfg = cfg or Config()
    train_values = sanitize_series(np.asarray(train_values))
    test_values = sanitize_series(np.asarray(test_values))
    if test_values.shape[1] != train_values.shape[1]:
        raise ValueError(
            f"训练段通道数 {train_values.shape[1]} 与测试段 {test_values.shape[1]} 不一致"
        )
    t_train = train_values.shape[0]
    split = int(round(t_train * (1.0 - cfg.data.calib_ratio)))
    split = max(cfg.data.context_len, min(split, t_train - cfg.data.context_len))
    if split <= 0 or t_train - split < cfg.data.context_len:
        raise ValueError(
            f"训练段太短：T={t_train}, context_len={cfg.data.context_len}, calib_ratio={cfg.data.calib_ratio}"
        )

    def _make(values: np.ndarray, labels: Optional[np.ndarray], name: str, index: Any = None) -> TimeSeriesBundle:
        n = values.shape[0]
        y = np.zeros(n, dtype=np.int8) if labels is None else np.asarray(labels, dtype=np.int8).ravel()
        if y.shape[0] != n:
            raise ValueError(f"{name} 标签长度 {y.shape[0]} 与数据长度 {n} 不一致")
        intervals = labels_to_intervals(y)
        anomalies = [
            Anomaly(id=i, start=s, end=e, type="labeled", channels=list(range(values.shape[1])))
            for i, (s, e) in enumerate(intervals)
        ]
        masks = np.repeat(y[:, None], values.shape[1], axis=1).astype(np.int8)
        if index is None:
            index = pd.date_range("1970-01-01", periods=n, freq="min")
        return TimeSeriesBundle(
            index=pd.DatetimeIndex(index),
            values=values,
            labels=y,
            channel_masks=masks,
            anomalies=anomalies,
            name=name,
        )

    train_b = _make(train_values[:split], None, "train")
    calib_b = _make(train_values[split:], None, "calib")
    test_b = _make(test_values, test_labels, "test", index=test_index)
    return _run(cfg, {"train": train_b, "calib": calib_b, "test": test_b}, verbose=verbose)


def run_from_csv(
    train_csv: str,
    test_csv: str,
    cfg: Optional[Config] = None,
    *,
    time_col: Optional[str] = None,
    value_cols: Optional[List[str]] = None,
    label_col: Optional[str] = None,
    verbose: bool = True,
) -> RunResult:
    """从两个 CSV（干净训练段 / 待评估测试段）跑完整流程。"""
    train_b = bundle_from_csv(train_csv, name="train", time_col=time_col, value_cols=value_cols)
    test_b = bundle_from_csv(
        test_csv, name="test", time_col=time_col, value_cols=value_cols, label_col=label_col
    )
    return run_fit(
        train_b.values,
        test_b.values,
        cfg=cfg,
        test_labels=test_b.labels if label_col else None,
        test_index=test_b.index,
        verbose=verbose,
    )


__all__ = ["RunResult", "run_demo", "run_fit", "run_from_csv"]
