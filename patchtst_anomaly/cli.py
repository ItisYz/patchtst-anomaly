"""命令行入口：demo / fit / predict / tune。

用法::

    python -m patchtst_anomaly demo                         # 合成数据一键跑通
    python -m patchtst_anomaly demo --epochs 10 --out runs/quick
    python -m patchtst_anomaly fit --train data/train.csv --test data/test.csv \
        --time-col ts --label-col is_anomaly --out runs/real
    python -m patchtst_anomaly predict --ckpt runs/demo/checkpoints/final.pt --csv data/new.csv
    python -m patchtst_anomaly tune --epochs 5               # 小网格搜索
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import Config, DataConfig, load_config, save_config
from .utils import save_json, set_seed


# --------------------------------------------------------------------------- #
# 参数解析
# --------------------------------------------------------------------------- #
def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=str, default=None, help="YAML/JSON 配置文件（可选）")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=None, help="batch size")
    parser.add_argument("--lr", type=float, default=None, help="学习率")
    parser.add_argument("--device", type=str, default=None, help="auto / cpu / cuda / mps")
    parser.add_argument("--out", type=str, default=None, help="输出根目录（默认 runs）")
    parser.add_argument("--run-name", type=str, default=None, help="本次运行的子目录名")
    parser.add_argument("--quiet", action="store_true", help="只输出最终摘要")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m patchtst_anomaly",
        description="PatchTST 自编码器 · 多变量时序异常检测 demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # demo
    p_demo = sub.add_parser("demo", help="合成数据一键端到端 demo")
    _add_common(p_demo)
    p_demo.add_argument("--quick", action="store_true", help="快速模式（更小的数据与模型）")
    p_demo.add_argument("--threshold", type=str, default=None, choices=["quantile", "pot", "best_f1", "none"])
    p_demo.add_argument("--quantile", type=float, default=None, help="quantile 阈值分位数")
    p_demo.add_argument("--save-embeddings", action=argparse.BooleanOptionalAction, default=None,
                        help="是否绘制 embedding PCA 图（默认跟随配置）")

    # fit
    p_fit = sub.add_parser("fit", help="真实数据（CSV/NPZ）训练 + 评估")
    _add_common(p_fit)
    p_fit.add_argument("--train", type=str, required=True, help="训练段 CSV/NPZ（应尽量干净）")
    p_fit.add_argument("--test", type=str, required=True, help="测试段 CSV/NPZ")
    p_fit.add_argument("--time-col", type=str, default=None)
    p_fit.add_argument("--value-cols", type=str, default=None, help="逗号分隔的数值列名")
    p_fit.add_argument("--label-col", type=str, default=None, help="测试段标签列（可选）")
    p_fit.add_argument("--threshold", type=str, default=None, choices=["quantile", "pot", "best_f1", "none"])
    p_fit.add_argument("--calib-ratio", type=float, default=None, help="训练段中划给校准集的比例")

    # predict
    p_pred = sub.add_parser("predict", help="用已有 checkpoint 对新数据打分")
    p_pred.add_argument("--ckpt", type=str, required=True, help="checkpoints/final.pt")
    p_pred.add_argument("--csv", type=str, required=True, help="待打分数据 CSV")
    p_pred.add_argument("--npz", type=str, default=None, help="或 .npz（键名 values）")
    p_pred.add_argument("--time-col", type=str, default=None)
    p_pred.add_argument("--value-cols", type=str, default=None)
    p_pred.add_argument("--label-col", type=str, default=None)
    p_pred.add_argument("--out", type=str, default="runs/predict")
    p_pred.add_argument("--threshold", type=float, default=None, help="覆盖 checkpoint 中的阈值")
    p_pred.add_argument("--device", type=str, default="auto")
    p_pred.add_argument("--quiet", action="store_true")

    # tune
    p_tune = sub.add_parser("tune", help="小网格搜索（默认搜索 patch_len / d_model / 通道聚合）")
    _add_common(p_tune)
    p_tune.add_argument("--trials", type=int, default=6, help="最多尝试的组合数")
    p_tune.add_argument("--quick", action="store_true")

    # web
    p_web = sub.add_parser("web", help="启动本地 Web Dashboard（浏览器里跑 demo）")
    p_web.add_argument("--host", type=str, default="127.0.0.1", help="监听地址（默认仅本机）")
    p_web.add_argument("--port", type=int, default=8765, help="端口（被占用时自动 +1）")
    p_web.add_argument("--runs-dir", type=str, default=None, help="运行结果目录（默认 ./runs）")
    p_web.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    return parser


def _load_cfg(args: argparse.Namespace) -> Config:
    overrides: Dict[str, Any] = {}
    if args.seed is not None:
        overrides["train.seed"] = args.seed
    if args.epochs is not None:
        overrides["train.epochs"] = args.epochs
        overrides["train.early_stopping_patience"] = max(4, min(args.epochs, 12))
    if args.batch_size is not None:
        overrides["train.batch_size"] = args.batch_size
    if args.lr is not None:
        overrides["train.lr"] = args.lr
    if args.device is not None:
        overrides["train.device"] = args.device
    if args.out is not None:
        overrides["output.out_dir"] = args.out
    if args.run_name is not None:
        overrides["output.run_name"] = args.run_name
    cfg = load_config(args.config, overrides)

    if getattr(args, "quick", False):
        cfg.data.length_train = 4320
        cfg.data.length_val = 1440
        cfg.data.length_test = 7200
        cfg.data.n_channels = 5
        cfg.model.d_model = 64
        cfg.model.d_ff = 128
        cfg.model.n_layers = 2
        cfg.model.n_heads = 4
        cfg.model.patch_len = 16
        cfg.model.patch_stride = 8
        cfg.data.context_len = 192
        cfg.train.epochs = args.epochs or 8
        cfg.score.stride = 32
    cfg.validate()
    return cfg


# --------------------------------------------------------------------------- #
# 子命令
# --------------------------------------------------------------------------- #
def cmd_demo(args: argparse.Namespace) -> int:
    from .pipeline import run_demo

    cfg = _load_cfg(args)
    if args.threshold is not None:
        cfg.score.threshold_method = args.threshold
    if args.quantile is not None:
        cfg.score.threshold_quantile = args.quantile
    if args.save_embeddings is not None:
        cfg.output.save_embeddings = bool(args.save_embeddings)
    run = run_demo(cfg, verbose=not args.quiet)
    print(f"\n报告: {run.artifacts.get('report_md')}")
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    from .data import bundle_from_csv, load_npz_series
    from .pipeline import run_fit

    cfg = _load_cfg(args)
    if args.threshold is not None:
        cfg.score.threshold_method = args.threshold
    if args.calib_ratio is not None:
        cfg.data.calib_ratio = args.calib_ratio

    value_cols = [c.strip() for c in args.value_cols.split(",")] if args.value_cols else None

    def _load(path: str, label: bool) -> Any:
        if path.lower().endswith(".npz"):
            return load_npz_series(path)
        return bundle_from_csv(
            path,
            name=Path(path).stem,
            time_col=args.time_col,
            value_cols=value_cols,
            label_col=args.label_col if label else None,
        )

    train_b = _load(args.train, label=False)
    test_b = _load(args.test, label=True)
    run = run_fit(
        train_b.values,
        test_b.values,
        cfg=cfg,
        test_labels=test_b.labels if args.label_col else None,
        test_index=test_b.index,
        verbose=not args.quiet,
    )
    print(f"\n报告: {run.artifacts.get('report_md')}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    from .data import bundle_from_csv, load_npz_series
    from .inference import AnomalyDetector, extract_alerts

    det = AnomalyDetector.from_checkpoint(args.ckpt, device=args.device)
    if args.threshold is not None:
        det.threshold = float(args.threshold)
        det.threshold_info = {"threshold": float(args.threshold), "method": "manual"}

    value_cols = [c.strip() for c in args.value_cols.split(",")] if args.value_cols else None
    if args.csv.lower().endswith(".npz"):
        bundle = load_npz_series(args.csv)
    else:
        bundle = bundle_from_csv(
            args.csv, time_col=args.time_col, value_cols=value_cols, label_col=args.label_col
        )
    result = det.score(bundle.values, timestamps=bundle.index)
    out_dir = Path(args.out)
    paths = det.export(result, out_dir, prefix="predictions")
    payload = {
        "summary": result.summary(),
        "threshold": det.threshold,
        "threshold_info": det.threshold_info,
        "alerts": [a.to_dict() for a in extract_alerts(result.scores, result.predictions)]
        if result.predictions is not None
        else [],
        "paths": paths,
    }
    save_json(out_dir / "summary.json", payload)
    if not args.quiet:
        print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
        print(f"\n报警区间数: {len(payload['alerts'])}")
    print(f"输出: {paths['csv']}")
    return 0


def cmd_tune(args: argparse.Namespace) -> int:
    from .pipeline import run_demo

    cfg = _load_cfg(args)
    if args.quick:
        cfg.train.epochs = min(cfg.train.epochs, 6)
    grid: List[Dict[str, Any]] = [
        {"model.patch_len": 24, "model.patch_stride": 12, "model.d_model": 128, "score.aggregation": "max"},
        {"model.patch_len": 16, "model.patch_stride": 8, "model.d_model": 128, "score.aggregation": "max"},
        {"model.patch_len": 32, "model.patch_stride": 16, "model.d_model": 128, "score.aggregation": "max"},
        {"model.patch_len": 24, "model.patch_stride": 12, "model.d_model": 64, "score.aggregation": "max"},
        {"model.patch_len": 24, "model.patch_stride": 12, "model.d_model": 128, "score.aggregation": "topk"},
        {"model.patch_len": 24, "model.patch_stride": 12, "model.d_model": 128, "score.aggregation": "mean"},
    ][: max(1, args.trials)]

    rows: List[Dict[str, Any]] = []
    for i, overrides in enumerate(grid):
        from .config import from_dict

        payload = cfg.to_dict()
        for key, value in overrides.items():
            parts = key.split(".")
            node = payload
            for p in parts[:-1]:
                node = node[p]
            node[parts[-1]] = value
        trial_cfg = from_dict(payload)
        trial_cfg.output.run_name = f"{cfg.output.run_name}/trial_{i:02d}"
        trial_cfg.output.save_plots = False
        trial_cfg.output.export_torchscript = False
        trial_cfg.output.save_embeddings = False
        trial_cfg.train.epochs = max(3, min(trial_cfg.train.epochs, 12))
        print(f"\n===== trial {i + 1}/{len(grid)}: {overrides} =====")
        run = run_demo(trial_cfg, verbose=True)
        rows.append(
            {
                "trial": i,
                "overrides": overrides,
                "f1": run.metrics["point"]["f1"],
                "pa_f1": run.metrics.get("point_adjusted", {}).get("f1"),
                "auc_roc": run.metrics["auc_roc"],
                "auc_pr": run.metrics["auc_pr"],
                "range_f1": run.metrics["range"]["range_f1"],
                "threshold": run.threshold,
                "run_dir": str(run.run_dir),
            }
        )
        save_json(Path(cfg.output.out_dir) / "tune_results.json", rows)

    rows.sort(key=lambda r: (r["f1"], r["auc_pr"]), reverse=True)
    print("\n===== 排序（按点级 F1）=====")
    for r in rows:
        print(
            f"  trial {r['trial']:02d}  F1={r['f1']:.4f}  PA-F1={r['pa_f1']:.4f}  "
            f"AUC-PR={r['auc_pr']:.4f}  {r['overrides']}"
        )
    print(f"\n结果已保存: {Path(cfg.output.out_dir) / 'tune_results.json'}")
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    from .web import serve

    runs_dir = Path(args.runs_dir) if args.runs_dir else None
    return serve(args.host, args.port, not args.no_browser, runs_dir)


# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    # Windows 控制台默认 GBK，中文输出容易炸；尽力切到 UTF-8
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    parser = _build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "demo": cmd_demo,
        "fit": cmd_fit,
        "predict": cmd_predict,
        "tune": cmd_tune,
        "web": cmd_web,
    }
    try:
        return handlers[args.command](args)
    except KeyboardInterrupt:
        print("\n已中断", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
