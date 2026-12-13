"""一条命令自检整个 demo 是否能跑起来（首次运行建议先跑它）。

    python scripts/smoke_test.py            # 完整流程，约 1~2 分钟（CPU）
    python scripts/smoke_test.py --quick    # 只做数据/指标/模型前向，不训练

输出：
  1. 环境检查（torch / 版本 / 设备）
  2. 数据生成 + 指标单元冒烟
  3. 模型前向形状
  4. 小规模端到端训练（--quick 时跳过）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="只做前向，不训练")
    args = parser.parse_args()

    section("1. 环境")
    try:
        import torch
    except ImportError:
        print("✗ 没有安装 torch：pip install -r requirements.txt")
        return 1
    print(f"torch {torch.__version__} | cuda available = {torch.cuda.is_available()}")
    for pkg in ["numpy", "pandas", "matplotlib"]:
        try:
            mod = __import__(pkg)
            print(f"{pkg} {getattr(mod, '__version__', '?')}")
        except ImportError:
            print(f"✗ 缺少 {pkg}")
            return 1

    section("2. 数据 + 指标")
    from patchtst_anomaly.config import Config
    from patchtst_anomaly.data import build_synthetic_datasets
    from patchtst_anomaly.metrics import evaluate

    cfg = Config()
    bundles = build_synthetic_datasets(cfg.data, seed=1)
    test = bundles["test"]
    print(f"train {bundles['train'].values.shape}, test {test.values.shape}, anomalies {len(test.anomalies)}")
    perfect = evaluate(test.labels, test.labels.astype(float), threshold=0.5)
    assert perfect["point"]["f1"] == 1.0
    print(f"指标自检 OK (perfect F1 = {perfect['point']['f1']:.3f})")

    section("3. 模型前向")
    from patchtst_anomaly.model import PatchTSTAutoencoder

    model = PatchTSTAutoencoder(cfg.model, context_len=cfg.data.context_len)
    x = torch.randn(2, cfg.data.n_channels, cfg.data.context_len)
    out = model(x)
    assert out.reconstruction.shape == x.shape
    print(f"{model.describe()}")
    print(f"input {tuple(x.shape)} -> output {tuple(out.reconstruction.shape)} ✓")

    if args.quick:
        print("\n[quick] 跳过训练。")
        return 0

    section("4. 端到端训练（小配置）")
    from patchtst_anomaly.pipeline import run_demo

    tiny = cfg.copy()
    tiny.data.n_channels = 3
    tiny.data.length_train = 768
    tiny.data.length_val = 256
    tiny.data.length_test = 900
    tiny.data.context_len = 96
    tiny.data.min_anomalies = 4
    tiny.data.max_anomalies = 4
    tiny.model.patch_len = 16
    tiny.model.patch_stride = 8
    tiny.model.d_model = 32
    tiny.model.n_heads = 4
    tiny.model.n_layers = 2
    tiny.model.d_ff = 64
    tiny.train.epochs = 2
    tiny.train.batch_size = 16
    tiny.score.stride = 48
    tiny.score.smooth_window = 1
    tiny.output.out_dir = str(ROOT / "runs")
    tiny.output.run_name = "smoke"
    tiny.output.export_torchscript = False
    tiny.output.save_embeddings = False
    run = run_demo(tiny, verbose=True)

    assert (Path(run.run_dir) / "report.md").exists()
    assert (Path(run.run_dir) / "plots" / "overview.png").exists()
    assert np.isfinite(run.metrics["auc_roc"])
    print(f"\n✓ 全部通过。打开 {Path(run.run_dir) / 'report.md'} 查看结果。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
