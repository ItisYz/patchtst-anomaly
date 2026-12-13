"""生成示例 CSV（便于验证 fit / predict 子命令）。

* data/train.csv：干净训练段（含时间列）
* data/test.csv：测试段，带 is_anomaly 标签列

    python scripts/make_example_csv.py
    python -m patchtst_anomaly fit --train data/train.csv --test data/test.csv \
        --time-col timestamp --label-col is_anomaly --out runs/csv_demo
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from patchtst_anomaly.config import DataConfig  # noqa: E402
from patchtst_anomaly.data import build_synthetic_datasets  # noqa: E402


def main() -> int:
    out_dir = ROOT / "data"
    out_dir.mkdir(exist_ok=True)
    cfg = DataConfig(n_channels=4, length_train=5760, length_val=1440, length_test=7200)
    bundles = build_synthetic_datasets(cfg, seed=2024)

    train = bundles["train"]
    train_df = pd.DataFrame(train.values, columns=[f"sensor_{i}" for i in range(train.n_channels)])
    train_df.insert(0, "timestamp", train.index)
    train_path = out_dir / "train.csv"
    train_df.to_csv(train_path, index=False)

    test = bundles["test"]
    test_df = pd.DataFrame(test.values, columns=[f"sensor_{i}" for i in range(test.n_channels)])
    test_df.insert(0, "timestamp", test.index)
    test_df["is_anomaly"] = test.labels
    test_path = out_dir / "test.csv"
    test_df.to_csv(test_path, index=False)

    print(f"训练段: {train_path}  {train_df.shape}")
    print(f"测试段: {test_path}  {test_df.shape}  (异常点 {int(test.labels.sum())})")
    print(
        "\n下一步:\n"
        f"  python -m patchtst_anomaly fit --train {train_path} --test {test_path} "
        "--time-col timestamp --label-col is_anomaly --out runs/csv_demo"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
