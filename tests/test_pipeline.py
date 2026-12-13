"""端到端集成测试（需要 torch + matplotlib）：训练几轮，检查产物与推理 API。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from patchtst_anomaly.config import Config  # noqa: E402
from patchtst_anomaly.inference import AnomalyDetector, extract_alerts  # noqa: E402
from patchtst_anomaly.pipeline import run_demo  # noqa: E402


def _tiny_cfg(tmp_path: Path) -> Config:
    cfg = Config()
    cfg.data.n_channels = 3
    cfg.data.length_train = 768
    cfg.data.length_val = 256
    cfg.data.length_test = 900
    cfg.data.context_len = 96
    cfg.data.min_anomalies = 4
    cfg.data.max_anomalies = 5
    cfg.model.patch_len = 16
    cfg.model.patch_stride = 8
    cfg.model.d_model = 32
    cfg.model.n_heads = 4
    cfg.model.n_layers = 2
    cfg.model.d_ff = 64
    cfg.train.epochs = 2
    cfg.train.batch_size = 16
    cfg.train.early_stopping_patience = 2
    cfg.score.stride = 48
    cfg.score.smooth_window = 1
    cfg.score.threshold_quantile = 0.99
    cfg.output.out_dir = str(tmp_path / "runs")
    cfg.output.run_name = "tiny"
    cfg.output.export_torchscript = False
    cfg.output.save_embeddings = False
    return cfg


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return run_demo(_tiny_cfg(tmp_path_factory.mktemp("e2e")), verbose=False)


def test_artifacts_exist(run):
    run_dir = Path(run.run_dir)
    for rel in [
        "config.yaml",
        "summary.json",
        "metrics.json",
        "alerts.json",
        "analysis.json",
        "report.md",
        "predictions.csv",
        "scores.npz",
        "checkpoints/final.pt",
        "plots/training_curves.png",
        "plots/overview.png",
        "plots/score_distribution.png",
    ]:
        assert (run_dir / rel).exists(), f"缺少产物 {rel}"


def test_metrics_are_valid(run):
    m = run.metrics
    for key in ["auc_roc", "auc_pr"]:
        assert 0.0 <= m[key] <= 1.0
    assert 0.0 <= m["point"]["f1"] <= 1.0
    assert np.isfinite(run.threshold)
    assert m["test_points"] == 900


def test_predictions_aligned(run):
    result = run.result
    assert result.length == 900
    assert result.predictions is not None and result.predictions.shape == (900,)
    assert result.channel_scores.shape == (900, 3)
    assert np.isfinite(result.scores).all()


def test_alerts_consistent(run):
    alerts = extract_alerts(run.result.scores, run.result.predictions)
    total = sum(a.length for a in alerts)
    assert total == int(run.result.predictions.sum())
    for a in alerts:
        assert 0 <= a.start < a.end <= 900


def test_checkpoint_roundtrip(run):
    det = AnomalyDetector.from_checkpoint(Path(run.run_dir) / "checkpoints" / "final.pt")
    assert det.is_calibrated
    from patchtst_anomaly.data import build_synthetic_datasets

    bundles = build_synthetic_datasets(run.cfg.data, seed=run.cfg.train.seed)
    new_result = det.score(bundles["test"].values)
    np.testing.assert_allclose(new_result.scores, run.result.scores, rtol=1e-4, atol=1e-4)


def test_report_mentions_metrics(run):
    text = (Path(run.run_dir) / "report.md").read_text(encoding="utf-8")
    assert "PatchTST" in text and "AUC-ROC" in text and "阈值" in text
