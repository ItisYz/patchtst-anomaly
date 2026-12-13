"""异常打分 / 阈值 / 通道校准测试（纯 numpy；torch 部分标记为可选）。"""
from __future__ import annotations

import numpy as np
import pytest

from patchtst_anomaly.config import ScoreConfig
from patchtst_anomaly.scoring import (
    AnomalyScorer,
    ChannelCalibration,
    aggregate_channels,
    finalize_errors,
    overlap_add,
    select_threshold,
    smooth_scores,
)


@pytest.fixture(scope="module")
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def test_aggregate_channels(rng):
    z = rng.standard_normal((10, 4))
    assert np.allclose(aggregate_channels(z, "max"), z.max(axis=1))
    assert np.allclose(aggregate_channels(z, "mean"), z.mean(axis=1))
    top2 = aggregate_channels(z, "topk", topk=2)
    assert np.allclose(top2, np.sort(z, axis=1)[:, -2:].mean(axis=1))
    with pytest.raises(ValueError):
        aggregate_channels(z, "median")


def test_smooth_scores_trailing_is_causal():
    x = np.array([0.0, 0.0, 10.0, 0.0, 0.0])
    out = smooth_scores(x, window=2, mode="trailing")
    assert out[2] == pytest.approx(5.0)   # 只用到 t-1 与 t
    assert out[3] == pytest.approx(5.0)
    centered = smooth_scores(x, window=3, mode="centered")
    assert centered[2] == pytest.approx(10.0 / 3.0)


def test_smooth_identity():
    x = np.arange(5.0)
    np.testing.assert_allclose(smooth_scores(x, window=1), x)


def test_overlap_add_reconstructs_constant():
    total, length = 20, 8
    errors = np.ones((5, 3, length))
    starts = [0, 4, 8, 12, 16]
    sum_err, w = overlap_add(errors, starts, total, length)
    avg = finalize_errors(sum_err, w)
    np.testing.assert_allclose(avg, 1.0, atol=1e-9)
    assert avg.shape == (total, 3)


def test_overlap_add_triangular_weights(rng):
    total, length = 30, 10
    errors = rng.random((4, 2, length))
    starts = [0, 7, 14, 21]
    sum_err, w = overlap_add(errors, starts, total, length, weight_mode="triangular")
    assert w.max() > w.min()
    assert np.all(w > 0)


def test_channel_calibration_standardizes(rng):
    errors = np.abs(rng.standard_normal((2000, 5))) * np.array([1, 2, 5, 10, 20])
    cal = ChannelCalibration.fit(errors)
    z = cal.zscore(errors)
    assert np.allclose(z.mean(axis=0), 0.0, atol=0.05)
    assert np.allclose(z.std(axis=0), 1.0, atol=0.05)


def test_calibration_roundtrip_dict(rng):
    errors = rng.random((100, 3))
    cal = ChannelCalibration.fit(errors)
    again = ChannelCalibration.from_dict(cal.to_dict())
    np.testing.assert_allclose(again.mean, cal.mean)
    np.testing.assert_allclose(again.std, cal.std)


def test_scorer_reacts_to_error_burst(rng):
    cfg = ScoreConfig(smooth_window=1, aggregation="max")
    errors = np.abs(rng.standard_normal((500, 4))) * 0.1
    cal = ChannelCalibration.fit(errors)
    scorer = AnomalyScorer(cfg, cal)
    boosted = errors.copy()
    boosted[200:260, 2] *= 8
    result = scorer.score_errors(boosted)
    baseline = scorer.score_errors(errors)
    assert result.scores[200:260].mean() > baseline.scores[200:260].mean() + 3.0
    assert result.channel_scores.shape == (500, 4)
    assert np.isfinite(result.scores).all()
    # z-score 可以为负（重构得比平均还好），但聚合分不应出现 NaN/inf
    assert np.isfinite(result.channel_scores).all()


def test_scorer_requires_calibration():
    with pytest.raises(RuntimeError):
        AnomalyScorer(ScoreConfig()).score_errors(np.zeros((10, 2)))


def test_select_threshold_quantile():
    rng = np.random.default_rng(1)
    scores = rng.random(5000)
    cfg = ScoreConfig(threshold_method="quantile", threshold_quantile=0.99)
    res = select_threshold(scores, cfg)
    assert res.method == "quantile"
    assert np.mean(scores >= res.threshold) == pytest.approx(0.01, abs=0.004)


def test_select_threshold_pot():
    rng = np.random.default_rng(2)
    cfg = ScoreConfig(threshold_method="pot", pot_quantile=0.95, pot_risk=1e-3)
    res = select_threshold(rng.standard_normal(10_000), cfg)
    assert res.method == "pot"
    assert np.isfinite(res.threshold)
    assert res.meta["xi"] < 1.0


def test_select_threshold_best_f1_needs_labels():
    cfg = ScoreConfig(threshold_method="best_f1")
    with pytest.raises(ValueError):
        select_threshold(np.arange(10.0), cfg)
    scores = np.array([0.1, 0.2, 0.3, 0.4])
    labels = np.array([0, 0, 1, 1])
    res = select_threshold(scores, cfg, labels=labels)
    assert res.method == "best_f1" and res.meta["f1"] == pytest.approx(1.0)


def test_select_threshold_none():
    res = select_threshold(np.arange(5.0), ScoreConfig(threshold_method="none"))
    assert np.isinf(res.threshold)


def test_result_summary_and_threshold():
    from patchtst_anomaly.scoring import ScoreResult

    res = ScoreResult(
        scores=np.array([0.0, 1.0, 2.0, 3.0]),
        raw_scores=np.array([0.0, 1.0, 2.0, 3.0]),
        channel_scores=np.zeros((4, 2)),
    )
    res.with_threshold(1.5)
    np.testing.assert_array_equal(res.predictions, np.array([0, 0, 1, 1], dtype=np.int8))
    summary = res.summary()
    assert summary["n_alerts"] == 2 and summary["alert_ratio"] == pytest.approx(0.5)
