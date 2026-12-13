"""评估指标测试（纯 numpy）。"""
from __future__ import annotations

import numpy as np
import pytest

from patchtst_anomaly.metrics import (
    auc_pr,
    auc_roc,
    best_f1_threshold,
    detection_latency,
    evaluate,
    flatten_metrics,
    interval_overlap,
    labels_to_ranges,
    point_adjust,
    point_metrics,
    pot_threshold,
    quantile_threshold,
    range_metrics,
    ranges_to_labels,
)


def _toy():
    y = np.zeros(100, dtype=np.int8)
    y[20:40] = 1
    y[70:75] = 1
    scores = np.zeros(100)
    scores[20:40] = 5.0
    scores[70:75] = 4.0
    return y, scores


def test_point_metrics_perfect():
    y, _ = _toy()
    m = point_metrics(y, y)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(1.0)
    assert m["tp"] == 25 and m["fp"] == 0 and m["fn"] == 0


def test_point_metrics_all_wrong():
    y, _ = _toy()
    m = point_metrics(y, 1 - y)
    assert m["f1"] == pytest.approx(0.0)


def test_auc_perfect_ranking():
    y, scores = _toy()
    assert auc_roc(y, scores) == pytest.approx(1.0)
    assert auc_pr(y, scores) == pytest.approx(1.0)
    assert auc_roc(y, -scores) == pytest.approx(0.0)


def test_auc_range_and_ties():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.2).astype(np.int8)
    s = rng.random(500)
    assert 0.0 <= auc_roc(y, s) <= 1.0
    assert 0.0 <= auc_pr(y, s) <= 1.0
    assert auc_roc(y, np.zeros_like(s)) == pytest.approx(0.5)


def test_auc_single_class_nan():
    y = np.zeros(10, dtype=np.int8)
    assert np.isnan(auc_roc(y, np.arange(10.0)))
    assert np.isnan(auc_pr(y, np.arange(10.0)))


def test_best_f1_threshold():
    y, scores = _toy()
    thresh, f1, m = best_f1_threshold(y, scores)
    assert f1 == pytest.approx(1.0)
    assert thresh <= 4.0
    assert m["f1"] == pytest.approx(1.0)


def test_quantile_threshold():
    rng = np.random.default_rng(0)
    s = rng.random(10_000)
    t = quantile_threshold(s, 0.99)
    assert np.mean(s >= t) == pytest.approx(0.01, abs=0.003)


def test_pot_threshold_gaussian():
    """高斯尾部：risk=1e-3 的阈值应接近 3.09 sigma。"""
    rng = np.random.default_rng(3)
    s = rng.standard_normal(20_000)
    res = pot_threshold(s, q=0.98, risk=1e-3)
    assert 2.5 < res["thresh"] < 3.8
    assert res["method"] == "mle"
    res_mom = pot_threshold(s, q=0.98, risk=1e-3, method="mom")
    assert 2.2 < res_mom["thresh"] < 4.0


def test_pot_small_sample_fallback():
    res = pot_threshold(np.arange(20, dtype=float), q=0.98, risk=1e-3)
    assert res["method"] == "fallback"


def test_intervals_roundtrip():
    labels = np.zeros(30, dtype=np.int8)
    labels[3:8] = 1
    labels[20:25] = 1
    ranges = labels_to_ranges(labels)
    assert ranges == [(3, 8), (20, 25)]
    np.testing.assert_array_equal(ranges_to_labels(ranges, 30), labels)
    assert interval_overlap((0, 10), (5, 15)) == 5
    assert interval_overlap((0, 10), (10, 20)) == 0


def test_range_metrics():
    y, _ = _toy()
    m = range_metrics(y, y)
    assert m["range_precision"] == pytest.approx(1.0)
    assert m["range_recall"] == pytest.approx(1.0)
    assert m["hit_ranges"] == 2 and m["n_true_ranges"] == 2
    empty = range_metrics(y, np.zeros_like(y))
    assert empty["range_recall"] == 0.0


def test_point_adjust():
    y = np.zeros(50, dtype=np.int8)
    y[10:20] = 1
    pred = np.zeros(50, dtype=np.int8)
    pred[12] = 1
    adjusted = point_adjust(y, pred)
    assert adjusted[10:20].sum() == 10
    assert adjusted.sum() == 10


def test_detection_latency():
    y = np.zeros(50, dtype=np.int8)
    y[10:20] = 1
    pred = np.zeros(50, dtype=np.int8)
    pred[13] = 1
    lat = detection_latency(y, pred)
    assert lat["latency_per_range"] == [3]
    assert lat["mean_latency"] == pytest.approx(3.0)


def test_evaluate_structure():
    y, scores = _toy()
    m = evaluate(y, scores, threshold=1.0)
    assert m["auc_roc"] == pytest.approx(1.0)
    assert m["point"]["f1"] == pytest.approx(1.0)
    assert m["point_adjusted"]["f1"] == pytest.approx(1.0)
    assert m["range"]["range_f1"] == pytest.approx(1.0)
    flat = flatten_metrics(m)
    assert "point.f1" in flat and "range.range_f1" in flat


def test_evaluate_wrong_threshold():
    y, scores = _toy()
    m = evaluate(y, scores, threshold=100.0)
    assert m["point"]["recall"] == 0.0
    assert m["point"]["f1"] == 0.0
