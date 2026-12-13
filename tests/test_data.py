"""合成数据 / 切窗 / 归一化测试。"""
from __future__ import annotations

import numpy as np
import pytest

from patchtst_anomaly.config import DataConfig
from patchtst_anomaly.data import (
    SyntheticSeriesGenerator,
    build_synthetic_datasets,
    labels_to_intervals,
    load_npz_series,
    sanitize_series,
)
from patchtst_anomaly.dataset import WindowDataset, make_windows, overlapping_windows, prepare_bundles
from patchtst_anomaly.normalization import NormalizationManager


@pytest.fixture(scope="module")
def small_cfg() -> DataConfig:
    return DataConfig(
        n_channels=4,
        length_train=2000,
        length_val=600,
        length_test=3000,
        context_len=96,
        min_anomalies=4,
        max_anomalies=8,
    )


@pytest.fixture(scope="module")
def bundles(small_cfg):
    return build_synthetic_datasets(small_cfg, seed=7)


def test_shapes(bundles, small_cfg):
    assert bundles["train"].values.shape == (small_cfg.length_train, small_cfg.n_channels)
    assert bundles["calib"].values.shape == (small_cfg.length_val, small_cfg.n_channels)
    assert bundles["test"].values.shape == (small_cfg.length_test, small_cfg.n_channels)


def test_clean_splits_have_no_anomaly(bundles):
    assert bundles["train"].labels.sum() == 0
    assert bundles["calib"].labels.sum() == 0
    assert len(bundles["test"].anomalies) >= 4
    assert bundles["test"].labels.sum() > 0


def test_determinism(small_cfg, bundles):
    again = build_synthetic_datasets(small_cfg, seed=7)
    np.testing.assert_allclose(again["test"].values, bundles["test"].values)
    assert [a.to_dict() for a in again["test"].anomalies] == [a.to_dict() for a in bundles["test"].anomalies]


def test_anomalies_are_separated(bundles):
    spans = sorted((a.start, a.end) for a in bundles["test"].anomalies)
    for (s1, e1), (s2, e2) in zip(spans, spans[1:]):
        assert e1 <= s2, "异常区间不应重叠"


def test_anomaly_masks_match_labels(bundles):
    test = bundles["test"]
    np.testing.assert_array_equal(test.channel_masks.any(axis=1).astype(np.int8), test.labels)
    for a in test.anomalies:
        assert test.labels[a.start : a.end].all()


def test_all_anomaly_types_covered(bundles):
    types = {a.type for a in bundles["test"].anomalies}
    assert types == {"spike", "level_shift", "variance", "pattern"}


def test_injected_anomaly_changes_signal():
    cfg = DataConfig(n_channels=2, length_train=500, length_test=500, min_anomalies=3, max_anomalies=3)
    gen = SyntheticSeriesGenerator(cfg, seed=1)
    clean = gen.generate_clean(600, "x")
    noisy = gen.inject_anomalies(clean)
    assert np.abs(noisy.values - clean.values).max() > 0
    assert noisy.values.dtype == np.float32 and np.isfinite(noisy.values).all()


def test_windows_stride():
    values = np.arange(20, dtype=np.float32).reshape(10, 2)
    w = make_windows(values, length=4, stride=3)
    assert w.shape == (3, 2, 4)
    np.testing.assert_array_equal(w[0, :, 0], values[0])


def test_window_dataset_covers_series(bundles, small_cfg):
    norm = NormalizationManager.fit(bundles["train"].values)
    normalized = norm.transform(bundles["train"].values)
    ds = WindowDataset(normalized, small_cfg.context_len, stride=7)
    assert len(ds) == (normalized.shape[0] - small_cfg.context_len) // 7 + 1
    item = ds[0]
    assert tuple(item.shape) == (small_cfg.n_channels, small_cfg.context_len)
    assert abs(float(item.mean())) < 0.5


def test_overlapping_windows_pad_tail():
    values = np.zeros((100, 3), dtype=np.float32)
    windows = overlapping_windows(values, length=64, stride=32)
    assert windows[0][0] == 0
    assert windows[0][1].shape == (3, 64)
    assert windows[-1][0] + 64 >= 100


def test_normalizer_roundtrip():
    rng = np.random.default_rng(0)
    values = rng.standard_normal((100, 5)) * 3 + 7
    norm = NormalizationManager.fit(values)
    back = norm.inverse_transform(norm.transform(values))
    np.testing.assert_allclose(back, values, rtol=1e-5, atol=1e-5)
    assert np.abs(norm.transform(values).mean(axis=0)).max() < 1e-5


def test_prepare_bundles(bundles, small_cfg):
    prepared = prepare_bundles(
        bundles["train"], bundles["calib"], bundles["test"], context_len=small_cfg.context_len
    )
    assert prepared.channels == small_cfg.n_channels
    assert prepared.test_values.shape == bundles["test"].values.shape
    assert len(prepared.train_ds) > 0 and len(prepared.calib_ds) > 0


def test_labels_to_intervals():
    labels = np.array([0, 1, 1, 0, 0, 1, 0], dtype=np.int8)
    assert labels_to_intervals(labels) == [(1, 3), (5, 6)]


def test_sanitize_series_fills_nan():
    values = np.array([[1.0], [np.nan], [3.0], [np.inf]])
    out = sanitize_series(values)
    assert out.shape == (4, 1)
    assert np.isfinite(out).all()


def test_npz_loader(tmp_path):
    values = np.random.default_rng(0).standard_normal((50, 2)).astype(np.float32)
    labels = np.zeros(50, dtype=np.int8)
    labels[10:20] = 1
    path = tmp_path / "d.npz"
    np.savez(path, values=values, label=labels)
    bundle = load_npz_series(str(path))
    assert bundle.values.shape == (50, 2)
    assert bundle.anomalies[0].start == 10 and bundle.anomalies[0].end == 20
