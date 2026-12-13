"""配置系统测试（纯 numpy 环境也能跑）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from patchtst_anomaly.config import Config, from_dict, load_config, save_config

ROOT = Path(__file__).resolve().parents[1]


def test_defaults_are_valid():
    cfg = Config()
    cfg.validate()
    assert cfg.data.context_len % cfg.model.patch_len == 0
    assert cfg.n_patches == (cfg.data.context_len - cfg.model.patch_len) // cfg.model.patch_stride + 1


def test_yaml_matches_defaults():
    pytest.importorskip("yaml")
    cfg = load_config(ROOT / "configs" / "default.yaml")
    default = Config().to_dict()
    loaded = cfg.to_dict()
    for section in default:
        for key, value in default[section].items():
            assert loaded[section][key] == value, f"{section}.{key} 与默认值不一致"


def test_dot_overrides():
    cfg = load_config(None, {"train.epochs": 3, "model.d_model": 64})
    assert cfg.train.epochs == 3
    assert cfg.model.d_model == 64


def test_invalid_patch_size_rejected():
    with pytest.raises(ValueError, match="整数倍"):
        from_dict({"data": {"context_len": 100}, "model": {"patch_len": 24}})


def test_unknown_key_rejected():
    with pytest.raises(ValueError, match="TrainConfig"):
        from_dict({"train": {"not_a_field": 1}})


def test_d_model_divisible_by_heads():
    with pytest.raises(ValueError, match="整除"):
        from_dict({"model": {"d_model": 100, "n_heads": 8}})


def test_roundtrip_json(tmp_path):
    cfg = load_config(None, {"output": {"run_name": "t"}})
    path = tmp_path / "cfg.json"
    save_config(cfg, path)
    assert json.loads(path.read_text(encoding="utf-8"))["output"]["run_name"] == "t"
    again = load_config(path)
    assert again.to_dict() == cfg.to_dict()
