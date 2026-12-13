"""实验配置：dataclass 定义 schema + YAML/JSON 读取 + 命令行覆盖。

所有可调超参都集中在这里，`configs/default.yaml` 是一份带注释的默认配置。
用法::

    cfg = load_config("configs/default.yaml", overrides={"train.epochs": 5})
    cfg.model.d_model          # 属性访问
    cfg.to_dict()              # 可 JSON 序列化，用于存档复现
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

try:  # PyYAML 是推荐依赖；没有时自动退回 JSON 配置
    import yaml
except Exception:  # noqa: BLE001  pragma: no cover
    yaml = None  # type: ignore[assignment]

PathLike = Union[str, Path]


# ----------------------------------------------------------------------------- #
# 各模块配置
# ----------------------------------------------------------------------------- #
@dataclass
class DataConfig:
    """合成数据生成 + 时间序列切分配置。"""

    # ---- 合成数据（demo 用）----
    n_channels: int = 8
    length_train: int = 10080      # 训练段长度（干净数据，7 天 @ 1min）
    length_val: int = 2880         # 验证/校准段长度（干净数据，2 天）
    length_test: int = 20160       # 测试段长度（含异常，14 天）
    freq: str = "1min"
    start: str = "2024-01-01 00:00:00"

    # 季节性：主周期（分钟）+ 谐波数 + 幅度
    seasonal_periods: List[int] = field(default_factory=lambda: [1440, 10080])
    seasonal_harmonics: List[int] = field(default_factory=lambda: [4, 3])
    seasonal_amplitude: float = 2.0

    # 通道间相关性：低秩载荷矩阵的秩
    channel_rank: int = 3
    # AR(1) 平滑噪声系数 & 噪声强度
    ar_coef: float = 0.85
    noise_std: float = 0.25
    # 缓慢趋势的随机游走强度（相对噪声）
    trend_scale: float = 0.02
    # 通道的负值比例（0~1），仅影响偏置
    positivity: float = 0.6

    # ---- 异常注入（测试段）----
    anomaly_rate: float = 0.03     # 异常点占比的目标值（用于推算异常条数）
    min_anomalies: int = 8
    max_anomalies: int = 24
    min_length: int = 8
    max_length: int = 180
    # 各类异常权重（spike / level_shift / variance / pattern）
    anomaly_types: Dict[str, float] = field(
        default_factory=lambda: {"spike": 0.4, "level_shift": 0.25, "variance": 0.2, "pattern": 0.15}
    )
    anomaly_channels: List[int] = field(default_factory=list)  # 空 = 随机通道
    spike_strength: float = 5.0     # 相对该通道标准差
    shift_strength: float = 3.0     # 相对该通道标准差
    var_ratio_range: List[float] = field(default_factory=lambda: [2.5, 5.0])

    # ---- 切分 ----
    context_len: int = 336          # 输入窗口长度 L（patch 数 = L // patch_len）
    calib_ratio: float = 0.5        # 从训练段尾部划出多少比例做“干净校准集”

    # ---- 真实数据 ----
    csv_path: Optional[str] = None
    time_col: Optional[str] = None
    value_cols: Optional[List[str]] = None
    label_col: Optional[str] = None   # 可选：提供则用于评估


@dataclass
class ModelConfig:
    """PatchTST 自编码器结构。"""

    patch_len: int = 24          # 每个 patch 覆盖的时间步数
    patch_stride: int = 12       # patch 起点间隔（< patch_len 即重叠）
    d_model: int = 128           # 线性投影 + Transformer 的隐层宽度
    n_heads: int = 8             # 多头注意力头数
    n_layers: int = 3            # Transformer encoder 层数
    d_ff: int = 256              # FFN 隐层宽度
    dropout: float = 0.10
    attn_dropout: float = 0.0
    activation: str = "gelu"
    pre_norm: bool = True
    channel_independent: bool = True  # PatchTST 的核心设计：通道共享权重、独立编码
    head_dropout: float = 0.0
    use_embedding_norm: bool = True   # 投影后是否再做 LayerNorm


@dataclass
class TrainConfig:
    seed: int = 42
    epochs: int = 40
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    scheduler: str = "onecycle"   # onecycle / cosine / none
    warmup_ratio: float = 0.1
    smoothness_weight: float = 0.0  # 重构的差分平滑正则（0 关闭）
    ema: bool = True
    ema_decay: float = 0.999
    early_stopping_patience: int = 12
    num_workers: int = 0
    amp: bool = True              # CUDA 上自动混合精度
    device: str = "auto"
    log_every: int = 0            # >0 时按 batch 打印


@dataclass
class ScoreConfig:
    """异常打分与阈值配置。"""

    stride: int = 28                 # 推理时的滑窗步长；< context_len 表示重叠拼接
    aggregation: str = "max"         # 通道聚合：max / mean / topk
    topk: int = 2
    smooth_window: int = 5           # 分数平滑窗口（1 = 不平滑）
    smooth_mode: str = "trailing"    # trailing（因果，可用于在线） / centered
    # 阈值策略
    threshold_method: str = "quantile"  # quantile / pot / best_f1 / none
    threshold_quantile: float = 0.995
    pot_quantile: float = 0.98
    pot_risk: float = 1e-3
    pot_method: str = "mle"          # mle / mom
    # best_f1 在哪个集合上选阈值：calib（干净校准集，更贴近真实） / test（仅用于上限参考）
    threshold_source: str = "calib"
    # 指标配置
    point_adjust: bool = True
    range_tolerance: int = 0           # 判定“命中”允许的边界容差（点）
    range_coverage: float = 0.6        # 预测区间覆盖真实异常区间的比例阈值


@dataclass
class OutputConfig:
    out_dir: str = "runs"
    run_name: str = "demo"
    save_plots: bool = True
    save_predictions: bool = True
    save_embeddings: bool = True
    export_torchscript: bool = True
    dpi: int = 140


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    score: ScoreConfig = field(default_factory=ScoreConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def copy(self) -> "Config":
        return copy.deepcopy(self)

    def validate(self) -> None:
        m, d, s, t = self.model, self.data, self.score, self.train
        if d.context_len % m.patch_len != 0:
            raise ValueError(
                f"data.context_len({d.context_len}) 必须是 model.patch_len({m.patch_len}) 的整数倍"
            )
        if s.stride < 1:
            raise ValueError("score.stride 必须 >= 1")
        if d.calib_ratio <= 0 or d.calib_ratio >= 1:
            raise ValueError("data.calib_ratio 必须在 (0, 1) 之间")
        if s.aggregation not in {"max", "mean", "topk"}:
            raise ValueError(f"不支持的 score.aggregation: {s.aggregation}")
        if s.threshold_method not in {"best_f1", "pot", "quantile", "none"}:
            raise ValueError(f"不支持的 score.threshold_method: {s.threshold_method}")
        if s.threshold_source not in {"calib", "test"}:
            raise ValueError("score.threshold_source 只能是 calib 或 test")
        if t.scheduler not in {"onecycle", "cosine", "none"}:
            raise ValueError(f"不支持的 train.scheduler: {t.scheduler}")
        if m.d_model % m.n_heads != 0:
            raise ValueError("model.d_model 必须能被 model.n_heads 整除")

    @property
    def n_patches(self) -> int:
        """每个通道切出的 patch 数，与 PatchEmbedding 的实现保持一致。"""
        return (self.data.context_len - self.model.patch_len) // self.model.patch_stride + 1


# ----------------------------------------------------------------------------- #
# 解析工具
# ----------------------------------------------------------------------------- #
def _apply_overrides(raw: Dict[str, Any], overrides: Mapping[str, Any]) -> Dict[str, Any]:
    """支持点号路径覆盖，如 {"train.epochs": 3}。"""
    out = copy.deepcopy(raw)
    for key, value in overrides.items():
        parts = key.split(".")
        node: Dict[str, Any] = out
        for p in parts[:-1]:
            if p not in node or not isinstance(node[p], dict):
                node[p] = {}
            node = node[p]
        node[parts[-1]] = value
    return out


def _build(cls: type, payload: Optional[Mapping[str, Any]]) -> Any:
    """按 dataclass 字段过滤未知键后构造实例（宽松但不静默吞错）。"""
    payload = dict(payload or {})
    known = {f.name for f in fields(cls)}
    unknown = set(payload) - known
    if unknown:
        raise ValueError(f"{cls.__name__} 存在未知配置项: {sorted(unknown)}")
    return cls(**payload)


def from_dict(payload: Mapping[str, Any]) -> Config:
    raw = dict(payload or {})
    known = {"data", "model", "train", "score", "output"}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"配置存在未知顶层键: {sorted(unknown)}")
    cfg = Config(
        data=_build(DataConfig, raw.get("data")),
        model=_build(ModelConfig, raw.get("model")),
        train=_build(TrainConfig, raw.get("train")),
        score=_build(ScoreConfig, raw.get("score")),
        output=_build(OutputConfig, raw.get("output")),
    )
    cfg.validate()
    return cfg


def load_config(
    path: Optional[PathLike] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Config:
    """读取 YAML/JSON 配置；不传 path 时使用默认配置。"""
    payload: Dict[str, Any] = {}
    if path is not None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"配置文件不存在: {path}")
        with path.open("r", encoding="utf-8") as f:
            if path.suffix.lower() in {".yaml", ".yml"}:
                if yaml is None:
                    raise ImportError("读取 YAML 需要 PyYAML：pip install pyyaml") from None
                payload = yaml.safe_load(f) or {}
            elif path.suffix.lower() == ".json":
                payload = json.load(f)
            else:
                raise ValueError(f"不支持的配置文件格式: {path.suffix}")
    if overrides:
        payload = _apply_overrides(payload, overrides)
    return from_dict(payload)


def save_config(cfg: Config, path: PathLike) -> None:
    """按后缀保存：.json 用 JSON（无第三方依赖），其余用 YAML。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = cfg.to_dict()
    if path.suffix.lower() == ".json":
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return
    if yaml is None:
        raise ImportError("保存 YAML 需要 PyYAML：pip install pyyaml") from None
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)


DEFAULTS = Config()
