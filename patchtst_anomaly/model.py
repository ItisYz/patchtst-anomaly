"""PatchTST 自编码器：Patching -> Embedding -> Transformer -> 重构。

架构（channel-independent 变体）
--------------------------------
::

    x (B, C, L)
      │ reshape: (B*C, 1, L)          每个通道作为独立单变量序列，共享同一套权重
      ▼
    patching: 长度 P、步长 S        ->  (B*C, N, P)     N = (L - P) // S + 1
      ▼
    Linear(P -> d_model)            ->  (B*C, N, d_model)   即 patch embedding
      ▼  + 可学习位置编码 (N, d_model)
    Transformer Encoder             ->  (B*C, N, d_model)   多头自注意力建模 patch 间依赖
      ▼  LayerNorm (pre-head)
    Linear(d_model -> P)            ->  (B*C, N, P)
      ▼  average-fold（重叠 patch 加权平均）
    x_hat (B, C, L)                 还原到原始时间轴，逐点重构误差用于异常打分

为什么这样能检测异常
--------------------
* 模型只在**正常数据**上学习“按时序规律重构自己”，正常段的 patch 组合是它见过的；
* 异常段（尖峰、均值漂移、方差突变、波形畸变）破坏了 patch 间的上下文一致性，
  重构误差显著变大；
* 通道独立保证不同量纲、不同通道的异常互不干扰；逐通道 z-score 化后再聚合，
  使各通道误差可比。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .config import ModelConfig
from .utils import count_parameters


# --------------------------------------------------------------------------- #
# 基础组件
# --------------------------------------------------------------------------- #
class PatchEmbedding(nn.Module):
    """把 (B*C, 1, L) 切成 patch 并线性投影到 d_model，再加位置编码。"""

    def __init__(self, context_len: int, patch_len: int, stride: int, d_model: int, norm: bool = True):
        super().__init__()
        if context_len < patch_len:
            raise ValueError("context_len 必须 >= patch_len")
        self.context_len = int(context_len)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.n_patches = (self.context_len - self.patch_len) // self.stride + 1

        self.proj = nn.Linear(self.patch_len, d_model)
        # 可学习位置编码：让模型区分“第几个 patch”
        self.position = nn.Parameter(torch.zeros(1, self.n_patches, d_model))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.norm = nn.LayerNorm(d_model) if norm else nn.Identity()
        self.patch_norm = nn.LayerNorm(self.patch_len)  # patch 内归一化，抑制量纲/幅值差异

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B*C, 1, L)
        Returns:
            tokens: (B*C, N, d_model)
            patches: (B*C, N, P) 未归一化的原始 patch（用于监督信号）
        """
        # (B*C, 1, L) -> (B*C, N, P)
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride).squeeze(1)
        tokens = self.proj(self.patch_norm(patches))
        tokens = self.norm(tokens) + self.position[:, : tokens.shape[1], :]
        return tokens, patches


class PatchDecoder(nn.Module):
    """d_model -> P 的回归头 + 重叠 patch 的 average-fold，还原到 (B*C, 1, L)。"""

    def __init__(self, context_len: int, patch_len: int, stride: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.context_len = int(context_len)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.n_patches = (self.context_len - self.patch_len) // self.stride + 1
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, patch_len))
        self.dropout = nn.Dropout(dropout)
        self._counts: Optional[torch.Tensor] = None

    def _overlap_counts(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """每个时间点被多少个 patch 覆盖（常量，缓存后复用）。"""
        if self._counts is None or self._counts.device != device:
            ones = torch.ones(1, self.n_patches, self.patch_len, device=device, dtype=dtype)
            counts, _ = self._fold(ones)
            self._counts = counts.clamp_min(1.0)
        return self._counts

    def _fold(self, patches: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """(B*C, N, P) -> (B*C, 1, L) 的求和 + 覆盖次数。"""
        b = patches.shape[0]
        out = patches.new_zeros(b, 1, self.context_len)
        for i in range(self.n_patches):
            start = i * self.stride
            out[:, :, start : start + self.patch_len] += patches[:, i : i + 1, :]
        return out, self.n_patches

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B*C, N, d_model) -> (B*C, 1, L)"""
        patches = self.head(self.dropout(tokens))
        summed, _ = self._fold(patches)
        return summed / self._overlap_counts(summed.device, summed.dtype)


@dataclass
class PatchTSTOutput:
    reconstruction: torch.Tensor      # (B, C, L)
    embeddings: Optional[torch.Tensor]  # (B, C, N, d_model) 每个 patch 的编码表示
    patches: torch.Tensor             # (B, C, N, P)


class PatchTSTAutoencoder(nn.Module):
    """Masked-free 版本的自重构 PatchTST（适合无标签异常检测）。"""

    def __init__(self, cfg: ModelConfig, context_len: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.context_len = int(context_len)
        self.embedding = PatchEmbedding(
            context_len=context_len,
            patch_len=cfg.patch_len,
            stride=cfg.patch_stride,
            d_model=cfg.d_model,
            norm=cfg.use_embedding_norm,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation=cfg.activation,
            batch_first=True,
            norm_first=cfg.pre_norm,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers, enable_nested_tensor=False)
        self.decoder = PatchDecoder(
            context_len=context_len,
            patch_len=cfg.patch_len,
            stride=cfg.patch_stride,
            d_model=cfg.d_model,
            dropout=cfg.head_dropout,
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    @property
    def n_patches(self) -> int:
        return self.embedding.n_patches

    def forward(self, x: torch.Tensor, return_embeddings: bool = False) -> PatchTSTOutput:
        """
        Args:
            x: (B, C, L) 已归一化的多变量窗口
        Returns:
            PatchTSTOutput(reconstruction=(B, C, L), ...)
        """
        if x.ndim != 3:
            raise ValueError(f"期望输入 (B, C, L)，收到 {tuple(x.shape)}")
        b, c, length = x.shape
        if length != self.context_len:
            raise ValueError(f"输入长度 {length} 与模型 context_len={self.context_len} 不一致")

        # 通道独立：合并 batch 与 channel 维
        flat = x.reshape(b * c, 1, length)
        tokens, patches = self.embedding(flat)
        encoded = self.encoder(tokens)
        reconstruction = self.decoder(encoded).reshape(b, c, length)
        embeddings = None
        if return_embeddings:
            embeddings = encoded.reshape(b, c, self.n_patches, self.cfg.d_model)
        return PatchTSTOutput(
            reconstruction=reconstruction,
            embeddings=embeddings,
            patches=patches.reshape(b, c, self.n_patches, self.cfg.patch_len),
        )

    # ------------------------------------------------------------------ #
    @classmethod
    def from_config(cls, cfg: ModelConfig, context_len: int) -> "PatchTSTAutoencoder":
        return cls(cfg, context_len=context_len)

    def num_parameters(self) -> int:
        return count_parameters(self)

    def describe(self) -> str:
        cfg = self.cfg
        return (
            f"PatchTSTAutoencoder(patch_len={cfg.patch_len}, stride={cfg.patch_stride}, "
            f"n_patches={self.n_patches}, d_model={cfg.d_model}, heads={cfg.n_heads}, "
            f"layers={cfg.n_layers}, params={self.num_parameters():,})"
        )


# --------------------------------------------------------------------------- #
# 损失与工具
# --------------------------------------------------------------------------- #
def reconstruction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    smoothness_weight: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """MSE + 可选的一阶差分平滑正则（鼓励重构曲线连续，抑制锯齿）。

    Returns:
        (total_loss, mse)
    """
    mse = torch.mean((pred - target) ** 2)
    if smoothness_weight <= 0:
        return mse, mse
    diff_pred = pred[:, :, 1:] - pred[:, :, :-1]
    diff_true = target[:, :, 1:] - target[:, :, :-1]
    smooth = torch.mean((diff_pred - diff_true) ** 2)
    return mse + smoothness_weight * smooth, mse


def per_point_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """逐点平方误差，返回 (B, C, L)。"""
    return (pred - target) ** 2


class ModelEMA:
    """指数滑动平均，让推理权重更平滑（对无监督异常检测尤其有效）。"""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow = {
            k: v.detach().clone().float() for k, v in model.state_dict().items() if v.is_floating_point()
        }
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        # 预热：前若干步用累计平均，避免初始权重污染
        d = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        for key, value in model.state_dict().items():
            if key in self.shadow and value.is_floating_point():
                self.shadow[key].mul_(d).add_(value.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict({k: v.clone() for k, v in self.shadow.items()}, strict=False)

    def state_dict(self) -> dict:
        return {"shadow": self.shadow, "decay": self.decay, "num_updates": self.num_updates}


def embeddings_to_numpy(output: PatchTSTOutput) -> np.ndarray:
    """把 patch embedding 转成 (B*C*N, d_model) 方便做 PCA / 聚类分析。"""
    if output.embeddings is None:
        raise ValueError("forward(..., return_embeddings=True) 才有 embeddings")
    emb = output.embeddings.detach().float().cpu()
    return emb.reshape(-1, emb.shape[-1]).numpy()


class ReconstructionOnly(nn.Module):
    """只返回重构张量的包装器：TorchScript 不适合 trace 自定义 dataclass 输出。"""

    def __init__(self, model: PatchTSTAutoencoder) -> None:
        super().__init__()
        self.embedding = model.embedding
        self.encoder = model.encoder
        self.decoder = model.decoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, length = x.shape
        tokens, _ = self.embedding(x.reshape(b * c, 1, length))
        encoded = self.encoder(tokens)
        return self.decoder(encoded).reshape(b, c, length)


__all__ = [
    "PatchEmbedding",
    "PatchDecoder",
    "PatchTSTAutoencoder",
    "PatchTSTOutput",
    "ReconstructionOnly",
    "reconstruction_loss",
    "per_point_error",
    "ModelEMA",
    "embeddings_to_numpy",
]
