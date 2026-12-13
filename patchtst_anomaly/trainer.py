"""训练器：AMP + OneCycle/Cosine + EMA + 早停 + checkpoint。

训练目标是“在干净数据上重构自己”，所以不需要标签；验证集同样来自干净段，
用 val loss 做早停与最优权重选择。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader

from .config import Config
from .dataset import NormalizationManager
from .model import ModelEMA, PatchTSTAutoencoder, reconstruction_loss
from .utils import History, Timer


# --------------------------------------------------------------------------- #
# 训练状态与 checkpoint
# --------------------------------------------------------------------------- #
@dataclass
class TrainingState:
    history: History = field(default_factory=History)
    best_val_loss: float = float("inf")
    best_epoch: int = -1
    stopped_early: bool = False
    epochs_run: int = 0
    train_seconds: float = 0.0
    checkpoint_path: Optional[str] = None
    device: str = "cpu"
    ema_enabled: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "best_val_loss": float(self.best_val_loss),
            "best_epoch": int(self.best_epoch),
            "stopped_early": bool(self.stopped_early),
            "epochs_run": int(self.epochs_run),
            "train_seconds": float(self.train_seconds),
            "checkpoint_path": self.checkpoint_path,
            "device": self.device,
            "ema_enabled": bool(self.ema_enabled),
            "history": self.history.to_dict(),
        }


def save_checkpoint(
    path: str | Path,
    model: PatchTSTAutoencoder,
    cfg: Config,
    *,
    normalizer: NormalizationManager,
    channels: int,
    context_len: int,
    training: Optional[Dict[str, Any]] = None,
    calibration: Optional[Dict[str, Any]] = None,
    threshold: Optional[Dict[str, Any]] = None,
    metrics: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """保存完整 checkpoint（含配置与归一化统计量，可独立推理）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": cfg.model.__dict__,
        "context_len": int(context_len),
        "channels": int(channels),
        "normalizer": normalizer.to_dict(),
        "data_config": cfg.data.__dict__,
        "train_config": cfg.train.__dict__,
        "score_config": cfg.score.__dict__,
        "training": training or {},
        "calibration": calibration or {},
        "threshold": threshold or {},
        "metrics": metrics or {},
        "extra": extra or {},
    }
    torch.save(payload, path)
    return path


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint 不存在: {path}")
    return torch.load(path, map_location=map_location, weights_only=False)


def build_model_from_config(cfg: Config) -> PatchTSTAutoencoder:
    return PatchTSTAutoencoder(cfg.model, context_len=cfg.data.context_len)


def _make_scheduler(optimizer: torch.optim.Optimizer, cfg: Config, steps_per_epoch: int):
    name = cfg.train.scheduler
    if name == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg.train.lr,
            epochs=cfg.train.epochs,
            steps_per_epoch=max(1, steps_per_epoch),
            pct_start=cfg.train.warmup_ratio,
            anneal_strategy="cos",
            div_factor=25.0,
            final_div_factor=1000.0,
        )
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.train.epochs))
    return None


@dataclass
class _EpochStats:
    loss: float
    mse: float
    n_batches: int


def _train_epoch(
    model: PatchTSTAutoencoder,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Optional[torch.amp.GradScaler],
    ema: Optional[ModelEMA],
    cfg: Config,
    device: str,
    epoch: int,
) -> _EpochStats:
    model.train()
    total_loss = total_mse = 0.0
    n_batches = 0
    use_amp = scaler is not None
    log_every = int(cfg.train.log_every)

    for step, batch in enumerate(loader):
        batch = batch.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            output = model(batch)
            loss, mse = reconstruction_loss(
                output.reconstruction, batch, smoothness_weight=cfg.train.smoothness_weight
            )
        if use_amp:
            scaler.scale(loss).backward()
            if cfg.train.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()

        if scheduler is not None and cfg.train.scheduler == "onecycle":
            scheduler.step()
        if ema is not None:
            ema.update(model)

        total_loss += float(loss.item())
        total_mse += float(mse.item())
        n_batches += 1
        if log_every and (step + 1) % log_every == 0:
            print(
                f"  epoch {epoch:03d} step {step + 1:04d}/{len(loader)} "
                f"loss={total_loss / n_batches:.5f}"
            )

    n = max(1, n_batches)
    return _EpochStats(loss=total_loss / n, mse=total_mse / n, n_batches=n_batches)


def _validate(
    model: PatchTSTAutoencoder,
    loader: DataLoader,
    cfg: Config,
    device: str,
) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            output = model(batch)
            _, mse = reconstruction_loss(output.reconstruction, batch)
            total += float(mse.item())
            n += 1
    return total / max(1, n)


def train(
    model: PatchTSTAutoencoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    checkpoint_path: str | Path,
    normalizer: NormalizationManager,
    channels: int,
    verbose: bool = True,
) -> TrainingState:
    """训练主循环。返回 ``TrainingState``，并在磁盘上保留最优权重 checkpoint。"""
    device = cfg.train.device if cfg.train.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    model.to(device)
    state = TrainingState(device=device, ema_enabled=bool(cfg.train.ema))

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scheduler = _make_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))
    use_amp = bool(cfg.train.amp and device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None
    ema = ModelEMA(model, decay=cfg.train.ema_decay) if cfg.train.ema else None
    ema_model = build_model_from_config(cfg) if ema is not None else None

    state.best_val_loss = float("inf")
    state.best_epoch = 0
    best_state: Dict[str, torch.Tensor] = {}
    patience = 0
    started = time.perf_counter()

    if verbose:
        print(f"[train] device={device} amp={use_amp} ema={cfg.train.ema} params={model.num_parameters():,}")
        print(
            f"[train] train_windows={len(train_loader.dataset)} val_windows={len(val_loader.dataset)} "
            f"batches/epoch={len(train_loader)}"
        )

    for epoch in range(1, cfg.train.epochs + 1):
        with Timer() as timer:
            stats = _train_epoch(
                model, train_loader, optimizer, scheduler, scaler, ema, cfg, device, epoch
            )
            if cfg.train.scheduler == "cosine" and scheduler is not None:
                scheduler.step()
            # 验证使用“训练权重”与 EMA 权重中更好的那个
            val = _validate(model, val_loader, cfg, device)
            if ema is not None and ema_model is not None:
                ema.copy_to(ema_model)
                val_ema = _validate(ema_model, val_loader, cfg, device)
                if val_ema < val:
                    val = val_ema
        state.history.append(epoch, stats.loss, val, float(optimizer.param_groups[0]["lr"]), timer.elapsed)
        state.epochs_run = epoch

        improved = val < state.best_val_loss - 1e-7
        if improved:
            state.best_val_loss = float(val)
            state.best_epoch = epoch
            if ema is not None and ema_model is not None:
                # 保存 EMA 权重（推理更稳）
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            else:
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1

        if verbose:
            flag = " *" if improved else ""
            print(
                f"[train] epoch {epoch:03d}/{cfg.train.epochs:03d} "
                f"train_mse={stats.mse:.5f} val_mse={val:.5f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e} {timer.elapsed:5.1f}s{flag}"
            )

        if patience >= cfg.train.early_stopping_patience:
            state.stopped_early = True
            if verbose:
                print(f"[train] early stopping @ epoch {epoch} (patience={patience})")
            break

    state.train_seconds = time.perf_counter() - started
    # 恢复最优权重并落盘
    if not best_state:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    state.checkpoint_path = str(checkpoint_path)
    save_checkpoint(
        checkpoint_path,
        model,
        cfg,
        normalizer=normalizer,
        channels=channels,
        context_len=cfg.data.context_len,
        training=state.to_dict(),
        extra={"n_patches": model.n_patches, "n_parameters": model.num_parameters()},
    )
    if verbose:
        print(
            f"[train] done: best_epoch={state.best_epoch} best_val_mse={state.best_val_loss:.6f} "
            f"time={state.train_seconds:.1f}s -> {checkpoint_path}"
        )
    return state


def export_torchscript(model: PatchTSTAutoencoder, path: str | Path, context_len: int) -> Optional[str]:
    """导出 TorchScript（只含重构前向），便于脱离训练代码部署。失败返回 None。"""
    from .model import ReconstructionOnly

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        model.eval()
        wrapper = ReconstructionOnly(model).eval()
        example = torch.zeros(1, 4, context_len)
        traced = torch.jit.trace(wrapper, example, strict=False)
        traced = torch.jit.freeze(traced)
        traced.save(str(path))
        return str(path)
    except Exception as exc:  # noqa: BLE001
        print(f"[export] TorchScript 导出失败（可忽略）: {exc}")
        return None


__all__ = [
    "TrainingState",
    "save_checkpoint",
    "load_checkpoint",
    "build_model_from_config",
    "train",
    "export_torchscript",
]
