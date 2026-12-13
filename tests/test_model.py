"""模型结构 / 前向 / 损失 / EMA 测试（需要 torch）。"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from patchtst_anomaly.config import ModelConfig  # noqa: E402
from patchtst_anomaly.model import (  # noqa: E402
    ModelEMA,
    PatchDecoder,
    PatchEmbedding,
    PatchTSTAutoencoder,
)


@pytest.fixture(scope="module")
def model() -> PatchTSTAutoencoder:
    cfg = ModelConfig(patch_len=16, patch_stride=8, d_model=32, n_heads=4, n_layers=2, d_ff=64)
    return PatchTSTAutoencoder(cfg, context_len=96)


def test_patch_embedding_shapes():
    emb = PatchEmbedding(context_len=100, patch_len=16, stride=10, d_model=32)
    assert emb.n_patches == (100 - 16) // 10 + 1
    tokens, patches = emb(torch.randn(6, 1, 100))
    assert tokens.shape == (6, emb.n_patches, 32)
    assert patches.shape == (6, emb.n_patches, 16)


def test_forward_shapes(model):
    x = torch.randn(2, 5, 96)
    out = model(x)
    assert out.reconstruction.shape == (2, 5, 96)
    assert out.patches.shape == (2, 5, model.n_patches, 16)
    assert out.embeddings is None

    with_emb = model(x, return_embeddings=True)
    assert with_emb.embeddings.shape == (2, 5, model.n_patches, 32)


def test_channel_independence(model):
    """通道独立：单通道数据与整批数据的同一条通道，结果应当一致。"""
    x = torch.randn(1, 4, 96)
    full = model(x).reconstruction
    single = model(x[:, 2:3]).reconstruction
    torch.testing.assert_close(full[:, 2:3], single, rtol=1e-5, atol=1e-6)


def test_average_fold_identity():
    """head 输出常量 c 时，重叠平均后每个点都应还原为 c。"""
    decoder = PatchDecoder(context_len=96, patch_len=16, stride=8, d_model=16)
    with torch.no_grad():
        for layer in decoder.head:
            if isinstance(layer, torch.nn.Linear):
                layer.weight.zero_()
                layer.bias.fill_(1.0)
    out = decoder(torch.randn(3, decoder.n_patches, 16))
    torch.testing.assert_close(out, torch.ones(3, 1, 96))


def test_non_overlapping_decoder():
    decoder = PatchDecoder(context_len=96, patch_len=16, stride=16, d_model=12)
    out = decoder(torch.arange(3 * 6 * 16, dtype=torch.float32).reshape(3, 6, 16))
    assert out.shape == (3, 1, 96)
    # 不重叠时等价于拼接
    torch.testing.assert_close(out[:, 0, :], torch.arange(3 * 96, dtype=torch.float32).reshape(3, 96))


def test_reconstruction_loss_and_backward(model):
    from patchtst_anomaly.model import reconstruction_loss

    x = torch.randn(2, 3, 96)
    out = model(x)
    loss, mse = reconstruction_loss(out.reconstruction, x, smoothness_weight=0.1)
    assert loss.item() >= 0 and mse.item() >= 0
    assert loss.item() >= mse.item()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_deterministic_eval(model):
    model.eval()
    x = torch.randn(1, 2, 96)
    with torch.no_grad():
        a = model(x).reconstruction
        b = model(x).reconstruction
    torch.testing.assert_close(a, b)


def test_ema_moves_towards_weights(model):
    ema = ModelEMA(model, decay=0.5)
    before = {k: v.clone() for k, v in ema.shadow.items()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(model)
    moved = [not torch.allclose(before[k], ema.shadow[k]) for k in before if k.startswith("embedding.proj.weight")]
    assert any(moved)
    ema.copy_to(model)
    torch.testing.assert_close(model.embedding.proj.weight, ema.shadow["embedding.proj.weight"])


def test_wrong_input_length_raises(model):
    with pytest.raises(ValueError, match="context_len"):
        model(torch.randn(1, 2, 100))


def test_describe_and_params(model):
    text = model.describe()
    assert "PatchTSTAutoencoder" in text and "params=" in text
    assert model.num_parameters() > 0
