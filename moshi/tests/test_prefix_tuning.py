from pathlib import Path

import torch

from moshi.models.lm import LMModel
from moshi.models.prefix_tuning import attach_prefix, load_prefix, prefix_parameters, save_prefix


def small_moshi():
    torch.manual_seed(42)
    return LMModel(
        delays=[0, 0, 1, 0, 1], n_q=4, dep_q=2, card=32, text_card=48,
        dim=16, num_heads=2, num_layers=2, hidden_scale=1,
        context=4, positional_embedding="rope",
        depformer_dim=16, depformer_dim_feedforward=32,
        depformer_num_heads=2, depformer_num_layers=1, depformer_context=2,
        depformer_multi_linear=True, depformer_weights_per_step=True, depformer_gating="silu",
    ).eval()


def test_prefix_streaming_after_cache_wrap():
    model = small_moshi()
    attach_prefix(model, 3, [1])
    values = torch.randn(1, 11, 16)
    expected = model.transformer(values)
    with model.transformer.streaming(1):
        actual = torch.cat([model.transformer(frame) for frame in values.split(1, dim=1)], dim=1)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_prefix_gradients_and_adapter_roundtrip(tmp_path: Path):
    model = small_moshi()
    attach_prefix(model, 3, [1])
    model.transformer.checkpointing = True
    codes = torch.randint(0, 32, (2, 5, 8))
    out = model(codes)
    loss = out.text_logits.square().mean()
    loss.backward()
    assert set(name for name, p in model.named_parameters() if p.requires_grad) == set(prefix_parameters(model))
    for name, parameter in model.named_parameters():
        if ".kv_prefix." in name:
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0
        else:
            assert parameter.grad is None
    adapter = tmp_path / "prefix.safetensors"
    save_prefix(model, adapter, base_sha256="test")
    restored = small_moshi()
    load_prefix(restored, adapter, base_sha256="test")
    torch.testing.assert_close(restored(codes).text_logits, out.text_logits)
