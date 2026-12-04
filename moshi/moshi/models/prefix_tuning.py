"""Trainable post-RoPE key/value prefixes for Moshi's temporal self-attention."""

from pathlib import Path
import json

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn


class KVPrefix(nn.Module):
    def __init__(self, heads, length, head_dim, device, key_std, value_std):
        super().__init__()
        self.length = length
        shape = (heads, length, head_dim)
        self.key = nn.Parameter(torch.empty(shape, device=device, dtype=torch.float32))
        self.value = nn.Parameter(torch.empty_like(self.key))
        nn.init.normal_(self.key, std=key_std)
        nn.init.normal_(self.value, std=value_std)

    def forward(self, dtype, batch):
        return tuple(
            tensor.to(dtype=dtype).unsqueeze(0).expand(batch, -1, -1, -1)
            for tensor in (self.key, self.value)
        )


def attach_prefix(model, length, layers, key_std=0.02, value_std=0.002):
    """Attach one prefix per selected temporal layer and freeze the checkpoint."""
    layers = tuple(layers)
    if length < 1 or not layers or len(layers) != len(set(layers)):
        raise ValueError("Specify a positive prefix length and unique temporal layers")
    temporal = model.transformer.layers
    if min(layers) < 0 or max(layers) >= len(temporal):
        raise ValueError(f"Layer indices must be within [0, {len(temporal) - 1}]")
    if any(hasattr(layer.self_attn, "kv_prefix") for layer in temporal):
        raise ValueError("A prefix is already attached")
    attentions = [temporal[i].self_attn for i in layers]
    if any(attn.cross_attention or not attn.causal for attn in attentions):
        raise ValueError("Prefix Tuning requires causal temporal self-attention")
    model.requires_grad_(False)
    for attn in attentions:
        attn.kv_prefix = KVPrefix(
            attn.num_heads // attn.kv_repeat, length, attn.embed_dim // attn.num_heads,
            model.device, key_std, value_std,
        )


def prefix_parameters(model):
    return {name: param for name, param in model.named_parameters() if ".kv_prefix." in name}


def save_prefix(model, path, *, base_sha256):
    path = Path(path)
    layers = [
        index for index, layer in enumerate(model.transformer.layers)
        if hasattr(layer.self_attn, "kv_prefix")
    ]
    metadata = {
        "format": "moshi-temporal-kv-v1",
        "layers": json.dumps(layers),
        "length": str(model.transformer.layers[layers[0]].self_attn.kv_prefix.length),
        "base_sha256": base_sha256,
    }
    temporary = path.with_suffix(".tmp")
    save_file({name: param.detach().cpu() for name, param in prefix_parameters(model).items()},
              str(temporary), metadata=metadata)
    temporary.replace(path)


def load_prefix(model, path, *, base_sha256):
    with safe_open(str(path), framework="pt", device="cpu") as adapter:
        metadata = adapter.metadata() or {}
        if metadata.get("format") != "moshi-temporal-kv-v1":
            raise ValueError("Unsupported Moshi prefix adapter format")
        if metadata.get("base_sha256") != base_sha256:
            raise ValueError("Prefix adapter was trained on a different checkpoint")
        attach_prefix(model, int(metadata["length"]), json.loads(metadata["layers"]))
        parameters = prefix_parameters(model)
        if set(parameters) != set(adapter.keys()):
            raise ValueError("Prefix adapter tensors do not match the declared layers")
        with torch.no_grad():
            for name, param in parameters.items():
                value = adapter.get_tensor(name)
                if value.shape != param.shape:
                    raise ValueError(f"Invalid prefix tensor shape for {name}")
                param.copy_(value)
