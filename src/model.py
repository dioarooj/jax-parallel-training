"""A small byte-level Transformer encoder for sentence classification, in plain JAX.

No Flax or Haiku: parameters are a nested dict of arrays, which makes it easy
to see (and shard) every weight matrix explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Config:
    vocab: int = 257          # 256 bytes + padding
    max_len: int = 128
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 512
    n_layers: int = 2
    n_classes: int = 7


def _dense(key, fan_in, shape):
    return jax.random.normal(key, shape, jnp.float32) * (fan_in ** -0.5)


def init_params(key, cfg: Config) -> dict:
    keys = jax.random.split(key, 3 + 4 * cfg.n_layers)
    d, h, dh = cfg.d_model, cfg.n_heads, cfg.d_model // cfg.n_heads
    params = {
        "embed": jax.random.normal(keys[0], (cfg.vocab, d)) * 0.02,
        "pos": jax.random.normal(keys[1], (cfg.max_len, d)) * 0.02,
        "head": {"w": _dense(keys[2], d, (d, cfg.n_classes)), "b": jnp.zeros(cfg.n_classes)},
        "layers": [],
    }
    for i in range(cfg.n_layers):
        k = keys[3 + 4 * i: 7 + 4 * i]
        params["layers"].append({
            "ln1": {"g": jnp.ones(d), "b": jnp.zeros(d)},
            # attention weights keep an explicit head axis so they can be sharded by head
            "qkv": _dense(k[0], d, (d, 3, h, dh)),
            "out": _dense(k[1], d, (h, dh, d)),
            "ln2": {"g": jnp.ones(d), "b": jnp.zeros(d)},
            "w1": _dense(k[2], d, (d, cfg.d_ff)),
            "b1": jnp.zeros(cfg.d_ff),
            "w2": _dense(k[3], cfg.d_ff, (cfg.d_ff, d)),
            "b2": jnp.zeros(d),
        })
    return params


def _layer_norm(x, p, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) * jax.lax.rsqrt(var + eps) * p["g"] + p["b"]


def _block(x, mask, p):
    h = _layer_norm(x, p["ln1"])
    q, k, v = jnp.einsum("bld,dthe->tbhle", h, p["qkv"])
    att = jnp.einsum("bhqe,bhke->bhqk", q, k) / jnp.sqrt(q.shape[-1])
    att = jnp.where(mask[:, None, None, :], att, -1e9)
    ctx = jnp.einsum("bhqk,bhke->bhqe", jax.nn.softmax(att, -1), v)
    x = x + jnp.einsum("bhle,hed->bld", ctx, p["out"])
    h = _layer_norm(x, p["ln2"])
    return x + jax.nn.gelu(h @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"]


def forward(params, tokens, remat: bool = False):
    """remat=True recomputes each block's activations in the backward pass
    (activation checkpointing) instead of keeping them in memory."""
    mask = tokens != 0
    x = params["embed"][tokens] + params["pos"][: tokens.shape[1]]
    block = jax.checkpoint(_block) if remat else _block
    for p in params["layers"]:
        x = block(x, mask, p)
    m = mask[..., None].astype(x.dtype)
    pooled = (x * m).sum(1) / jnp.maximum(m.sum(1), 1.0)
    return pooled @ params["head"]["w"] + params["head"]["b"]


def cast(params, dtype):
    """Copy of the parameters in another dtype (for bf16 compute with fp32 master weights)."""
    return jax.tree.map(lambda p: p.astype(dtype), params)


def loss_fn(params, tokens, labels, class_weights, remat: bool = False, compute_dtype=None):
    """Class-weighted cross-entropy. With compute_dtype=jnp.bfloat16 the forward pass
    runs in bf16, while the parameters, gradients and optimizer stay in float32."""
    if compute_dtype is not None:
        params = cast(params, compute_dtype)
    logits = forward(params, tokens, remat).astype(jnp.float32)  # softmax in fp32
    logp = jax.nn.log_softmax(logits)
    nll = -jnp.take_along_axis(logp, labels[:, None], 1)[:, 0]
    w = class_weights[labels]
    return (nll * w).sum() / w.sum()
