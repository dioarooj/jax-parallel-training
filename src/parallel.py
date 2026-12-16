"""Four ways to run the same training step on one or many accelerators.

single        everything on one device (the reference)
dp            data parallel, written with sharding annotations; XLA's SPMD
              partitioner inserts the gradient all-reduce for us
dp_shardmap   data parallel, written by hand with shard_map: every device
              computes local gradients and we call lax.pmean ourselves
dp_tp         2-D mesh: data parallel across one axis and Megatron-style
              tensor parallelism across the other (attention heads and the
              hidden dimension of the feed-forward layer are split)

All four must produce the same parameters after a step, up to float rounding;
tests/test_equivalence.py checks this.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from src.model import forward, loss_fn

STRATEGIES = ("single", "dp", "dp_shardmap", "dp_tp")


def make_mesh(dp: int, tp: int = 1) -> Mesh:
    devices = np.array(jax.devices()[: dp * tp]).reshape(dp, tp)
    return Mesh(devices, ("data", "model"))


def param_specs(params, tensor_parallel: bool):
    """PartitionSpec for every parameter. Without TP everything is replicated."""
    rep = jax.tree.map(lambda _: P(), params)
    if not tensor_parallel:
        return rep
    layers = []
    for _ in params["layers"]:
        layers.append({
            "ln1": {"g": P(), "b": P()},
            "qkv": P(None, None, "model", None),   # split heads
            "out": P("model", None, None),         # row-parallel: partial sums, then all-reduce
            "ln2": {"g": P(), "b": P()},
            "w1": P(None, "model"),                # column-parallel
            "b1": P("model"),
            "w2": P("model", None),                # row-parallel
            "b2": P(),
        })
    return {**rep, "layers": layers}


def _apply(optimizer, params, opt_state, grads):
    updates, opt_state = optimizer.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state


def build(strategy: str, optimizer, params, opt_state, dp: int = 1, tp: int = 1):
    """Place params/opt_state on the mesh and return (step_fn, params, opt_state, put_batch)."""
    if strategy == "single":
        @jax.jit
        def step(params, opt_state, x, y, cw):
            loss, grads = jax.value_and_grad(loss_fn)(params, x, y, cw)
            params, opt_state = _apply(optimizer, params, opt_state, grads)
            return params, opt_state, loss
        return step, params, opt_state, lambda x: jnp.asarray(x)

    use_tp = strategy == "dp_tp"
    if not use_tp:
        tp = 1
    mesh = make_mesh(dp, tp)
    pspecs = param_specs(params, use_tp)
    p_shard = jax.tree.map(lambda s: NamedSharding(mesh, s), pspecs)
    params = jax.device_put(params, p_shard)
    # Adam moments are created from the placed params, so they inherit the same layout.
    opt_state = optimizer.init(params)
    batch_sharding = NamedSharding(mesh, P("data"))
    put_batch = lambda a: jax.device_put(a, batch_sharding)

    if strategy in ("dp", "dp_tp"):
        @partial(jax.jit, donate_argnums=(0, 1))
        def step(params, opt_state, x, y, cw):
            loss, grads = jax.value_and_grad(loss_fn)(params, x, y, cw)
            params, opt_state = _apply(optimizer, params, opt_state, grads)
            params = jax.lax.with_sharding_constraint(params, p_shard)
            return params, opt_state, loss
        return step, params, opt_state, put_batch

    if strategy == "dp_shardmap":
        def local_step(params, x, y, cw):
            # The loss is a class-weighted mean over the *global* batch, so each
            # device divides its local weighted sum by the global weight total.
            den_total = jax.lax.psum(cw[y].sum(), "data")

            def local_loss(p):
                logp = jax.nn.log_softmax(forward(p, x))
                nll = -jnp.take_along_axis(logp, y[:, None], 1)[:, 0]
                return (nll * cw[y]).sum() / den_total

            # Mark the replicated params as device-varying, so the gradient we get
            # back is each device's *local* gradient. Without this, JAX would insert
            # the all-reduce for us during the backward pass, and the psum below
            # would add the gradients a second time.
            local_params = jax.lax.pcast(params, "data", to="varying")
            loss, grads = jax.value_and_grad(local_loss)(local_params)
            # the one collective of data parallelism: sum gradients over devices
            return jax.lax.psum(grads, "data"), jax.lax.psum(loss, "data")

        sharded = jax.shard_map(local_step, mesh=mesh,
                                in_specs=(P(), P("data"), P("data"), P()),
                                out_specs=(P(), P()))

        @partial(jax.jit, donate_argnums=(0, 1))
        def step(params, opt_state, x, y, cw):
            grads, loss = sharded(params, x, y, cw)
            params, opt_state = _apply(optimizer, params, opt_state, grads)
            return params, opt_state, loss
        return step, params, opt_state, put_batch

    raise ValueError(strategy)
