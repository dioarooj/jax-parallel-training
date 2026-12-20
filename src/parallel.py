"""Four ways to run the same training step on one or many accelerators.

single        everything on one device (the reference)
dp            data parallel, written with sharding annotations; XLA's SPMD
              partitioner inserts the gradient all-reduce for us
dp_shardmap   data parallel, written by hand with shard_map: every device
              computes local gradients and we call lax.pmean ourselves
dp_tp         2-D mesh: data parallel across one axis and Megatron-style
              tensor parallelism across the other (attention heads and the
              hidden dimension of the feed-forward layer are split)
zero1         data parallel, but the AdamW state (two moments per weight) is
              split across devices instead of copied (ZeRO stage 1)
fsdp          fully sharded data parallel (ZeRO stage 3): weights and AdamW
              state are split across devices; each layer's weights are
              all-gathered when needed and gradients are reduce-scattered

Every strategy also takes precision="bf16" (bf16 compute, fp32 master weights)
and remat=True (activation checkpointing).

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

from src.model import cast, forward, loss_fn

STRATEGIES = ("single", "dp", "dp_shardmap", "dp_tp", "zero1", "fsdp")
PRECISIONS = {"fp32": None, "bf16": jnp.bfloat16}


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


def fsdp_specs(params, n: int):
    """Split every array along its largest dimension that divides evenly by n.
    Arrays with no such dimension (a few small biases) stay replicated."""
    def spec(a):
        dims = [i for i, d in enumerate(a.shape) if d % n == 0 and d >= n]
        if not dims:
            return P()
        best = max(dims, key=lambda i: a.shape[i])
        return P(*[("data" if i == best else None) for i in range(a.ndim)])
    return jax.tree.map(spec, params)


def per_device_bytes(tree) -> int:
    """Bytes that one device actually holds for a (possibly sharded) pytree."""
    total = 0
    for a in jax.tree.leaves(tree):
        if hasattr(a, "addressable_shards"):
            total += a.addressable_shards[0].data.nbytes
        else:
            total += np.asarray(a).nbytes
    return total


def _apply(optimizer, params, opt_state, grads):
    updates, opt_state = optimizer.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state


def build(strategy: str, optimizer, params, opt_state, dp: int = 1, tp: int = 1,
          precision: str = "fp32", remat: bool = False):
    """Place params/opt_state on the mesh and return (step_fn, params, opt_state, put_batch)."""
    loss = partial(loss_fn, remat=remat, compute_dtype=PRECISIONS[precision])
    if strategy == "single":
        @jax.jit
        def step(params, opt_state, x, y, cw):
            loss_val, grads = jax.value_and_grad(loss)(params, x, y, cw)
            params, opt_state = _apply(optimizer, params, opt_state, grads)
            return params, opt_state, loss_val
        return step, params, opt_state, lambda x: jnp.asarray(x)

    if strategy in ("zero1", "fsdp"):
        mesh = make_mesh(dp, 1)
        sharded = jax.tree.map(lambda s: NamedSharding(mesh, s), fsdp_specs(params, dp))
        replicated = jax.tree.map(lambda _: NamedSharding(mesh, P()), params)
        # AdamW moments are created from a sharded copy, so they are split in both cases.
        opt_state = optimizer.init(jax.device_put(params, sharded))
        # scalars such as Adam's step count are created on one device: replicate them
        o_shard = jax.tree.map(lambda a: a.sharding if isinstance(a.sharding, NamedSharding)
                               else NamedSharding(mesh, P()), opt_state)
        opt_state = jax.device_put(opt_state, o_shard)
        p_shard = sharded if strategy == "fsdp" else replicated
        params = jax.device_put(params, p_shard)
        batch_sharding = NamedSharding(mesh, P("data"))

        compute_dtype = PRECISIONS[precision]

        def sharded_loss(p, x, y, cw):
            if strategy == "fsdp":
                # Gather the full weights right before they are used. Casting to bf16
                # first means the all-gather moves half the bytes. The backward pass of
                # this gather is a reduce-scatter of the gradients.
                if compute_dtype is not None:
                    # the barrier stops XLA from moving the cast after the gather. (XLA's CPU
                    # backend still upcasts every bf16 collective to f32; GPUs keep bf16.)
                    p = jax.lax.optimization_barrier(cast(p, compute_dtype))
                p = jax.lax.with_sharding_constraint(p, replicated)
                return loss_fn(p, x, y, cw, remat=remat)
            return loss(p, x, y, cw)

        @partial(jax.jit, donate_argnums=(0, 1))
        def step(params, opt_state, x, y, cw):
            loss_val, grads = jax.value_and_grad(sharded_loss)(params, x, y, cw)
            # gradients only need to exist in the same layout as the optimizer state,
            # so XLA can reduce-scatter them instead of all-reducing
            grads = jax.lax.with_sharding_constraint(grads, sharded)
            params, opt_state = _apply(optimizer, params, opt_state, grads)
            params = jax.lax.with_sharding_constraint(params, p_shard)
            opt_state = jax.lax.with_sharding_constraint(opt_state, o_shard)
            return params, opt_state, loss_val
        return step, params, opt_state, lambda a: jax.device_put(a, batch_sharding)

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
            loss_val, grads = jax.value_and_grad(loss)(params, x, y, cw)
            params, opt_state = _apply(optimizer, params, opt_state, grads)
            params = jax.lax.with_sharding_constraint(params, p_shard)
            return params, opt_state, loss_val
        return step, params, opt_state, put_batch

    if strategy == "dp_shardmap":
        def local_step(params, x, y, cw):
            # The loss is a class-weighted mean over the *global* batch, so each
            # device divides its local weighted sum by the global weight total.
            den_total = jax.lax.psum(cw[y].sum(), "data")

            def local_loss(p):
                if PRECISIONS[precision] is not None:
                    p = cast(p, PRECISIONS[precision])
                logp = jax.nn.log_softmax(forward(p, x, remat).astype(jnp.float32))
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
