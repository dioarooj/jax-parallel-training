"""Measure training throughput of every strategy that fits on the visible devices.

    python -m src.benchmark                    # real GPUs (e.g. Kaggle's 2x T4)
    SIM_DEVICES=8 python -m src.benchmark      # simulated CPU devices (correctness, not speed)

Writes results/benchmark_<platform>_<n>dev.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import src.simdevices  # noqa: F401  (must come before jax)

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.model import Config, init_params
from src.parallel import build


def configs(n, n_heads):
    out = [("single", 1, 1)]
    if n > 1:
        out += [("dp", n, 1), ("dp_shardmap", n, 1), ("zero1", n, 1), ("fsdp", n, 1)]
        tp = 2
        while tp <= min(n, n_heads):
            out.append(("dp_tp", n // tp, tp))
            tp *= 2
    return out


def time_steps(step, params, state, put, cfg, batch, steps):
    rng = np.random.default_rng(0)
    x = put(rng.integers(1, 257, (batch, cfg.max_len)).astype(np.int32))
    y = put(rng.integers(0, cfg.n_classes, batch).astype(np.int32))
    cw = jnp.ones(cfg.n_classes)
    t0 = time.perf_counter()
    params, state, loss = step(params, state, x, y, cw)
    loss.block_until_ready()
    compile_s = time.perf_counter() - t0
    for _ in range(5):  # warm-up
        params, state, loss = step(params, state, x, y, cw)
    loss.block_until_ready()
    t0 = time.perf_counter()
    for _ in range(steps):
        params, state, loss = step(params, state, x, y, cw)
    loss.block_until_ready()
    dt = time.perf_counter() - t0
    return compile_s, dt / steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=256, help="global batch size")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    a = ap.parse_args()

    cfg = Config(d_model=a.d_model, d_ff=4 * a.d_model, n_layers=a.layers, n_heads=8)
    n = jax.device_count()
    dev = jax.devices()[0]
    info = {"platform": dev.platform, "device_kind": dev.device_kind, "devices": n,
            "jax": jax.__version__, "global_batch": a.batch, "timed_steps": a.steps,
            "model": {"d_model": cfg.d_model, "layers": cfg.n_layers, "heads": cfg.n_heads,
                      "parameters": int(sum(x.size for x in jax.tree.leaves(init_params(jax.random.key(0), cfg))))},
            "runs": []}
    print(f"{n} x {dev.device_kind} ({dev.platform}), {info['model']['parameters']:,} parameters")
    base = None
    for strategy, dp, tp in configs(n, cfg.n_heads):
        params = init_params(jax.random.key(0), cfg)
        opt = optax.adamw(1e-3)
        step, params, state, put = build(strategy, opt, params, opt.init(params), dp, tp)
        compile_s, step_s = time_steps(step, params, state, put, cfg, a.batch, a.steps)
        ex_s = a.batch / step_s
        base = base or ex_s
        info["runs"].append({"strategy": strategy, "dp": dp, "tp": tp, "compile_s": round(compile_s, 2),
                             "step_ms": round(step_s * 1e3, 2), "examples_per_s": round(ex_s, 1),
                             "speedup_vs_single": round(ex_s / base, 2)})
        print(f"{strategy:12s} dp={dp} tp={tp}  {step_s * 1e3:8.2f} ms/step  {ex_s:9.1f} ex/s  x{ex_s / base:.2f}")
    Path("results").mkdir(exist_ok=True)
    Path(f"results/benchmark_{dev.platform}_{n}dev.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
