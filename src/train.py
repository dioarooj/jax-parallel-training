"""Train the byte-level Transformer on GoEmotions (7 emotion classes) with any strategy.

    SIM_DEVICES=8 python -m src.train --strategy dp_tp --dp 4 --tp 2
    python -m src.train --strategy dp --dp 8          # on a machine with 8 GPUs

On a multi-node cluster, call with --distributed (see cluster/).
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
from sklearn.metrics import accuracy_score, f1_score

from src.data import load
from src.model import Config, forward, init_params
from src.parallel import STRATEGIES, build


def evaluate(params, x, y, batch=512):
    fwd = jax.jit(forward)
    preds = np.concatenate([np.asarray(fwd(params, x[i:i + batch])).argmax(-1)
                            for i in range(0, len(x), batch)])
    return {"accuracy": round(float(accuracy_score(y, preds)), 4),
            "macro_f1": round(float(f1_score(y, preds, average="macro", zero_division=0)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", choices=STRATEGIES, default="dp")
    ap.add_argument("--dp", type=int, default=None, help="data-parallel size (default: all devices / tp)")
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel size (dp_tp only)")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=128, help="global batch size")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--remat", action="store_true", help="activation checkpointing")
    ap.add_argument("--distributed", action="store_true", help="call jax.distributed.initialize()")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    if a.distributed:
        jax.distributed.initialize()  # reads coordinator/rank from SLURM or env vars
    dp = a.dp or (jax.device_count() // a.tp if a.strategy != "single" else 1)
    if a.strategy == "single":
        dp, a.tp = 1, 1
    assert a.batch % dp == 0, "global batch must divide evenly over data-parallel devices"

    (xtr, ytr), (xte, yte), labels = load()
    cfg = Config(n_classes=len(labels))
    counts = np.bincount(ytr, minlength=len(labels))
    cw = jnp.asarray((counts.sum() / (len(labels) * np.maximum(counts, 1))) ** 0.5, jnp.float32)

    sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, 100, a.steps, a.lr * 0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.01))
    params = init_params(jax.random.key(a.seed), cfg)
    step, params, state, put = build(a.strategy, opt, params, opt.init(params), dp, a.tp,
                                     precision=a.precision, remat=a.remat)

    rng = np.random.default_rng(a.seed)
    log, t0, t_compiled = [], time.perf_counter(), None
    for s in range(1, a.steps + 1):
        idx = rng.integers(0, len(xtr), a.batch)
        params, state, loss = step(params, state, put(xtr[idx]), put(ytr[idx]), cw)
        if s == 1:
            loss.block_until_ready()
            t_compiled = time.perf_counter()
        if s % 250 == 0 or s == a.steps:
            log.append({"step": s, "loss": round(float(loss), 4)})
            print(f"step {s:5d}  loss {float(loss):.4f}", flush=True)
    jax.block_until_ready(params)
    t1 = time.perf_counter()

    params = jax.device_get(params)
    result = {
        "strategy": a.strategy, "dp": dp, "tp": a.tp, "precision": a.precision, "remat": a.remat, "devices": jax.device_count(),
        "platform": jax.devices()[0].platform, "steps": a.steps, "global_batch": a.batch,
        "compile_s": round(t_compiled - t0, 2),
        "examples_per_s": round(a.batch * (a.steps - 1) / (t1 - t_compiled), 1),
        "test": evaluate(params, xte, yte), "loss_log": log,
    }
    print(json.dumps({k: v for k, v in result.items() if k != "loss_log"}, indent=2))
    if jax.process_index() == 0:
        out = Path(a.out); out.mkdir(exist_ok=True)
        (out / f"train_{a.strategy}_dp{dp}_tp{a.tp}{'_bf16' if a.precision == 'bf16' else ''}{'_remat' if a.remat else ''}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
