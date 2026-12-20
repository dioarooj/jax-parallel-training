"""Count the communication XLA inserts for each strategy.

Compiles one training step per strategy and mesh shape, then scans the
optimized HLO for collective ops and the size of the arrays they move. This
is the cost that decides how a job scales on a real GPU cluster, and it can be
measured exactly on a CPU with simulated devices.

    SIM_DEVICES=8 python -m src.comm_report
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import src.simdevices  # noqa: F401  (must come before jax)

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.model import Config, init_params
from src.parallel import build

COLLECTIVES = ("all-reduce", "all-gather", "reduce-scatter", "collective-permute", "all-to-all")
BYTES = {"f32": 4, "bf16": 2, "f16": 2, "s32": 4, "u32": 4, "pred": 1, "s8": 1, "u8": 1}
# e.g.  %all-reduce.3 = (f32[128,512]{1,0}, f32[512]{0}) all-reduce(...)
LINE = re.compile(r"=\s*(.+?)\s+(" + "|".join(COLLECTIVES) + r")(?:-start)?\(")
SHAPE = re.compile(r"(\w+)\[([\d,]*)\]")


def collectives(hlo: str) -> dict:
    out = defaultdict(lambda: {"count": 0, "bytes": 0})
    for m in LINE.finditer(hlo):
        types, op = m.group(1), m.group(2)
        size = 0
        for dt, dims in SHAPE.findall(types):
            if dt in BYTES:
                size += BYTES[dt] * int(np.prod([int(d) for d in dims.split(",") if d] or [1]))
        out[op]["count"] += 1
        out[op]["bytes"] += size
    return dict(out)


def main():
    cfg = Config()
    n = jax.device_count()
    params0 = init_params(jax.random.key(0), cfg)
    n_params = sum(x.size for x in jax.tree.leaves(params0))
    batch = 128
    x = np.ones((batch, cfg.max_len), np.int32)
    y = np.zeros(batch, np.int32)
    cw = jnp.ones(cfg.n_classes)
    opt = optax.adamw(1e-3)
    configs = [("single", 1, 1), ("dp", n, 1), ("dp_shardmap", n, 1), ("zero1", n, 1), ("fsdp", n, 1)]
    tp = 2
    while tp <= min(n, cfg.n_heads):  # attention heads are split, so tp <= n_heads
        configs.append(("dp_tp", n // tp, tp))
        tp *= 2
    report = {"devices": n, "parameters": int(n_params), "param_bytes_f32": int(n_params * 4),
              "global_batch": batch, "runs": []}
    for strategy, dp, tp in configs:
        params = init_params(jax.random.key(0), cfg)
        step, params, state, put = build(strategy, opt, params, opt.init(params), dp, tp)
        hlo = step.lower(params, state, put(x), put(y), cw).compile().as_text()
        c = collectives(hlo)
        total = sum(v["bytes"] for v in c.values())
        report["runs"].append({"strategy": strategy, "dp": dp, "tp": tp, "collectives": c,
                               "total_bytes_per_device": total})
        print(f"{strategy:12s} dp={dp} tp={tp}  {total / 1e6:7.3f} MB/step  " +
              ", ".join(f"{k}: {v['count']}" for k, v in c.items()))
    Path("results").mkdir(exist_ok=True)
    Path("results/comm_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
