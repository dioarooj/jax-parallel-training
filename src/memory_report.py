"""Memory and communication per device for every strategy, precision and
activation-checkpointing setting, read from the compiled XLA program.

Memory is split into what a device keeps between steps (weights and AdamW
state, measured from the actual shards) and what a step needs while it runs
(XLA's temporary buffers: activations, gradients, gathered weights). Both are
exact for the compiled program, so they can be measured on a CPU with
simulated devices; only wall-clock time needs real GPUs.

    SIM_DEVICES=8 python -m src.memory_report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import src.simdevices  # noqa: F401  (must come before jax)

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.comm_report import collectives
from src.model import Config, init_params
from src.parallel import build, per_device_bytes


def measure(cfg, strategy, dp, tp, precision, remat, batch):
    params = init_params(jax.random.key(0), cfg)
    opt = optax.adamw(1e-3)
    step, params, state, put = build(strategy, opt, params, opt.init(params), dp, tp,
                                     precision=precision, remat=remat)
    x = np.ones((batch, cfg.max_len), np.int32)
    y = np.zeros(batch, np.int32)
    compiled = step.lower(params, state, put(x), put(y), jnp.ones(cfg.n_classes)).compile()
    mem = compiled.memory_analysis()
    c = collectives(compiled.as_text())
    return {
        "strategy": strategy, "dp": dp, "tp": tp, "precision": precision, "remat": remat,
        "weights_mb": round(per_device_bytes(params) / 1e6, 3),
        "adam_state_mb": round(per_device_bytes(state) / 1e6, 3),
        "temp_mb": round(mem.temp_size_in_bytes / 1e6, 2),
        "comm_mb": round(sum(v["bytes"] for v in c.values()) / 1e6, 3),
        "collectives": {k: v["count"] for k, v in c.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256, help="global batch")
    a = ap.parse_args()
    cfg = Config(d_model=a.d_model, d_ff=4 * a.d_model, n_layers=a.layers, n_heads=8)
    n = jax.device_count()
    n_params = sum(x.size for x in jax.tree.leaves(init_params(jax.random.key(0), cfg)))
    runs = [("single", 1, 1), ("dp", n, 1), ("zero1", n, 1), ("fsdp", n, 1), ("dp_tp", n // 2, 2)]
    report = {"devices": n, "parameters": int(n_params), "global_batch": a.batch,
              "model": {"d_model": cfg.d_model, "layers": cfg.n_layers, "heads": cfg.n_heads}, "runs": []}
    print(f"{n_params:,} parameters, global batch {a.batch}, {n} devices")
    print(f"{'strategy':8s} {'prec':5s} {'remat':5s} {'weights':>8s} {'adam':>8s} {'temp':>8s} {'comm':>8s}  (MB per device)")
    for strategy, dp, tp in runs:
        for precision in ("fp32", "bf16"):
            for remat in (False, True):
                r = measure(cfg, strategy, dp, tp, precision, remat, a.batch)
                report["runs"].append(r)
                print(f"{strategy:8s} {precision:5s} {str(remat):5s} {r['weights_mb']:8.2f} {r['adam_state_mb']:8.2f} "
                      f"{r['temp_mb']:8.2f} {r['comm_mb']:8.2f}  {r['collectives']}", flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/memory_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
