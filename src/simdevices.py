"""Optionally fake several XLA devices on a CPU-only machine.

Import this module *before* jax. If SIM_DEVICES=N is set and no GPU/TPU is
present, JAX will see N CPU devices, so every sharding strategy can be run
and tested on a laptop exactly as it would run on N GPUs.
"""
import os

n = os.environ.get("SIM_DEVICES")
if n:
    flag = f"--xla_force_host_platform_device_count={int(n)}"
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " " + flag).strip()
