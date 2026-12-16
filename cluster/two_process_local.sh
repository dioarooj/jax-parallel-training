#!/bin/bash
# Run the multi-process (multi-host) code path on a single machine:
# two processes, each pretending to be a "node" with 4 simulated CPU devices.
# Useful for testing jax.distributed.initialize() without a cluster.
set -euo pipefail
export SIM_DEVICES=4
for rank in 0 1; do
  JAX_PLATFORMS=cpu python -c "
import src.simdevices, jax
jax.distributed.initialize(coordinator_address='localhost:12355', num_processes=2, process_id=$rank)
print(f'process {jax.process_index()}: {jax.local_device_count()} local / {jax.device_count()} global devices')
" &
done
wait
