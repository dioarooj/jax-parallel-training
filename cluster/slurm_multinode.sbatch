#!/bin/bash
# Multi-node data/tensor-parallel training on a SLURM GPU cluster.
# One process per node; each process drives all GPUs on its node.
# jax.distributed.initialize() picks up the coordinator address and ranks
# from the SLURM environment, so no extra arguments are needed.
#
#   sbatch cluster/slurm_multinode.sbatch
#
#SBATCH --job-name=jax-dp-tp
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
mkdir -p logs
# module load cuda python   # adapt to your cluster
source .venv/bin/activate

# 2 nodes x 4 GPUs = 8 devices: 4-way data parallel x 2-way tensor parallel.
# Keep tensor parallelism inside a node (fast NVLink), data parallelism across nodes.
srun python -m src.train --distributed --strategy dp_tp --tp 2 --steps 2000 --batch 512
