# JAX Parallel Training: data and tensor parallelism from first principles

How do you train one model on many GPUs? This repo trains a small Transformer with four strategies, in plain JAX (no Flax), and checks two things that matter on a real GPU cluster:

1. **Correctness.** Every strategy must produce the same weights as training on one device. A test suite proves it on 2, 4 and 8 devices.
2. **Communication.** How many bytes each strategy has to move between devices per step, read directly from the compiled XLA program.

Everything runs on a laptop: JAX can split a CPU into 8 simulated devices, and the same code runs unchanged on GPUs and multi-node SLURM clusters.

| Strategy | Idea | How it is written |
|---|---|---|
| `single` | one device, the reference | `jax.jit` |
| `dp` | data parallel: each device gets a slice of the batch, gradients are averaged | sharding annotations only; XLA inserts the all-reduce |
| `dp_shardmap` | the same, by hand | `jax.shard_map` + `lax.psum` on the gradients |
| `dp_tp` | 2-D mesh: data parallel × Megatron-style tensor parallel | attention heads and the feed-forward hidden layer are split across the `model` axis |

The task is real: classifying the **dialogue act** of chat messages (greeting, question, emotion, ...) from the [NPS Chat Corpus](https://faculty.nps.edu/cmartell/NPSChat.htm), with a byte-level Transformer, so there is no tokenizer to install.

## Results

All numbers below were measured on CPU with 8 simulated devices (`SIM_DEVICES=8`). They show correctness and communication volume, which do not depend on the hardware. They are **not** GPU speed numbers; for those, run [`notebooks/gpu_benchmark.ipynb`](notebooks/gpu_benchmark.ipynb) on a GPU (see below).

### 1. Every strategy computes the same update

`tests/test_equivalence.py` trains for 3 steps with each strategy and mesh shape and compares the loss and every parameter with single-device training, once with SGD and once with AdamW.

```
SIM_DEVICES=8 python -m pytest -q tests
17 passed
```

SGD is in the test on purpose. My first hand-written `shard_map` version summed the gradients over devices **twice** (once implicitly, because JAX's backward pass already reduces gradients of replicated parameters, and once by my explicit `psum`). With AdamW alone the test still passed, because Adam divides by the gradient's magnitude and so ignores a constant factor of 8. SGD exposed the bug. The fix is to mark the parameters as device-varying with `lax.pcast(..., to="varying")` before taking the gradient, so the explicit `psum` is the only reduction.

### 2. Communication per training step

Model: 2 layers, d_model 128, 4 heads, 438,414 parameters (1.75 MB in float32). Global batch 128, sequence length 64. Bytes = total size of the arrays passed to collective ops in the compiled step, per device (`python -m src.comm_report`).

| Strategy | Mesh (data × model) | All-reduce ops | MB per step |
|---|---|---|---|
| single | 1 × 1 | 0 | 0 |
| dp | 8 × 1 | 2 | 1.75 |
| dp_shardmap | 8 × 1 | 2 | 1.75 |
| dp_tp | 4 × 2 | 10 | 9.35 |
| dp_tp | 2 × 4 | 10 | 17.35 |

- **Data parallelism moves exactly one copy of the gradients**: 1.75 MB, the size of the model. XLA fuses all 24 gradient arrays into 2 all-reduces, and the hand-written `shard_map` version compiles to the same program.
- **Tensor parallelism moves activations instead.** Each Transformer layer needs an all-reduce after the attention output and after the feed-forward layer, in the forward and the backward pass. Their size is (batch per data replica) × sequence length × d_model, so going from 4×2 to 2×4 doubles the batch per replica and almost doubles the traffic.
- For a model this small, tensor parallelism is a bad trade: 5 to 10 times more communication for weights that fit easily on one device. It pays off only when the parameters (and optimizer state) are much larger than the activations, which is why large models combine it with data parallelism and keep it inside a node, on fast NVLink.

### 3. Training

800 steps, global batch 128, AdamW with warm-up and cosine decay. Test set: 3 held-out chat sessions (1,370 posts, 14 classes).

| Strategy | Mesh (data × model) | Loss at step 250 / 500 / 750 / 800 | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| single | 1 × 1 | 0.5358 / 0.1396 / 0.0718 / 0.0542 | 0.737 | 0.499 |
| dp | 8 × 1 | 0.5358 / 0.1397 / 0.0718 / 0.0542 | 0.737 | 0.498 |
| dp_shardmap | 8 × 1 | 0.5358 / 0.1398 / 0.0718 / 0.0542 | 0.737 | 0.499 |
| dp_tp | 4 × 2 | 0.5358 / 0.1397 / 0.0718 / 0.0542 | 0.737 | 0.499 |

The four training curves agree to the fourth decimal over 800 steps, so the parallel versions are the same training run split differently. The model itself is small and overfits (training loss 0.05); for comparison, a linear SVM on word and character n-grams reaches about 0.58 macro-F1 on this corpus (leave-one-session-out, a different split), so this Transformer is a test bed for parallelism, not a state-of-the-art tagger.

## Run it

```bash
pip install -r requirements.txt

SIM_DEVICES=8 python -m pytest -q tests                      # correctness, 8 simulated devices
SIM_DEVICES=8 python -m src.comm_report                      # communication table
SIM_DEVICES=8 python -m src.train --strategy dp_tp --tp 2    # train with a 4 x 2 mesh
SIM_DEVICES=8 python -m src.benchmark                        # time every strategy
```

On a machine with GPUs, drop `SIM_DEVICES` and JAX uses all visible GPUs.

### On a free GPU

[`notebooks/gpu_benchmark.ipynb`](notebooks/gpu_benchmark.ipynb) is self-contained (it writes the source files itself). On Kaggle, choose the *GPU T4 x2* accelerator to get two real GPUs; Colab gives one. It runs the tests, the benchmark and a training run, and prints the result JSON. Regenerate it after changing `src/` with `python tools/make_notebook.py`.

### On a cluster

`cluster/slurm_multinode.sbatch` launches one process per node with `srun`; `jax.distributed.initialize()` reads the node list and ranks from SLURM, and the mesh then spans all GPUs of all nodes. `cluster/two_process_local.sh` tests this multi-process path on one machine (two processes with 4 simulated devices each, 8 global devices).

## Repository layout

```
src/model.py         byte-level Transformer encoder, parameters as a plain dict
src/parallel.py      the four strategies and the parameter sharding specs
src/train.py         training on NPS Chat with any strategy (also multi-node)
src/comm_report.py   counts collectives and bytes in the compiled HLO
src/benchmark.py     throughput of every strategy on the visible devices
src/simdevices.py    SIM_DEVICES=N fakes N devices on a CPU
src/data.py, nps.py  NPS Chat loading and byte encoding
tests/               equivalence tests
cluster/             SLURM and local multi-process launch scripts
notebooks/           GPU notebook for Kaggle / Colab
results/             JSON outputs
```

## Limitations and next steps

- Byte counts are array sizes at the collective ops, not bytes on the wire: a ring all-reduce over *n* devices sends about 2(n−1)/n times that per device.
- Simulated CPU devices share the same cores and memory, so wall-clock times from them say nothing about GPU scaling.
- Next: add FSDP / ZeRO-style sharding of parameters and optimizer state over the data axis (all-gather + reduce-scatter instead of all-reduce), sequence parallelism for long inputs, and mixed precision (bf16), then measure all of them on real multi-GPU hardware.

## Licence

MIT
