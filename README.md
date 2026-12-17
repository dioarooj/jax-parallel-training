# Emotion recognition on many devices: data and tensor parallelism in JAX

Emotion models for dialogue systems and social robots keep getting bigger, and training them means spreading one model over many GPUs. This repo trains a byte-level Transformer that recognises **emotion in text** (Ekman's six basic emotions plus neutral, on GoEmotions) with four parallel strategies, written in plain JAX (no Flax), and checks two things that matter on a real GPU cluster:

1. **Correctness.** Every strategy must produce the same weights as training on one device. A test suite proves it on 2, 4 and 8 devices.
2. **Communication.** How many bytes each strategy has to move between devices per step, read directly from the compiled XLA program.

Everything runs on a laptop: JAX can split a CPU into 8 simulated devices, and the same code runs unchanged on GPUs and multi-node SLURM clusters.

| Strategy | Idea | How it is written |
|---|---|---|
| `single` | one device, the reference | `jax.jit` |
| `dp` | data parallel: each device gets a slice of the batch, gradients are averaged | sharding annotations only; XLA inserts the all-reduce |
| `dp_shardmap` | the same, by hand | `jax.shard_map` + `lax.psum` on the gradients |
| `dp_tp` | 2-D mesh: data parallel × Megatron-style tensor parallel | attention heads and the feed-forward hidden layer are split across the `model` axis |

**Data.** [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) (Demszky et al., 2020): 58k Reddit comments labelled with 27 emotions. Using the authors' Ekman mapping, labels are collapsed to anger, disgust, fear, joy, sadness, surprise and neutral, and comments whose labels span more than one of these are dropped. That leaves 39,555 training and 4,968 test comments, the same 7-class setup as my [emotion-in-dialogue](https://github.com/dioarooj/emotion-in-dialogue) project. The model reads UTF-8 bytes (first 128 bytes of each comment), so there is no tokenizer to install, and the data downloads automatically on first use.

## Results

All numbers below were measured on CPU with 8 simulated devices (`SIM_DEVICES=8`). They show correctness and communication volume, which do not depend on the hardware. They are **not** GPU speed numbers; section 4 has measurements on a real GPU.

### 1. Every strategy computes the same update

`tests/test_equivalence.py` trains for 3 steps with each strategy and mesh shape and compares the loss and every parameter with single-device training, once with SGD and once with AdamW.

```
SIM_DEVICES=8 python -m pytest -q tests
17 passed
```

SGD is in the test on purpose. My first hand-written `shard_map` version summed the gradients over devices **twice** (once implicitly, because JAX's backward pass already reduces gradients of replicated parameters, and once by my explicit `psum`). With AdamW alone the test still passed, because Adam divides by the gradient's magnitude and so ignores a constant factor of 8. SGD exposed the bug. The fix is to mark the parameters as device-varying with `lax.pcast(..., to="varying")` before taking the gradient, so the explicit `psum` is the only reduction.

### 2. Communication per training step

Model: 2 layers, d_model 128, 4 heads, 445,703 parameters (1.78 MB in float32). Global batch 128, sequence length 128 bytes. Bytes = total size of the arrays passed to collective ops in the compiled step, per device (`python -m src.comm_report`).

| Strategy | Mesh (data × model) | All-reduce ops | MB per step |
|---|---|---|---|
| single | 1 × 1 | 0 | 0 |
| dp | 8 × 1 | 2 | 1.78 |
| dp_shardmap | 8 × 1 | 2 | 1.78 |
| dp_tp | 4 × 2 | 10 | 17.77 |
| dp_tp | 2 × 4 | 10 | 34.16 |

- **Data parallelism moves exactly one copy of the gradients**: 1.78 MB, the size of the model. XLA fuses all 24 gradient arrays into 2 all-reduces, and the hand-written `shard_map` version compiles to the same program.
- **Tensor parallelism moves activations instead.** Each Transformer layer needs an all-reduce after the attention output and after the feed-forward layer, in the forward and the backward pass. Their size is (batch per data replica) × sequence length × d_model, so going from 4×2 to 2×4 doubles the batch per replica and almost doubles the traffic.
- For a model this small, tensor parallelism is a bad trade: 10 to 19 times more communication for weights that fit easily on one device. It pays off only when the parameters (and optimizer state) are much larger than the activations, which is why large models combine it with data parallelism and keep it inside a node, on fast NVLink.

### 3. Training an emotion classifier

800 steps, global batch 128 (about 2.6 epochs), AdamW with warm-up and cosine decay, class weights for the rare emotions. Tested on the official GoEmotions test split (4,968 comments, 7 classes).

| Strategy | Mesh (data × model) | Loss at step 250 / 500 / 750 / 800 | Test accuracy | Test macro-F1 |
|---|---|---|---|---|
| single | 1 × 1 | 1.4438 / 1.6254 / 1.3743 / 1.3241 | 0.478 | 0.314 |
| dp | 8 × 1 | 1.4438 / 1.6254 / 1.3743 / 1.3241 | 0.478 | 0.315 |
| dp_shardmap | 8 × 1 | 1.4438 / 1.6254 / 1.3743 / 1.3241 | 0.478 | 0.315 |
| dp_tp | 4 × 2 | 1.4438 / 1.6254 / 1.3743 / 1.3241 | 0.478 | 0.315 |

The four runs agree to the fourth decimal over 800 steps (one test prediction out of 4,968 differs), so the parallel versions are the same training run, only split differently.

As an emotion model, this small byte-level Transformer trained from scratch is weak: TF-IDF with logistic regression reaches 0.551 macro-F1 on a comparable 7-class GoEmotions setup in [emotion-in-dialogue](https://github.com/dioarooj/emotion-in-dialogue), and a fine-tuned DistilRoBERTa 0.607. Without pretraining, 40k short comments are not enough for a Transformer to learn emotion words from raw bytes. Here the model is a test bed for parallel training; the natural next step is to run the same strategies on a pretrained encoder, which is exactly where multi-GPU training becomes necessary.

### 4. On a real GPU (one Tesla T4, Google Colab)

The same code, unchanged, on one T4 GPU (`results/gpu_t4_colab.json`):

| Run | Measured |
|---|---|
| Emotion model training, 800 steps, batch 128 | 5,708 examples/s (CPU run above: 337 examples/s on a 4-core machine, about 17× slower) |
| Loss at step 250 / 500 / 750 / 800 | 1.4438 / 1.6254 / 1.3743 / 1.3241, identical to the CPU runs |
| Test accuracy / macro-F1 | 0.478 / 0.315, identical to the CPU runs |
| Larger model (d_model 256, 4 layers, 3.26M parameters), batch 256 | 237 ms per step, 1,080 examples/s |

The GPU reproduces the CPU training run to the fourth decimal, so the results above are not an artefact of simulated devices. Free Colab gives only one GPU, so the multi-GPU strategies still need to be timed on a machine with several GPUs (for example Kaggle's 2× T4); the notebook does that automatically when more GPUs are visible.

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
src/train.py         emotion training with any strategy (also multi-node)
src/comm_report.py   counts collectives and bytes in the compiled HLO
src/benchmark.py     throughput of every strategy on the visible devices
src/simdevices.py    SIM_DEVICES=N fakes N devices on a CPU
src/data.py          GoEmotions download, Ekman mapping, byte encoding
tests/               equivalence tests
cluster/             SLURM and local multi-process launch scripts
notebooks/           GPU notebook for Kaggle / Colab
results/             JSON outputs
```

## Limitations and next steps

- Byte counts are array sizes at the collective ops, not bytes on the wire: a ring all-reduce over *n* devices sends about 2(n−1)/n times that per device.
- Simulated CPU devices share the same cores and memory, so wall-clock times from them say nothing about GPU scaling.
- Next: compare against a fine-tuned pretrained encoder on the same task, add FSDP / ZeRO-style sharding of parameters and optimizer state over the data axis (all-gather + reduce-scatter instead of all-reduce), sequence parallelism for long inputs, and mixed precision (bf16), then measure all of them on real multi-GPU hardware.

## Reference

Demszky, D., Movshovitz-Attias, D., Ko, J., Cowen, A., Nemade, G. and Ravi, S. (2020). *GoEmotions: A Dataset of Fine-Grained Emotions.* ACL.

## Licence

Code: MIT. GoEmotions is released under CC BY 4.0.
