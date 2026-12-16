"""Build notebooks/gpu_benchmark.ipynb, a self-contained notebook for Kaggle or Colab.

The notebook writes the src/ files itself, so it runs without cloning the repo.
Regenerate after changing src/:   python tools/make_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["src/__init__.py", "src/simdevices.py", "src/nps.py", "src/data.py", "src/model.py",
         "src/parallel.py", "src/train.py", "src/benchmark.py", "tests/test_equivalence.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(True)}


cells = [
    md("""
# JAX parallel training: GPU benchmark

Runs the equivalence tests, the throughput benchmark and a full training run on
whatever GPUs the notebook has.

* **Kaggle**: Settings → Accelerator → *GPU T4 x2* (two GPUs, so data and tensor
  parallelism actually run across devices), and turn Internet on.
* **Colab**: Runtime → Change runtime type → T4 GPU (one GPU).
"""),
    code("!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    code('!pip -q install -U "jax[cuda12]" optax nltk scikit-learn pytest'),
    code("import jax; print(jax.__version__, jax.devices())"),
    code("import os\nfor d in ['src', 'tests', 'results']:\n    os.makedirs(d, exist_ok=True)"),
]
for f in FILES:
    cells.append(code(f"%%writefile {f}\n" + (ROOT / f).read_text()))
cells += [
    md("## 1. Do all strategies compute the same update on real GPUs?"),
    code("!python -m pytest -q tests"),
    md("## 2. Throughput of each strategy"),
    code("!python -m src.benchmark --steps 100"),
    md("## 3. Full training run (all GPUs, data parallel)"),
    code("!python -m src.train --strategy dp --steps 800"),
    code("!python -m src.train --strategy single --steps 800"),
    md("## Results as JSON (copy into the repo's results/ folder)"),
    code("import glob\nfor f in sorted(glob.glob('results/*.json')):\n    print('=====', f)\n    print(open(f).read())"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                    "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
(ROOT / "notebooks").mkdir(exist_ok=True)
(ROOT / "notebooks/gpu_benchmark.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote notebooks/gpu_benchmark.ipynb with", len(cells), "cells")
