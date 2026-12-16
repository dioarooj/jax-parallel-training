"""All strategies must give the same loss and the same parameters after training steps.

Run with 8 simulated devices on CPU:
    SIM_DEVICES=8 python -m pytest -q tests
"""
import src.simdevices  # noqa: F401  (must come before jax)

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from src.model import Config, init_params
from src.parallel import build

CFG = Config(max_len=16, d_model=32, n_heads=4, d_ff=64, n_layers=2, n_classes=5)
N_DEV = len(jax.devices())


def _batch(seed, n=16):
    rng = np.random.default_rng(seed)
    x = rng.integers(1, 257, size=(n, CFG.max_len)).astype(np.int32)
    x[:, rng.integers(4, CFG.max_len):] = 0          # padding
    y = rng.integers(0, CFG.n_classes, size=n).astype(np.int32)
    return x, y


def _run(strategy, dp, tp, steps=3, opt_name="adamw"):
    params = init_params(jax.random.key(0), CFG)
    # SGD is included because Adam is invariant to the gradient's scale and would
    # hide a bug that, say, sums gradients over devices twice.
    opt = optax.adamw(1e-2) if opt_name == "adamw" else optax.sgd(0.5)
    step, params, state, put = build(strategy, opt, params, opt.init(params), dp, tp)
    cw = jnp.linspace(0.5, 2.0, CFG.n_classes)
    losses = []
    for s in range(steps):
        x, y = _batch(s)
        params, state, loss = step(params, state, put(x), put(y), cw)
        losses.append(float(loss))
    return losses, jax.tree.map(np.asarray, params)


CASES = [("dp", 2, 1), ("dp_shardmap", 2, 1), ("dp_tp", 1, 2), ("dp_tp", 2, 2)]
if N_DEV >= 8:
    CASES += [("dp", 8, 1), ("dp_shardmap", 8, 1), ("dp_tp", 4, 2), ("dp_tp", 2, 4)]


@pytest.mark.parametrize("opt_name", ["sgd", "adamw"])
@pytest.mark.parametrize("strategy,dp,tp", CASES)
def test_matches_single_device(strategy, dp, tp, opt_name):
    if dp * tp > N_DEV:
        pytest.skip(f"needs {dp * tp} devices, have {N_DEV}")
    ref_losses, ref_params = _run("single", 1, 1, opt_name=opt_name)
    losses, params = _run(strategy, dp, tp, opt_name=opt_name)
    np.testing.assert_allclose(losses, ref_losses, rtol=1e-5, atol=1e-6)
    # Summing gradients in a different order changes the last float bits, and
    # Adam's first steps divide by tiny second moments, which amplifies that a little.
    for a, b in zip(jax.tree.leaves(ref_params), jax.tree.leaves(params)):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=5e-5)


def test_tp_actually_shards_weights():
    if N_DEV < 2:
        pytest.skip("needs 2 devices")
    params = init_params(jax.random.key(0), CFG)
    opt = optax.adamw(1e-2)
    _, params, _, _ = build("dp_tp", opt, params, opt.init(params), 1, 2)
    w1 = params["layers"][0]["w1"]
    assert {s.data.shape for s in w1.addressable_shards} == {(CFG.d_model, CFG.d_ff // 2)}
