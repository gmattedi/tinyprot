"""Unit tests for ProteinDiffusionHead."""

from collections.abc import Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinyprot.data import vocab
from tinyprot.model import head


@pytest.mark.parametrize("input_dtype", (jnp.float32, jnp.bfloat16))
def test_head_outputs_float32_20_aa_logits(input_dtype: jnp.dtype):
    hidden_dim = 64
    module = head.ProteinDiffusionHead(hidden_dim=hidden_dim)

    h = jax.random.normal(jax.random.PRNGKey(0), (2, 12, hidden_dim), dtype=jnp.float32).astype(
        input_dtype
    )
    c = jax.random.normal(jax.random.PRNGKey(1), (2, hidden_dim), dtype=jnp.float32).astype(
        input_dtype
    )
    variables = module.init(jax.random.PRNGKey(2), h, c)
    logits = module.apply(variables, h, c)

    assert isinstance(logits, jax.Array)
    assert logits.shape == (2, 12, vocab.NUM_AA)
    assert logits.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(logits)))


def test_head_adaln_zero_init_and_gradients():
    hidden_dim = 64
    module = head.ProteinDiffusionHead(hidden_dim=hidden_dim)

    h = jax.random.normal(jax.random.PRNGKey(3), (2, 10, hidden_dim), dtype=jnp.float32)
    c1 = jax.random.normal(jax.random.PRNGKey(4), (2, hidden_dim), dtype=jnp.float32)
    c2 = jax.random.normal(jax.random.PRNGKey(5), (2, hidden_dim), dtype=jnp.float32)
    variables = module.init(jax.random.PRNGKey(6), h, c1)

    adaln_params = variables["params"]["adaln_proj"]
    assert np.all(np.asarray(adaln_params["kernel"]) == 0.0)
    assert np.all(np.asarray(adaln_params["bias"]) == 0.0)

    # At exact AdaLN-Zero init, conditioning has zero effect until trained.
    out1 = module.apply(variables, h, c1)
    out2 = module.apply(variables, h, c2)
    assert isinstance(out1, jax.Array)
    assert isinstance(out2, jax.Array)
    assert np.allclose(np.asarray(out1), np.asarray(out2), atol=1e-6)

    def loss_fn(p: Mapping[str, object]) -> jax.Array:
        logits = module.apply({"params": p}, h, c1)
        assert isinstance(logits, jax.Array)
        return jnp.mean(logits**2)

    loss, grads = jax.jit(jax.value_and_grad(loss_fn))(variables["params"])
    assert bool(jnp.isfinite(loss))
    for leaf in jax.tree_util.tree_leaves(grads):
        assert bool(jnp.all(jnp.isfinite(leaf)))
        assert float(jnp.max(jnp.abs(leaf))) > 0.0
