"""Shared private test utilities for model unit tests."""

from collections.abc import Mapping

import jax
import jax.numpy as jnp


def perturb_zero_leaves(
    params: Mapping[str, object],
    key: jax.Array,
    scale: float = 0.05,
) -> dict[str, object]:
    """Adds Gaussian noise to all-zero parameter leaves to activate AdaLN-Zero.

    Args:
        params: Flax parameter PyTree mapping.
        key: JAX PRNG key.
        scale: Standard deviation of the perturbation added to zero leaves.

    Returns:
        Copy of the parameter mapping with zero-initialized leaves perturbed.
    """
    leaves, treedef = jax.tree_util.tree_flatten(params)
    keys = jax.random.split(key, len(leaves))
    perturbed = [
        leaf + scale * jax.random.normal(k, leaf.shape, dtype=leaf.dtype)
        if bool(jnp.all(leaf == 0.0))
        else leaf
        for leaf, k in zip(leaves, keys, strict=True)
    ]
    result = jax.tree_util.tree_unflatten(treedef, perturbed)
    if not isinstance(result, Mapping):
        raise TypeError(f"Expected Mapping after unflattening params, got {type(result).__name__}.")
    return {str(k): v for k, v in result.items()}
