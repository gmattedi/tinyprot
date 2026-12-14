"""Smoke tests for runtime shape-checked JAX typing utilities."""

import jax.numpy as jnp
import pytest

from tinyprot import jaxtypes


@jaxtypes.typed
def _token_lengths(tokens: jaxtypes.Int[jaxtypes.Array, "batch seq"]) -> int:
    return int(tokens.shape[1])


def test_typed_accepts_matching_rank_and_dtype():
    tokens = jnp.zeros((2, 5), dtype=jnp.int32)
    assert _token_lengths(tokens) == 5


def test_typed_rejects_mismatched_rank():
    tokens = jnp.zeros((5,), dtype=jnp.int32)
    with pytest.raises(jaxtypes.TypeCheckError):
        _token_lengths(tokens)


def test_disable_typechecking_bypasses_runtime_validation():
    tokens = jnp.zeros((2, 5), dtype=jnp.float32)
    with jaxtypes.disable_typechecking():
        assert _token_lengths(tokens) == 5
