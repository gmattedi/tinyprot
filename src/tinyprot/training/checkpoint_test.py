"""Unit tests for atomic MessagePack checkpointing and run-dir resolution."""

import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinyprot import config as config_lib
from tinyprot.model import denoiser as denoiser_lib
from tinyprot.training import _test_utils as test_utils
from tinyprot.training import checkpoint, train


def test_prng_keys_and_mixed_dtypes_round_trip(tmp_path: pathlib.Path):
    state = {
        "typed_key": jax.random.key(42),
        "legacy_key": jax.random.PRNGKey(99),
        "f32": jnp.array([1.25, -3.5], dtype=jnp.float32),
        "bf16": jnp.array([1.5, -2.25], dtype=jnp.bfloat16),
        "i32": jnp.array(7, dtype=jnp.int32),
        "flag": jnp.array([True, False], dtype=jnp.bool_),
        "np_arr": np.array([10, 20, 30], dtype=np.int64),
    }
    template = {
        "typed_key": jax.random.key(0),
        "legacy_key": jax.random.PRNGKey(0),
        "f32": jnp.zeros((2,), dtype=jnp.float32),
        "bf16": jnp.zeros((2,), dtype=jnp.bfloat16),
        "i32": jnp.array(0, dtype=jnp.int32),
        "flag": jnp.zeros((2,), dtype=jnp.bool_),
        "np_arr": np.zeros((3,), dtype=np.int64),
    }

    ckpt_path = checkpoint.save_checkpoint(tmp_path / "nested" / "mixed.msgpack", state)
    assert ckpt_path.is_file()
    restored = checkpoint.load_checkpoint(ckpt_path, template)

    assert jax.dtypes.issubdtype(restored["typed_key"].dtype, jax.dtypes.prng_key)
    assert jax.random.key_impl(restored["typed_key"]) == jax.random.key_impl(state["typed_key"])
    assert np.array_equal(
        np.asarray(jax.random.key_data(restored["typed_key"])),
        np.asarray(jax.random.key_data(state["typed_key"])),
    )
    for key_name in ("typed_key", "legacy_key"):
        assert np.array_equal(
            np.asarray(jax.random.uniform(restored[key_name], (4,))),
            np.asarray(jax.random.uniform(state[key_name], (4,))),
        )
    assert np.array_equal(np.asarray(restored["legacy_key"]), np.asarray(state["legacy_key"]))
    assert isinstance(restored["f32"], jax.Array)
    assert restored["bf16"].dtype == jnp.bfloat16
    assert np.array_equal(np.asarray(restored["f32"]), np.asarray(state["f32"]))
    assert np.array_equal(
        np.asarray(restored["bf16"], dtype=np.float32),
        np.asarray(state["bf16"], dtype=np.float32),
    )
    assert int(restored["i32"]) == 7
    assert np.array_equal(np.asarray(restored["flag"]), np.asarray(state["flag"]))
    assert isinstance(restored["np_arr"], np.ndarray)
    assert np.array_equal(restored["np_arr"], state["np_arr"])


@pytest.mark.parametrize("use_typed_key", (True, False))
def test_train_state_round_trip_and_exact_resume(tmp_path: pathlib.Path, *, use_typed_key: bool):
    train_cfg = test_utils.micro_train_config(warmup_steps=2, decay_steps=10, ema_decay=0.9)
    denoiser = denoiser_lib.ProteinDenoiser(config=train_cfg.model)
    batch = test_utils.make_sample_batch(pad_len=16)

    key_fn = jax.random.key if use_typed_key else jax.random.PRNGKey
    state = train.init_train_state(key_fn(7), denoiser, train_cfg, batch)
    template = train.init_train_state(key_fn(0), denoiser, train_cfg, batch)
    train_step = train.make_train_step(denoiser, train_cfg)

    for _ in range(2):
        state = train_step(state, batch).state

    ckpt_path = tmp_path / "checkpoints" / "latest.msgpack"
    checkpoint.save_checkpoint(ckpt_path, state)
    restored = checkpoint.load_checkpoint(ckpt_path, template)

    assert int(restored.step) == int(state.step) == 2
    for orig_leaf, rest_leaf in zip(
        jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(restored), strict=True
    ):
        if isinstance(orig_leaf, jax.Array) and jax.dtypes.issubdtype(
            orig_leaf.dtype, jax.dtypes.prng_key
        ):
            assert np.array_equal(
                np.asarray(jax.random.key_data(orig_leaf)),
                np.asarray(jax.random.key_data(rest_leaf)),
            )
        else:
            assert np.array_equal(np.asarray(orig_leaf), np.asarray(rest_leaf))

    # Resuming from the restored state must produce bit-identical next-step outputs.
    out_orig = train_step(state, batch)
    out_restored = train_step(restored, batch)
    assert float(out_orig.loss_output.total_loss) == float(out_restored.loss_output.total_loss)
    assert float(out_orig.grad_norm) == float(out_restored.grad_norm)
    assert float(out_orig.learning_rate) == float(out_restored.learning_rate)
    for orig_p, rest_p in zip(
        jax.tree_util.tree_leaves(out_orig.state.params),
        jax.tree_util.tree_leaves(out_restored.state.params),
        strict=True,
    ):
        assert np.array_equal(np.asarray(orig_p), np.asarray(rest_p))


def test_atomic_save_preserves_existing_file_and_cleans_tmp_on_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    ckpt_path = tmp_path / "latest.msgpack"
    original = {"step": jnp.int32(3), "w": jnp.array([1.0, 2.0], dtype=jnp.float32)}
    replacement = {"step": jnp.int32(4), "w": jnp.array([9.0, 8.0], dtype=jnp.float32)}
    template = {"step": jnp.int32(0), "w": jnp.zeros((2,), dtype=jnp.float32)}

    checkpoint.save_checkpoint(ckpt_path, original)

    def _failing_replace(self: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
        del self, target
        raise OSError("Simulated preemption during atomic replace.")

    monkeypatch.setattr(pathlib.Path, "replace", _failing_replace)
    with pytest.raises(OSError, match="Simulated preemption"):
        checkpoint.save_checkpoint(ckpt_path, replacement)

    assert list(tmp_path.iterdir()) == [ckpt_path]
    restored = checkpoint.load_checkpoint(ckpt_path, template)
    assert int(restored["step"]) == 3
    assert np.array_equal(np.asarray(restored["w"]), np.asarray(original["w"]))


@pytest.mark.parametrize(
    ("bad_template", "match"),
    (
        (
            {"b": jnp.zeros((2,), dtype=jnp.float32), "n": np.zeros((2,), dtype=np.int64)},
            "paths do not match",
        ),
        (
            {"a": jnp.zeros((3,), dtype=jnp.float32), "n": np.zeros((2,), dtype=np.int64)},
            "shape mismatch",
        ),
        (
            {"a": jnp.zeros((2,), dtype=jnp.int32), "n": np.zeros((2,), dtype=np.int64)},
            "Array dtype mismatch",
        ),
        (
            {"a": jax.random.key(0), "n": np.zeros((2,), dtype=np.int64)},
            "PRNG key dtype mismatch",
        ),
        (
            {"a": jnp.zeros((2,), dtype=jnp.float32), "n": np.zeros((2,), dtype=np.float32)},
            "NumPy array dtype mismatch",
        ),
    ),
)
def test_load_checkpoint_rejects_mismatched_template(
    tmp_path: pathlib.Path,
    bad_template: dict[str, object],
    match: str,
):
    ckpt_path = tmp_path / "state.msgpack"
    checkpoint.save_checkpoint(
        ckpt_path,
        {"a": jnp.array([1.5, 2.5], dtype=jnp.float32), "n": np.array([1, 2], dtype=np.int64)},
    )
    with pytest.raises(ValueError, match=match):
        checkpoint.load_checkpoint(ckpt_path, bad_template)


def test_resolve_run_dir(tmp_path: pathlib.Path):
    ckpts = config_lib.ArtifactName.CHECKPOINTS_DIR
    direct = tmp_path / "direct_run"
    (direct / ckpts).mkdir(parents=True)
    assert checkpoint.resolve_run_dir(direct) == direct

    parent = tmp_path / "experiment"
    older, newer, unrelated = (
        parent / "20260101_000000",
        parent / "20260202_123456",
        parent / "99999999_999999",
    )
    (older / ckpts).mkdir(parents=True)
    (newer / ckpts).mkdir(parents=True)
    unrelated.mkdir(parents=True)
    assert checkpoint.resolve_run_dir(parent) == newer

    empty = tmp_path / "empty"
    empty.mkdir()
    for invalid in (empty, tmp_path / "does_not_exist"):
        with pytest.raises(FileNotFoundError, match="checkpoints"):
            checkpoint.resolve_run_dir(invalid)
