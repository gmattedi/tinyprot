"""Unit tests for atomic MessagePack checkpointing and run-dir resolution."""

import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinyprot import config as config_lib
from tinyprot.data import batch as batch_lib
from tinyprot.data import vocab
from tinyprot.model import denoiser as denoiser_lib
from tinyprot.training import checkpoint, train


def _micro_train_config() -> config_lib.TrainConfig:
    model_cfg = config_lib.ModelConfig(
        featurizer=config_lib.FeaturizerConfig(
            hidden_dim=32,
            time_embed_dim=16,
            num_superkingdoms=5,
            num_fold_families=8,
        ),
        trunk=config_lib.TrunkConfig(
            hidden_dim=32,
            num_layers=1,
            num_heads=2,
            mlp_dim=64,
            max_seq_len=32,
            use_bf16=False,
            attention_impl="xla",
        ),
    )
    return config_lib.TrainConfig(
        model=model_cfg,
        learning_rate=1e-3,
        warmup_steps=2,
        decay_steps=10,
        min_learning_rate=1e-5,
        ema_decay=0.9,
    )


def _sample_batch(pad_len: int = 16) -> batch_lib.ProteinBatch:
    examples = [
        batch_lib.ProteinExample(
            tokens=vocab.encode_sequence("MKTLLVAGK"),
            cond_cont=np.array([0.1, -0.2, 0.3, 0.4, -0.5, 0.6], dtype=np.float32),
            cond_cont_mask=np.ones(6, dtype=bool),
            cond_cat=np.array([1, 2], dtype=np.int32),
        ),
        batch_lib.ProteinExample(
            tokens=vocab.encode_sequence("ACDEFGHIKL"),
            cond_cont=np.array([-0.3, 0.5, -0.1, 0.2, 0.0, -0.4], dtype=np.float32),
            cond_cont_mask=np.array([True, False, True, True, True, True], dtype=bool),
            cond_cat=np.array([2, 0], dtype=np.int32),
        ),
    ]
    return batch_lib.collate_examples(examples, pad_len=pad_len)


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
    assert np.array_equal(
        np.asarray(jax.random.uniform(restored["typed_key"], (4,))),
        np.asarray(jax.random.uniform(state["typed_key"], (4,))),
    )
    assert np.array_equal(np.asarray(restored["legacy_key"]), np.asarray(state["legacy_key"]))
    assert np.array_equal(
        np.asarray(jax.random.uniform(restored["legacy_key"], (4,))),
        np.asarray(jax.random.uniform(state["legacy_key"], (4,))),
    )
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
def test_train_state_round_trip_and_exact_resume(
    tmp_path: pathlib.Path,
    *,
    use_typed_key: bool,
):
    train_cfg = _micro_train_config()
    denoiser = denoiser_lib.ProteinDenoiser(config=train_cfg.model)
    batch = _sample_batch(pad_len=16)

    init_rng = jax.random.key(7) if use_typed_key else jax.random.PRNGKey(7)
    template_rng = jax.random.key(0) if use_typed_key else jax.random.PRNGKey(0)
    state = train.init_train_state(init_rng, denoiser, train_cfg, batch)
    template = train.init_train_state(template_rng, denoiser, train_cfg, batch)
    train_step = train.make_train_step(denoiser, train_cfg)

    for _ in range(2):
        state = train_step(state, batch).state

    ckpt_path = tmp_path / "checkpoints" / "latest.msgpack"
    checkpoint.save_checkpoint(ckpt_path, state)
    restored = checkpoint.load_checkpoint(ckpt_path, template)

    assert int(restored.step) == int(state.step) == 2
    for orig_leaf, rest_leaf in zip(
        jax.tree_util.tree_leaves(state),
        jax.tree_util.tree_leaves(restored),
        strict=True,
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

    # No leftover temporary files, and original checkpoint remains intact.
    assert list(tmp_path.iterdir()) == [ckpt_path]
    restored = checkpoint.load_checkpoint(ckpt_path, template)
    assert int(restored["step"]) == 3
    assert np.array_equal(np.asarray(restored["w"]), np.asarray(original["w"]))


def test_load_checkpoint_rejects_mismatched_template(tmp_path: pathlib.Path):
    ckpt_path = tmp_path / "state.msgpack"
    checkpoint.save_checkpoint(
        ckpt_path,
        {
            "a": jnp.array([1.5, 2.5], dtype=jnp.float32),
            "n": np.array([1, 2], dtype=np.int64),
        },
    )

    with pytest.raises(ValueError, match="paths do not match"):
        checkpoint.load_checkpoint(
            ckpt_path,
            {
                "b": jnp.zeros((2,), dtype=jnp.float32),
                "n": np.zeros((2,), dtype=np.int64),
            },
        )

    with pytest.raises(ValueError, match="shape mismatch"):
        checkpoint.load_checkpoint(
            ckpt_path,
            {
                "a": jnp.zeros((3,), dtype=jnp.float32),
                "n": np.zeros((2,), dtype=np.int64),
            },
        )

    # Dtype mismatch on JAX Array, typed PRNG key, and NumPy array must raise ValueError.
    with pytest.raises(ValueError, match="Array dtype mismatch"):
        checkpoint.load_checkpoint(
            ckpt_path,
            {
                "a": jnp.zeros((2,), dtype=jnp.int32),
                "n": np.zeros((2,), dtype=np.int64),
            },
        )

    with pytest.raises(ValueError, match="PRNG key dtype mismatch"):
        checkpoint.load_checkpoint(
            ckpt_path,
            {
                "a": jax.random.key(0),
                "n": np.zeros((2,), dtype=np.int64),
            },
        )

    with pytest.raises(ValueError, match="NumPy array dtype mismatch"):
        checkpoint.load_checkpoint(
            ckpt_path,
            {
                "a": jnp.zeros((2,), dtype=jnp.float32),
                "n": np.zeros((2,), dtype=np.float32),
            },
        )


def test_resolve_run_dir(tmp_path: pathlib.Path):
    # Direct run dir containing checkpoints/.
    direct = tmp_path / "direct_run"
    (direct / config_lib.ArtifactName.CHECKPOINTS_DIR).mkdir(parents=True)
    assert checkpoint.resolve_run_dir(direct) == direct

    # Parent dir with multiple timestamped runs + an unrelated dir without checkpoints/.
    parent = tmp_path / "experiment"
    older = parent / "20260101_000000"
    newer = parent / "20260202_123456"
    unrelated = parent / "99999999_999999"
    (older / config_lib.ArtifactName.CHECKPOINTS_DIR).mkdir(parents=True)
    (newer / config_lib.ArtifactName.CHECKPOINTS_DIR).mkdir(parents=True)
    unrelated.mkdir(parents=True)
    assert checkpoint.resolve_run_dir(parent) == newer

    # Missing or empty directory raises FileNotFoundError.
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="checkpoints"):
        checkpoint.resolve_run_dir(empty)
    with pytest.raises(FileNotFoundError, match="checkpoints"):
        checkpoint.resolve_run_dir(tmp_path / "does_not_exist")
