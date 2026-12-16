"""Unit and end-to-end tests for optimizer schedule, JIT train step, and train loop."""

import dataclasses
import json
import math
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from tinyprot import config as config_lib
from tinyprot.data import data_source
from tinyprot.diffusion import losses as losses_lib
from tinyprot.model import denoiser as denoiser_lib
from tinyprot.training import _test_utils as test_utils
from tinyprot.training import checkpoint, selection, train

# Mix lengths across bucket 16 (<=14 AAs) and bucket 32 (15..30 AAs).
_MIXED_BUCKET_SEQS: tuple[str, ...] = (
    "MKTLLVAGKDEF",
    "ACDEFGHIKLMN",
    "MKVAGKLMNPQR",
    "MKTLLVAGKDEFWYHRACDEF",
    "ACDEFGHIKLMNPQRSTVWYM",
    "MKLMNPQRSTVWYACDEFGH",
)


def _make_synthetic_dataset(tmp_path: pathlib.Path, filename: str) -> data_source.ProteinDataset:
    metadata = test_utils.build_metadata(_MIXED_BUCKET_SEQS, num_val=4, num_test=2)
    parquet_path = test_utils.write_parquet_split(
        tmp_path / filename, _MIXED_BUCKET_SEQS, fold_families=metadata.fold_families, prefix="P"
    )
    return data_source.ProteinDataset(parquet_path, metadata)


def _read_metrics_jsonl(path: pathlib.Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _make_run_config(tmp_path: pathlib.Path, *, num_steps: int = 4) -> config_lib.RunConfig:
    return config_lib.RunConfig(
        data=config_lib.DataConfig(buckets=(16, 32), min_seq_len=4, max_seq_len=30),
        train=test_utils.micro_train_config(warmup_steps=2, decay_steps=10, ema_decay=0.9),
        output_dir=tmp_path / "runs",
        batch_size=2,
        eval_batch_size=2,
        num_steps=num_steps,
        log_every=2,
        eval_every=2,
        checkpoint_every=2,
        seed=42,
        resume=True,
    )


def _ckpt_step(ckpt_path: pathlib.Path, run_cfg: config_lib.RunConfig) -> int:
    denoiser = denoiser_lib.ProteinDenoiser(config=run_cfg.train.model)
    template = train.init_train_state(
        jax.random.key(0), denoiser, run_cfg.train, test_utils.make_sample_batch(pad_len=16)
    )
    return int(checkpoint.load_checkpoint(ckpt_path, template).step)


@pytest.mark.parametrize(
    ("warmup", "decay", "step", "expected"),
    (
        (4, 10, 4, 1e-3),
        (4, 10, 10, 1e-5),
        (5, 5, 5, 1e-3),
    ),
)
def test_learning_rate_schedule(warmup: int, decay: int, step: int, expected: float):
    cfg = test_utils.micro_train_config(warmup_steps=warmup, decay_steps=decay)
    sched = train.learning_rate_schedule(cfg)
    actual = float(jnp.asarray(sched(step), dtype=jnp.float32))
    assert math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-9)


def test_optimizer_clips_extreme_gradients():
    cfg = test_utils.micro_train_config(warmup_steps=4, decay_steps=10)
    opt = train.build_optimizer(cfg)
    params = {"w": jnp.array([1.0, 2.0], dtype=jnp.float32)}
    updates, _ = opt.update(
        {"w": jnp.array([1e6, 0.0], dtype=jnp.float32)}, opt.init(params), params
    )
    for leaf in jax.tree_util.tree_leaves(updates):
        assert bool(jnp.all(jnp.isfinite(leaf)))
    assert float(jnp.asarray(optax.tree.norm(updates), dtype=jnp.float32)) < 1.0


def test_optimizer_weight_decay_masks_low_dim_params():
    cfg = test_utils.micro_train_config(warmup_steps=0, decay_steps=10)
    opt = train.build_optimizer(cfg)
    params = {
        "scalar": jnp.array(2.0, dtype=jnp.float32),
        "norm_scale": jnp.array([1.0, -2.0], dtype=jnp.float32),
        "kernel": jnp.ones((2, 3), dtype=jnp.float32),
    }
    zero_grads = jax.tree_util.tree_map(jnp.zeros_like, params)
    updates, _ = opt.update(zero_grads, opt.init(params), params)
    assert isinstance(updates, dict)
    assert np.all(np.asarray(updates["scalar"]) == 0.0)
    assert np.all(np.asarray(updates["norm_scale"]) == 0.0)
    expected_decay = -cfg.learning_rate * cfg.weight_decay
    assert np.allclose(np.asarray(updates["kernel"]), expected_decay, rtol=1e-5, atol=1e-9)


@pytest.mark.parametrize("ema_decay", (0.999, 0.0))
def test_train_step_jit_across_multiple_buckets_warmup_and_ema(ema_decay: float):
    train_cfg = test_utils.micro_train_config(warmup_steps=3, decay_steps=10, ema_decay=ema_decay)
    denoiser = denoiser_lib.ProteinDenoiser(config=train_cfg.model)
    batch16 = test_utils.make_sample_batch(pad_len=16)
    batch32 = test_utils.make_sample_batch(pad_len=32)

    state = train.init_train_state(jax.random.key(0), denoiser, train_cfg, batch16)
    train_step = train.make_train_step(denoiser, train_cfg)

    lrs: list[float] = []
    for step_before, current_batch in enumerate((batch16, batch32, batch16)):
        prev_ema = state.ema_params
        out = train_step(state, current_batch)
        state = out.state

        assert int(state.step) == step_before + 1
        assert all(
            math.isfinite(float(x))
            for x in (
                out.loss_output.total_loss,
                out.loss_output.mdlm_loss,
                out.loss_output.active_region_loss,
                out.grad_norm,
            )
        )
        assert float(out.grad_norm) > 0.0
        lrs.append(float(out.learning_rate))

        eff_decay = min(ema_decay, (1.0 + step_before) / (10.0 + step_before))
        expected_ema = jax.tree_util.tree_map(
            lambda prev_e, new_p, d=eff_decay: (
                jnp.float32(d) * prev_e + jnp.float32(1.0 - d) * new_p
            ),
            prev_ema,
            state.params,
        )
        for actual_e, exp_e in zip(
            jax.tree_util.tree_leaves(state.ema_params),
            jax.tree_util.tree_leaves(expected_ema),
            strict=True,
        ):
            assert np.allclose(np.asarray(actual_e), np.asarray(exp_e), atol=1e-6)
        if ema_decay == 0.0:
            for actual_e, actual_p in zip(
                jax.tree_util.tree_leaves(state.ema_params),
                jax.tree_util.tree_leaves(state.params),
                strict=True,
            ):
                assert np.allclose(np.asarray(actual_e), np.asarray(actual_p), atol=0.0)

    if ema_decay > 0.0:
        high_step_state = dataclasses.replace(state, step=jnp.int32(10_000))
        prev_ema = high_step_state.ema_params
        out = train_step(high_step_state, batch16)
        assert int(out.state.step) == 10_001
        expected_ema = jax.tree_util.tree_map(
            lambda prev_e, new_p: (
                jnp.float32(ema_decay) * prev_e + jnp.float32(1.0 - ema_decay) * new_p
            ),
            prev_ema,
            out.state.params,
        )
        for actual_e, exp_e in zip(
            jax.tree_util.tree_leaves(out.state.ema_params),
            jax.tree_util.tree_leaves(expected_ema),
            strict=True,
        ):
            assert np.allclose(np.asarray(actual_e), np.asarray(exp_e), atol=1e-6)

    assert lrs[0] == 0.0
    assert lrs[0] < lrs[1] < lrs[2]


def test_load_best_val_metric_handles_selection_score_legacy_and_corrupt_lines(
    tmp_path: pathlib.Path,
):
    metrics_path = tmp_path / "metrics.jsonl"
    best_ckpt = tmp_path / "best.msgpack"
    metrics_path.write_text(
        "\n".join(
            [
                json.dumps({"step": 1, "split": "val", "nll_cond": True}),
                json.dumps({"step": 2, "split": "val", "nll_uncond": 2.75}),
                json.dumps({"step": 3, "split": "val", "nll_cond": None, "nll_uncond": 2.25}),
                json.dumps({"step": 4, "split": "val", "nll_cond": float("nan")}),
                json.dumps({"step": 5, "split": "val", "nll_cond": 3.0, "selection_score": 1.9}),
                '{"step": 6, "split": "val", "nll_cond": ',  # Truncated JSONL line.
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert math.isinf(train._load_best_val_metric(metrics_path, best_ckpt))
    best_ckpt.write_bytes(b"placeholder")
    assert math.isclose(train._load_best_val_metric(metrics_path, best_ckpt), 1.9, rel_tol=1e-6)


def _make_fake_step_out(
    *,
    total: float,
    mdlm: float,
    active: float,
    z_loss: float,
    grad_norm: float,
    lr: float = 1e-3,
) -> train.TrainStepOutput:
    dummy_state = train.TrainState(
        step=jnp.int32(1),
        params={},
        ema_params={},
        opt_state=(),
        rng=jax.random.key(0),
    )
    loss_out = losses_lib.LossOutput(
        total_loss=jnp.float32(total),
        mdlm_loss=jnp.float32(mdlm),
        active_region_loss=jnp.float32(active),
        per_example_nll=jnp.zeros((1,), dtype=jnp.float32),
        num_masked_tokens=jnp.int32(1),
        masked_accuracy=jnp.float32(0.0),
        z_loss=jnp.float32(z_loss),
    )
    return train.TrainStepOutput(
        state=dummy_state,
        loss_output=loss_out,
        grad_norm=jnp.float32(grad_norm),
        learning_rate=jnp.float32(lr),
    )


def test_step_window_averages_metrics_tracks_clipping_and_pauses(monkeypatch: pytest.MonkeyPatch):
    # pause enter=102, exit=112 (+10s excluded), flush elapsed check=115 (5s), reset=120.
    now = iter([102.0, 112.0, 115.0, 120.0])
    monkeypatch.setattr(train.time, "perf_counter", lambda: next(now))

    batch = test_utils.make_sample_batch(pad_len=16)
    window = train._StepWindow(max_grad_norm=1.0, start_time=100.0)
    steps = (
        _make_fake_step_out(total=2.0, mdlm=1.8, active=2.4, z_loss=0.1, grad_norm=0.5, lr=1e-4),
        _make_fake_step_out(total=4.0, mdlm=3.8, active=4.4, z_loss=0.3, grad_norm=1.0, lr=2e-4),
        _make_fake_step_out(total=3.0, mdlm=2.8, active=3.4, z_loss=0.2, grad_norm=2.5, lr=3e-4),
        _make_fake_step_out(total=5.0, mdlm=4.8, active=5.4, z_loss=0.6, grad_norm=1.5, lr=4e-4),
    )
    for step_out in steps:
        window.record(batch, step_out)

    # All counters remain on-device JAX arrays until flush_metrics.
    for attr in (
        "real_aa",
        "pad_tokens",
        "loss_total_sum",
        "loss_mdlm_sum",
        "loss_active_region_sum",
        "loss_z_sum",
        "grad_norm_sum",
        "grad_norm_max",
        "grad_clip_count",
    ):
        assert isinstance(getattr(window, attr), jax.Array)

    with window.pause():
        pass

    flushed = window.flush_metrics(steps[-1])
    assert math.isclose(flushed["loss_total"], 3.5, rel_tol=1e-6)
    assert math.isclose(flushed["loss_mdlm"], 3.3, rel_tol=1e-6)
    assert math.isclose(flushed["loss_active_region"], 3.9, rel_tol=1e-6)
    assert math.isclose(flushed["loss_z"], 0.3, rel_tol=1e-6)
    assert math.isclose(flushed["grad_norm"], 1.375, rel_tol=1e-6)
    assert math.isclose(flushed["grad_norm_max"], 2.5, rel_tol=1e-6)
    assert math.isclose(flushed["grad_clip_frac"], 0.5, rel_tol=1e-6)
    assert math.isclose(flushed["lr"], 4e-4, rel_tol=1e-6)
    expected_real_aa = 4 * int(jnp.sum(batch.residue_mask))
    assert math.isclose(flushed["real_aa_per_sec"], expected_real_aa / 5.0, rel_tol=1e-6)
    assert window.num_steps == 0
    assert float(window.loss_total_sum) == 0.0
    assert float(window.loss_z_sum) == 0.0
    assert float(window.grad_norm_max) == 0.0
    assert int(window.grad_clip_count) == 0


def test_train_loop_keyboard_interrupt_saves_latest_and_reraises(tmp_path: pathlib.Path):
    train_ds = _make_synthetic_dataset(tmp_path, "train.parquet")
    val_ds = _make_synthetic_dataset(tmp_path, "val.parquet")
    run_cfg = _make_run_config(tmp_path, num_steps=4).model_copy(
        update={"log_every": 1, "eval_every": 1, "checkpoint_every": 4}
    )

    def interrupting_eval(
        state: train.TrainState, dataset: data_source.ProteinDataset, rng: jax.Array
    ) -> dict[str, float]:
        del dataset, rng
        if int(state.step) >= 2:
            raise KeyboardInterrupt
        return {"nll_cond": 2.5}

    with pytest.raises(KeyboardInterrupt):
        train.train_loop(run_cfg, train_ds, val_ds, eval_fn=interrupting_eval)

    run_dir = checkpoint.resolve_run_dir(run_cfg.output_dir)
    latest_path = (
        run_dir / config_lib.ArtifactName.CHECKPOINTS_DIR / config_lib.CheckpointName.LATEST
    )
    assert latest_path.is_file()
    assert _ckpt_step(latest_path, run_cfg) == 2


def test_train_loop_nonfinite_eval_and_nll_uncond_fallback(tmp_path: pathlib.Path):
    train_ds = _make_synthetic_dataset(tmp_path, "train.parquet")
    val_ds = _make_synthetic_dataset(tmp_path, "val.parquet")
    run_cfg = _make_run_config(tmp_path, num_steps=3).model_copy(
        update={"log_every": 1, "eval_every": 1, "checkpoint_every": 1}
    )
    metrics_by_step: dict[int, dict[str, float]] = {
        1: {"nll_uncond": 2.4},
        2: {"nll_uncond": float("nan")},
        3: {"nll_cond": float("-inf"), "nll_uncond": 1.0},
    }

    def eval_fn(
        state: train.TrainState, dataset: data_source.ProteinDataset, rng: jax.Array
    ) -> dict[str, float]:
        del dataset, rng
        return metrics_by_step[int(state.step)]

    run_dir = train.train_loop(run_cfg, train_ds, val_ds, eval_fn=eval_fn)
    ckpt_dir = run_dir / config_lib.ArtifactName.CHECKPOINTS_DIR
    assert _ckpt_step(ckpt_dir / config_lib.CheckpointName.LATEST, run_cfg) == 3
    assert _ckpt_step(ckpt_dir / config_lib.CheckpointName.BEST, run_cfg) == 1


def test_train_loop_end_to_end_and_resume(tmp_path: pathlib.Path):
    train_ds = _make_synthetic_dataset(tmp_path, "train.parquet")
    val_ds = _make_synthetic_dataset(tmp_path, "val.parquet")
    base_run_cfg = _make_run_config(tmp_path, num_steps=4)

    # Step 6 has lower nll_cond than step 4, but severe collapse penalties push its
    # selection_score higher so best.msgpack remains at step 4 across resume.
    val_metrics_by_step: dict[int, dict[str, float]] = {
        2: {"nll_cond": 2.5, "nll_uncond": 3.0, "gen/r2_mean": 0.4, "gen/low_complexity_rate": 0.1},
        4: {
            "nll_cond": 2.1,
            "nll_uncond": 2.6,
            "gen/r2_mean": 0.7,
            "gen/low_complexity_rate": 0.05,
        },
        6: {"nll_cond": 2.0, "nll_uncond": 2.5, "gen/r2_mean": 0.0, "gen/low_complexity_rate": 0.9},
        7: {
            "nll_cond": 1.8,
            "nll_uncond": 2.3,
            "gen/r2_mean": 0.8,
            "gen/low_complexity_rate": 0.02,
        },
    }
    eval_calls: list[int] = []

    def mock_eval(
        state: train.TrainState, dataset: data_source.ProteinDataset, rng: jax.Array
    ) -> dict[str, float]:
        del dataset, rng
        step_num = int(state.step)
        eval_calls.append(step_num)
        return val_metrics_by_step[step_num]

    # Phase 1: fresh run for steps 1..4.
    run_dir = train.train_loop(base_run_cfg, train_ds, val_ds, eval_fn=mock_eval)
    assert run_dir.parent == base_run_cfg.output_dir
    assert eval_calls == [2, 4]

    config_path = run_dir / config_lib.ArtifactName.CONFIG
    metrics_path = run_dir / config_lib.ArtifactName.METRICS
    latest_path = (
        run_dir / config_lib.ArtifactName.CHECKPOINTS_DIR / config_lib.CheckpointName.LATEST
    )
    best_path = run_dir / config_lib.ArtifactName.CHECKPOINTS_DIR / config_lib.CheckpointName.BEST

    assert (
        config_lib.RunConfig.model_validate_json(config_path.read_text(encoding="utf-8")).output_dir
        == run_dir
    )
    assert latest_path.is_file()
    assert best_path.is_file()
    assert any(p.name.startswith("events.out.tfevents") for p in run_dir.iterdir())
    assert (_ckpt_step(latest_path, base_run_cfg), _ckpt_step(best_path, base_run_cfg)) == (4, 4)

    records_phase1 = _read_metrics_jsonl(metrics_path)
    train_records_1 = [r for r in records_phase1 if r["split"] == "train"]
    val_records_1 = [r for r in records_phase1 if r["split"] == "val"]
    assert [r["step"] for r in train_records_1] == [2, 4]
    assert [r["step"] for r in val_records_1] == [2, 4]
    for rec in val_records_1:
        expected_score = selection.compute_selection_score(
            val_metrics_by_step[int(str(rec["step"]))]
        )
        assert expected_score is not None
        assert math.isclose(
            float(str(rec[selection.SELECTION_SCORE_KEY])), expected_score, rel_tol=1e-9
        )
    required_train_keys = {
        "loss_total",
        "loss_mdlm",
        "loss_active_region",
        "loss_z",
        "grad_norm",
        "grad_norm_max",
        "grad_clip_frac",
        "lr",
        "real_aa_per_sec",
        "pad_frac",
    }
    for rec in train_records_1:
        assert required_train_keys.issubset(rec.keys())
        assert all(math.isfinite(float(str(rec[key]))) for key in required_train_keys)

    # Phase 2: resume steps 4 -> 6 with worse selection_score despite lower nll_cond; stays at 4.
    resumed_dir_6 = train.train_loop(
        base_run_cfg.model_copy(update={"num_steps": 6}),
        train_ds,
        val_ds,
        eval_fn=mock_eval,
        resume_dir=run_dir,
    )
    assert resumed_dir_6 == run_dir
    assert _ckpt_step(latest_path, base_run_cfg) == 6
    assert _ckpt_step(best_path, base_run_cfg) == 4

    # Phase 3: auto-resume via output_dir=run_dir for steps 6 -> 7 with better val metric (1.8).
    resume_cfg_7 = base_run_cfg.model_copy(update={"output_dir": run_dir, "num_steps": 7})
    assert train.train_loop(resume_cfg_7, train_ds, val_ds, eval_fn=mock_eval) == run_dir
    assert eval_calls == [2, 4, 6, 7]
    assert _ckpt_step(latest_path, base_run_cfg) == 7
    assert _ckpt_step(best_path, base_run_cfg) == 7

    records_final = _read_metrics_jsonl(metrics_path)
    assert [r["step"] for r in records_final if r["split"] == "train"] == [2, 4, 6, 7]
    assert [r["step"] for r in records_final if r["split"] == "val"] == [2, 4, 6, 7]

    # Phase 4: resuming when already at num_steps is a clean no-op.
    assert train.train_loop(resume_cfg_7, train_ds, val_ds, eval_fn=mock_eval) == run_dir
    assert eval_calls == [2, 4, 6, 7]
