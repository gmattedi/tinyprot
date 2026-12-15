"""Unit and end-to-end tests for optimizer schedule, JIT train step, and train loop."""

import json
import math
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
import pytest

from tinyprot import config as config_lib
from tinyprot.data import batch as batch_lib
from tinyprot.data import data_source, properties, vocab
from tinyprot.model import denoiser as denoiser_lib
from tinyprot.training import checkpoint, train


def _micro_model_config() -> config_lib.ModelConfig:
    return config_lib.ModelConfig(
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


def _micro_train_config(
    *,
    warmup_steps: int = 3,
    decay_steps: int = 10,
    ema_decay: float = 0.8,
) -> config_lib.TrainConfig:
    return config_lib.TrainConfig(
        model=_micro_model_config(),
        learning_rate=1e-3,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        min_learning_rate=1e-5,
        weight_decay=1e-2,
        max_grad_norm=1.0,
        ema_decay=ema_decay,
    )


def _make_batch(pad_len: int) -> batch_lib.ProteinBatch:
    seq_short = "MKTLLVAGK"
    seq_long = "MKTLLVAGKDEFWYHR" if pad_len >= 20 else "ACDEFGHIKL"
    examples = [
        batch_lib.ProteinExample(
            tokens=vocab.encode_sequence(seq_short),
            cond_cont=np.array([0.2, -0.4, 0.5, 0.1, -0.3, 0.6], dtype=np.float32),
            cond_cont_mask=np.ones(6, dtype=bool),
            cond_cat=np.array([1, 2], dtype=np.int32),
        ),
        batch_lib.ProteinExample(
            tokens=vocab.encode_sequence(seq_long),
            cond_cont=np.array([-0.1, 0.3, -0.2, 0.4, 0.5, -0.6], dtype=np.float32),
            cond_cont_mask=np.array([True, True, False, True, True, True], dtype=bool),
            cond_cat=np.array([2, 3], dtype=np.int32),
        ),
    ]
    return batch_lib.collate_examples(examples, pad_len=pad_len)


def _make_synthetic_dataset(
    tmp_path: pathlib.Path,
    filename: str,
) -> data_source.ProteinDataset:
    metadata = data_source.DatasetMetadata(
        property_stats=properties.PropertyStats(
            mean=(2.5, 0.0, 0.0, 7.0, 0.1, 0.2),
            std=(0.5, 0.1, 1.0, 2.0, 0.05, 0.1),
        ),
        fold_families=("PF00001", "PF00002"),
        num_train=6,
        num_val=4,
        num_test=2,
    )
    # Mix lengths across bucket 16 (<=14 AAs) and bucket 32 (15..30 AAs).
    seqs = [
        "MKTLLVAGKDEF",
        "ACDEFGHIKLMN",
        "MKVAGKLMNPQR",
        "MKTLLVAGKDEFWYHRACDEF",
        "ACDEFGHIKLMNPQRSTVWYM",
        "MKLMNPQRSTVWYACDEFGH",
    ]
    rows = [
        {
            "accession": f"P{idx:04d}",
            "sequence": seq,
            "superkingdom_id": (idx % 3) + 1,
            "fold_family_id": (idx % 2) + 2,
            "cluster_id": f"C{idx}",
            "cluster_size": 1,
            "all_pfam_ids": ["PF00001"],
        }
        for idx, seq in enumerate(seqs)
    ]
    parquet_path = tmp_path / filename
    pd.DataFrame(rows).to_parquet(parquet_path, index=False)
    return data_source.ProteinDataset(parquet_path, metadata)


def test_learning_rate_schedule_and_optimizer_clipping():
    cfg = _micro_train_config(warmup_steps=4, decay_steps=10)
    sched = train.learning_rate_schedule(cfg)
    assert math.isclose(float(jnp.asarray(sched(0), dtype=jnp.float32)), 0.0, abs_tol=1e-9)
    assert math.isclose(
        float(jnp.asarray(sched(2), dtype=jnp.float32)),
        0.5 * cfg.learning_rate,
        rel_tol=1e-5,
    )
    assert math.isclose(
        float(jnp.asarray(sched(4), dtype=jnp.float32)),
        cfg.learning_rate,
        rel_tol=1e-5,
    )
    assert math.isclose(
        float(jnp.asarray(sched(10), dtype=jnp.float32)),
        cfg.min_learning_rate,
        rel_tol=1e-5,
    )

    # Edge case: warmup_steps == decay_steps stays valid and finite.
    equal_cfg = _micro_train_config(warmup_steps=5, decay_steps=5)
    equal_sched = train.learning_rate_schedule(equal_cfg)
    assert math.isclose(float(jnp.asarray(equal_sched(0), dtype=jnp.float32)), 0.0, abs_tol=1e-9)
    assert math.isclose(
        float(jnp.asarray(equal_sched(5), dtype=jnp.float32)),
        equal_cfg.learning_rate,
        rel_tol=1e-5,
    )

    # Optimizer clips extreme gradients before AdamW step.
    opt = train.build_optimizer(cfg)
    params = {"w": jnp.array([1.0, 2.0], dtype=jnp.float32)}
    opt_state = opt.init(params)
    huge_grads = {"w": jnp.array([1e6, 0.0], dtype=jnp.float32)}
    updates, _ = opt.update(huge_grads, opt_state, params)
    for leaf in jax.tree_util.tree_leaves(updates):
        assert bool(jnp.all(jnp.isfinite(leaf)))
    assert float(jnp.asarray(optax.tree.norm(updates), dtype=jnp.float32)) < 1.0


def test_train_step_jit_across_multiple_buckets_warmup_and_ema():
    train_cfg = _micro_train_config(warmup_steps=3, decay_steps=10, ema_decay=0.8)
    denoiser = denoiser_lib.ProteinDenoiser(config=train_cfg.model)
    batch16 = _make_batch(pad_len=16)
    batch32 = _make_batch(pad_len=32)

    state = train.init_train_state(jax.random.key(0), denoiser, train_cfg, batch16)
    train_step = train.make_train_step(denoiser, train_cfg)

    # Step 0 -> 1 on bucket 16, 1 -> 2 on bucket 32, 2 -> 3 on bucket 16.
    lrs: list[float] = []
    for expected_step, current_batch in enumerate((batch16, batch32, batch16), start=1):
        prev_ema = state.ema_params
        out = train_step(state, current_batch)
        state = out.state

        assert int(state.step) == expected_step
        assert math.isfinite(float(out.loss_output.total_loss))
        assert math.isfinite(float(out.loss_output.mdlm_loss))
        assert math.isfinite(float(out.loss_output.active_region_loss))
        assert math.isfinite(float(out.grad_norm))
        assert float(out.grad_norm) > 0.0
        lrs.append(float(out.learning_rate))

        # Exact EMA formula verification on every parameter leaf.
        expected_ema = jax.tree_util.tree_map(
            lambda prev_e, new_p: (
                jnp.float32(train_cfg.ema_decay) * prev_e
                + jnp.float32(1.0 - train_cfg.ema_decay) * new_p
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

    # LR strictly increases during warmup steps 0, 1, 2.
    assert lrs[0] == 0.0
    assert lrs[0] < lrs[1] < lrs[2]


def test_append_metrics_jsonl(tmp_path: pathlib.Path):
    path = tmp_path / "logs" / "metrics.jsonl"
    train.append_metrics_jsonl(path, config_lib.Split.TRAIN, 10, {"loss_total": 2.5})
    train.append_metrics_jsonl(path, config_lib.Split.VAL, 10, {"nll_cond": 2.1})
    train.append_metrics_jsonl(path, config_lib.Split.TEST, 10, {"nll_uncond": 2.3})

    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert records == [
        {"step": 10, "split": "train", "loss_total": 2.5},
        {"step": 10, "split": "val", "nll_cond": 2.1},
        {"step": 10, "split": "test", "nll_uncond": 2.3},
    ]


def test_load_best_val_metric_handles_missing_best_booleans_and_corrupt_lines(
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
                '{"step": 5, "split": "val", "nll_cond": ',  # Truncated JSONL line.
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Without best.msgpack on disk, returns +inf so resume will always create best.msgpack.
    assert math.isinf(train._load_best_val_metric(metrics_path, best_ckpt))

    best_ckpt.write_bytes(b"placeholder")
    assert math.isclose(train._load_best_val_metric(metrics_path, best_ckpt), 2.25, rel_tol=1e-6)


def test_step_window_pause_excludes_non_training_overhead(monkeypatch: pytest.MonkeyPatch):
    now = iter([102.0, 112.0, 115.0])
    monkeypatch.setattr(train.time, "perf_counter", lambda: next(now))

    window = train._StepWindow(start_time=100.0)
    batch = _make_batch(pad_len=16)
    window.record(batch)
    with window.pause():  # enters at t=102.0, exits at t=112.0 (+10.0s paused)
        pass

    # At t=115.0, only 5.0s of active training time elapsed (15.0s total - 10.0s paused).
    assert math.isclose(train.time.perf_counter() - window.start_time, 5.0, abs_tol=1e-9)
    assert isinstance(window.real_aa, jax.Array)
    assert isinstance(window.pad_tokens, jax.Array)


def test_train_loop_keyboard_interrupt_saves_latest_and_reraises(tmp_path: pathlib.Path):
    train_ds = _make_synthetic_dataset(tmp_path, "train.parquet")
    val_ds = _make_synthetic_dataset(tmp_path, "val.parquet")
    run_cfg = _make_run_config(tmp_path, num_steps=4).model_copy(
        update={"log_every": 1, "eval_every": 1, "checkpoint_every": 4}
    )

    def interrupting_eval(
        state: train.TrainState,
        dataset: data_source.ProteinDataset,
        rng: jax.Array,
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
    denoiser = denoiser_lib.ProteinDenoiser(config=run_cfg.train.model)
    template = train.init_train_state(
        jax.random.key(0), denoiser, run_cfg.train, _make_batch(pad_len=16)
    )
    assert int(checkpoint.load_checkpoint(latest_path, template).step) == 2


def test_train_loop_nonfinite_eval_and_nll_uncond_fallback(tmp_path: pathlib.Path):
    train_ds = _make_synthetic_dataset(tmp_path, "train.parquet")
    val_ds = _make_synthetic_dataset(tmp_path, "val.parquet")
    run_cfg = _make_run_config(tmp_path, num_steps=3).model_copy(
        update={"log_every": 1, "eval_every": 1, "checkpoint_every": 1}
    )

    # Step 1 uses nll_uncond fallback (2.4); steps 2 and 3 return NaN / -inf and must not win.
    metrics_by_step: dict[int, dict[str, float]] = {
        1: {"nll_uncond": 2.4},
        2: {"nll_uncond": float("nan")},
        3: {"nll_cond": float("-inf"), "nll_uncond": 1.0},
    }

    def eval_fn(
        state: train.TrainState,
        dataset: data_source.ProteinDataset,
        rng: jax.Array,
    ) -> dict[str, float]:
        del dataset, rng
        return metrics_by_step[int(state.step)]

    run_dir = train.train_loop(run_cfg, train_ds, val_ds, eval_fn=eval_fn)
    ckpt_dir = run_dir / config_lib.ArtifactName.CHECKPOINTS_DIR
    best_path = ckpt_dir / config_lib.CheckpointName.BEST
    latest_path = ckpt_dir / config_lib.CheckpointName.LATEST

    denoiser = denoiser_lib.ProteinDenoiser(config=run_cfg.train.model)
    template = train.init_train_state(
        jax.random.key(0), denoiser, run_cfg.train, _make_batch(pad_len=16)
    )
    assert int(checkpoint.load_checkpoint(latest_path, template).step) == 3
    assert int(checkpoint.load_checkpoint(best_path, template).step) == 1


def _read_metrics_jsonl(path: pathlib.Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _make_run_config(tmp_path: pathlib.Path, *, num_steps: int = 4) -> config_lib.RunConfig:
    return config_lib.RunConfig(
        data=config_lib.DataConfig(buckets=(16, 32), min_seq_len=4, max_seq_len=30),
        train=_micro_train_config(warmup_steps=2, decay_steps=10, ema_decay=0.9),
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


def test_train_loop_end_to_end_and_resume(tmp_path: pathlib.Path):
    train_ds = _make_synthetic_dataset(tmp_path, "train.parquet")
    val_ds = _make_synthetic_dataset(tmp_path, "val.parquet")
    base_run_cfg = _make_run_config(tmp_path, num_steps=4)

    val_scores_by_step = {2: 2.5, 4: 2.1, 6: 2.3, 7: 1.8}
    eval_calls: list[int] = []

    def mock_eval(
        state: train.TrainState,
        dataset: data_source.ProteinDataset,
        rng: jax.Array,
    ) -> dict[str, float]:
        del dataset, rng
        step_num = int(state.step)
        eval_calls.append(step_num)
        return {"nll_cond": val_scores_by_step[step_num], "nll_uncond": 3.0}

    # Phase 1: fresh run for steps 1..4.
    run_dir = train.train_loop(base_run_cfg, train_ds, val_ds, eval_fn=mock_eval)
    assert run_dir.parent == base_run_cfg.output_dir
    assert eval_calls == [2, 4]

    config_path = run_dir / config_lib.ArtifactName.CONFIG
    metrics_path = run_dir / config_lib.ArtifactName.METRICS
    ckpt_dir = run_dir / config_lib.ArtifactName.CHECKPOINTS_DIR
    latest_path = ckpt_dir / config_lib.CheckpointName.LATEST
    best_path = ckpt_dir / config_lib.CheckpointName.BEST

    assert config_path.is_file()
    restored_cfg = config_lib.RunConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
    assert restored_cfg.output_dir == run_dir
    assert latest_path.is_file()
    assert best_path.is_file()
    assert any(p.name.startswith("events.out.tfevents") for p in run_dir.iterdir())

    denoiser = denoiser_lib.ProteinDenoiser(config=base_run_cfg.train.model)
    template = train.init_train_state(
        jax.random.key(0), denoiser, base_run_cfg.train, _make_batch(pad_len=16)
    )
    assert int(checkpoint.load_checkpoint(latest_path, template).step) == 4
    assert int(checkpoint.load_checkpoint(best_path, template).step) == 4

    records_phase1 = _read_metrics_jsonl(metrics_path)
    train_records_1 = [r for r in records_phase1 if r["split"] == "train"]
    assert [r["step"] for r in train_records_1] == [2, 4]
    assert [r["step"] for r in records_phase1 if r["split"] == "val"] == [2, 4]
    required_train_keys = {
        "loss_total",
        "loss_mdlm",
        "loss_active_region",
        "grad_norm",
        "lr",
        "real_aa_per_sec",
        "pad_frac",
    }
    for rec in train_records_1:
        assert required_train_keys.issubset(rec.keys())
        assert all(math.isfinite(float(str(rec[key]))) for key in required_train_keys)

    # Phase 2: resume steps 4 -> 6 with worse val metric (2.3 > 2.1); best.msgpack stays at step 4.
    resumed_dir_6 = train.train_loop(
        base_run_cfg.model_copy(update={"num_steps": 6}),
        train_ds,
        val_ds,
        eval_fn=mock_eval,
        resume_dir=run_dir,
    )
    assert resumed_dir_6 == run_dir
    assert int(checkpoint.load_checkpoint(latest_path, template).step) == 6
    assert int(checkpoint.load_checkpoint(best_path, template).step) == 4

    # Phase 3: auto-resume via output_dir=run_dir for steps 6 -> 7 with better val metric (1.8).
    resume_cfg_7 = base_run_cfg.model_copy(update={"output_dir": run_dir, "num_steps": 7})
    resumed_dir_7 = train.train_loop(resume_cfg_7, train_ds, val_ds, eval_fn=mock_eval)
    assert resumed_dir_7 == run_dir
    assert eval_calls == [2, 4, 6, 7]
    assert int(checkpoint.load_checkpoint(latest_path, template).step) == 7
    assert int(checkpoint.load_checkpoint(best_path, template).step) == 7

    records_final = _read_metrics_jsonl(metrics_path)
    assert [r["step"] for r in records_final if r["split"] == "train"] == [2, 4, 6, 7]
    assert [r["step"] for r in records_final if r["split"] == "val"] == [2, 4, 6, 7]

    # Phase 4: resuming when already at num_steps is a clean no-op.
    assert train.train_loop(resume_cfg_7, train_ds, val_ds, eval_fn=mock_eval) == run_dir
    assert eval_calls == [2, 4, 6, 7]
