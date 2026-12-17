"""End-to-end tests for train, eval, and sample runners plus CLI entrypoints."""

import json
import math
import pathlib
import shutil
import subprocess
import sys

import pytest

from tinyprot import config as config_lib
from tinyprot import runner
from tinyprot.data import vocab
from tinyprot.model import denoiser as denoiser_lib
from tinyprot.training import _test_utils as test_utils
from tinyprot.training import checkpoint
from tinyprot.training import train as train_lib


def _read_fasta(path: pathlib.Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks)))
            header = line[1:]
            chunks = []
        else:
            chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


def _make_run_cfg(
    root: pathlib.Path,
    data_cfg: config_lib.DataConfig,
    *,
    sampling_cfg: config_lib.SamplingConfig | None = None,
    num_steps: int = 1,
    eval_every: int = 1,
    val_num_samples: int = 0,
    eval_batch_size: int = 4,
    decay_steps: int = 2,
) -> config_lib.RunConfig:
    return config_lib.RunConfig(
        data=data_cfg,
        train=config_lib.TrainConfig(
            model=test_utils.micro_model_config(max_seq_len=64),
            learning_rate=1e-3,
            warmup_steps=1,
            decay_steps=decay_steps,
            ema_decay=0.9,
        ),
        sampling=sampling_cfg or config_lib.SamplingConfig(num_steps=2),
        output_dir=root / "runs",
        batch_size=2,
        eval_batch_size=eval_batch_size,
        num_steps=num_steps,
        log_every=1,
        eval_every=eval_every,
        checkpoint_every=eval_every,
        val_num_t_draws=1,
        val_num_samples=val_num_samples,
        seed=7,
    )


def _verify_sample_modes(
    run_dir: pathlib.Path,
    data_cfg: config_lib.DataConfig,
    sampling_cfg: config_lib.SamplingConfig,
    tmp_path: pathlib.Path,
) -> None:
    de_novo_fasta = tmp_path / "de_novo.fasta"
    de_novo_seqs = runner.run_sample(
        config_lib.SampleConfig(
            checkpoint_dir=run_dir,
            sampling=sampling_cfg,
            length=22,
            num_samples=2,
            output_fasta=de_novo_fasta,
            seed=19,
        )
    )
    assert len(de_novo_seqs) == 2
    fasta_records = _read_fasta(de_novo_fasta)
    assert len(fasta_records) == 2
    for header, seq in fasta_records:
        assert "prompt=de_novo[22]" in header
        assert "seed=19" in header
        assert len(seq) == 22
        assert vocab.is_canonical_sequence(seq)

    motif_fasta = tmp_path / "motifs.fasta"
    motif_seqs = runner.run_sample(
        config_lib.SampleConfig(
            checkpoint_dir=run_dir,
            metadata_path=data_cfg.metadata_path,
            sampling=sampling_cfg,
            prompts=("MKTLLV[8]GKLPA", "[6]MKTLLV[6]"),
            num_samples=1,
            superkingdom="Bacteria",
            fold_family="PF00001",
            gravy=0.4,
            net_charge_per_res=0.05,
            isoelectric_point=7.5,
            aromaticity=0.1,
            frac_charged=0.2,
            output_fasta=motif_fasta,
            seed=23,
        )
    )
    assert len(motif_seqs) == 2
    motif_records = _read_fasta(motif_fasta)
    assert len(motif_records) == 2

    hdr_inpaint, seq_inpaint = motif_records[0]
    assert "prompt=MKTLLV[8]GKLPA" in hdr_inpaint
    assert "target_sk=Bacteria" in hdr_inpaint
    assert "target_pfam=PF00001" in hdr_inpaint
    assert len(seq_inpaint) == 19
    assert seq_inpaint.startswith("MKTLLV")
    assert seq_inpaint.endswith("GKLPA")
    assert vocab.is_canonical_sequence(seq_inpaint)

    hdr_outpaint, seq_outpaint = motif_records[1]
    assert "prompt=[6]MKTLLV[6]" in hdr_outpaint
    assert len(seq_outpaint) == 18
    assert seq_outpaint[6:12] == "MKTLLV"
    assert vocab.is_canonical_sequence(seq_outpaint)


def test_end_to_end_train_resume_eval_and_sample(tmp_path: pathlib.Path):
    data_cfg, _ = test_utils.create_synthetic_data_dir(tmp_path)
    sampling_cfg = config_lib.SamplingConfig(
        sampler=config_lib.SamplerType.REMDM,
        num_steps=3,
        temperature=1.0,
        cfg_scale=1.5,
        remask_rate=0.1,
    )
    run_cfg = _make_run_cfg(
        tmp_path,
        data_cfg,
        sampling_cfg=sampling_cfg,
        num_steps=3,
        eval_every=3,
        val_num_samples=4,
        decay_steps=5,
    )

    # 1. Train for 3 steps with real Tier 2 validation callback.
    run_dir = runner.run_train(run_cfg)
    ckpt_dir = run_dir / config_lib.ArtifactName.CHECKPOINTS_DIR
    for path in (
        run_dir / config_lib.ArtifactName.CONFIG,
        run_dir / config_lib.ArtifactName.METRICS,
        ckpt_dir / config_lib.CheckpointName.LATEST,
        ckpt_dir / config_lib.CheckpointName.BEST,
    ):
        assert path.is_file()

    # 2. Resume for 2 more steps (total 5).
    resumed_dir = runner.run_train(
        run_cfg.model_copy(update={"num_steps": 5, "eval_every": 5}), resume_dir=run_dir
    )
    assert resumed_dir == run_dir
    records = [
        json.loads(line)
        for line in (run_dir / config_lib.ArtifactName.METRICS)
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [rec["step"] for rec in records if rec["split"] == "val"] == [3, 5]

    # 3. Tier 3 full test evaluation (including real pyhmmer retrieval & pyopal diversity).
    eval_cfg = config_lib.EvalConfig(
        checkpoint_dir=run_cfg.output_dir,
        sampling=sampling_cfg,
        split=config_lib.Split.TEST,
        checkpoint_name=config_lib.CheckpointName.BEST,
        use_ema=True,
        fast=False,
        batch_size=4,
        num_t_draws=1,
        num_uncond_samples=3,
        num_cond_samples=3,
        family_samples_per_family=1,
        num_inpaint_samples=2,
        num_within_cond_targets=2,
        within_cond_k=2,
        run_retrieval=True,
        run_diversity=True,
        seed=11,
    )
    test_metrics = runner.run_eval(eval_cfg)
    metrics_json_path = run_dir / config_lib.ArtifactName.TEST_METRICS
    assert metrics_json_path.is_file()
    assert json.loads(metrics_json_path.read_text(encoding="utf-8")).keys() == test_metrics.keys()
    assert test_metrics["inpaint_sample/clamp_integrity"] == 1.0
    for key in (
        "nll_uncond",
        "nll_physchem_only",
        "nll_family_only",
        "nll_full_cond",
        "novelty/median_nn_id",
        "retrieval/novel_family_top1_acc",
        "diversity/global_pw_id_mean",
        "diversity/within_inpaint_pos_entropy",
    ):
        assert math.isfinite(test_metrics[key])

    # 4. Fast Tier 2 evaluation via --fast writing to a custom output path.
    fast_out = tmp_path / "fast_val_metrics.json"
    fast_metrics = runner.run_eval(
        eval_cfg.model_copy(
            update={
                "split": config_lib.Split.VAL,
                "fast": True,
                "use_ema": False,
                "num_cond_samples": 2,
                "num_uncond_samples": 2,
                "output_path": fast_out,
            }
        )
    )
    assert fast_out.is_file()
    assert {"nll_cond", "outpaint_n_init_M_acc"}.issubset(fast_metrics.keys())

    # 5. Sample in de novo, inpainting, outpainting, and conditioned modes.
    _verify_sample_modes(run_dir, data_cfg, sampling_cfg, tmp_path)


def test_run_eval_and_sample_ignore_stale_cwd_metadata_and_preserve_test_metrics(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    custom_root = tmp_path / "custom_exp"
    data_cfg, _ = test_utils.create_synthetic_data_dir(custom_root)
    sampling_cfg = config_lib.SamplingConfig(num_steps=2)
    run_dir = runner.run_train(_make_run_cfg(custom_root, data_cfg, sampling_cfg=sampling_cfg))

    # Plant an unrelated/corrupt default data/metadata.json in CWD; both run_eval and
    # run_sample must prefer saved_run_config.data instead of silently loading CWD data.
    cwd_dir = tmp_path / "workdir"
    (cwd_dir / "data").mkdir(parents=True)
    (cwd_dir / "data" / "metadata.json").write_text("{not valid json", encoding="utf-8")
    monkeypatch.chdir(cwd_dir)

    test_metrics = runner.run_eval(
        config_lib.EvalConfig(
            checkpoint_dir=run_dir,
            sampling=sampling_cfg,
            split=config_lib.Split.TEST,
            fast=False,
            batch_size=4,
            num_t_draws=1,
            num_cond_samples=0,
            num_uncond_samples=0,
            num_inpaint_samples=0,
            run_retrieval=False,
            run_diversity=False,
        )
    )
    test_metrics_path = run_dir / config_lib.ArtifactName.TEST_METRICS
    assert test_metrics_path.is_file()
    original_test_text = test_metrics_path.read_text(encoding="utf-8")
    assert "nll_full_cond" in test_metrics

    # Running --split VAL --fast without --output-path writes val_metrics_fast.json
    # and does NOT clobber test_metrics.json.
    fast_metrics = runner.run_eval(
        config_lib.EvalConfig(
            checkpoint_dir=run_dir,
            sampling=sampling_cfg,
            split=config_lib.Split.VAL,
            fast=True,
            batch_size=4,
            num_t_draws=1,
            num_cond_samples=0,
            num_uncond_samples=0,
        )
    )
    assert "nll_cond" in fast_metrics
    assert (run_dir / "val_metrics_fast.json").is_file()
    assert test_metrics_path.read_text(encoding="utf-8") == original_test_text

    # Sampling without explicit --metadata-path inherits custom metadata from config.json.
    sampled = runner.run_sample(
        config_lib.SampleConfig(
            checkpoint_dir=run_dir,
            sampling=sampling_cfg,
            length=16,
            num_samples=1,
            fold_family="PF00001",
        )
    )
    assert len(sampled) == 1
    assert len(sampled[0]) == 16
    assert vocab.is_canonical_sequence(sampled[0])

    with pytest.raises(ValueError, match="Unknown superkingdom"):
        runner.run_sample(
            config_lib.SampleConfig(
                checkpoint_dir=run_dir, length=16, num_samples=1, superkingdom="Atlantis"
            )
        )


@pytest.mark.parametrize(
    ("main_fn_name", "run_fn_name", "return_value"),
    (
        ("train_main", "run_train", pathlib.Path("runs/demo")),
        ("eval_main", "run_eval", {"nll_cond": 1.5}),
        ("sample_main", "run_sample", ("MKTLLV",)),
    ),
)
def test_cli_main_entrypoints_return_none(
    monkeypatch: pytest.MonkeyPatch,
    main_fn_name: str,
    run_fn_name: str,
    return_value: object,
):
    called: list[object] = []

    def fake_run(cfg: object) -> object:
        called.append(cfg)
        return return_value

    monkeypatch.setattr(runner, run_fn_name, fake_run)
    assert getattr(runner, main_fn_name)([]) is None
    assert len(called) == 1


@pytest.mark.parametrize("script_name", ("tinyprot-train", "tinyprot-eval", "tinyprot-sample"))
def test_cli_console_scripts_help(script_name: str):
    script_path = pathlib.Path(sys.executable).parent / script_name
    assert script_path.is_file(), f"Console script not installed: {script_path}"
    proc = subprocess.run(  # noqa: S603
        [str(script_path), "--help"], check=False, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    assert script_name in proc.stdout


@pytest.mark.parametrize(
    ("has_explicit", "has_bundle", "has_saved", "has_default", "expected_source"),
    (
        (True, True, True, True, "explicit"),
        (True, False, False, False, "explicit"),
        (False, True, True, True, "bundle"),
        (False, False, True, True, "saved"),
        (False, False, False, True, "default"),
    ),
)
def test_resolve_sample_metadata_path_precedence(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    has_explicit: bool,
    has_bundle: bool,
    has_saved: bool,
    has_default: bool,
    expected_source: str,
):
    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)

    run_dir = tmp_path / "run_bundle"
    run_dir.mkdir()
    explicit_path = tmp_path / "explicit_meta.json"
    bundle_path = run_dir / config_lib.ArtifactName.METADATA
    saved_path = tmp_path / "saved_meta.json"
    default_path = config_lib.DEFAULT_DATA_CONFIG.metadata_path

    if has_bundle:
        bundle_path.write_text("{}", encoding="utf-8")
    if has_saved:
        saved_path.write_text("{}", encoding="utf-8")
    if has_default:
        default_path.parent.mkdir(parents=True, exist_ok=True)
        default_path.write_text("{}", encoding="utf-8")

    sample_cfg = config_lib.SampleConfig(
        checkpoint_dir=run_dir,
        metadata_path=explicit_path if has_explicit else None,
    )
    saved_cfg = config_lib.RunConfig(
        data=config_lib.DataConfig(
            metadata_path=saved_path,
            buckets=(64,),
            min_seq_len=8,
            max_seq_len=62,
        ),
        train=config_lib.TrainConfig(model=test_utils.micro_model_config(max_seq_len=64)),
    )
    resolved = runner._resolve_sample_metadata_path(sample_cfg, run_dir, saved_cfg)
    expected = {
        "explicit": explicit_path,
        "bundle": bundle_path,
        "saved": saved_path,
        "default": default_path,
    }[expected_source]
    assert resolved == expected


def test_resolve_sample_metadata_path_missing_raises_actionable_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    cwd_dir = tmp_path / "empty_cwd"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)

    run_dir = tmp_path / "run_bundle"
    run_dir.mkdir()
    saved_cfg = config_lib.RunConfig(
        data=config_lib.DataConfig(
            metadata_path=tmp_path / "missing_saved.json",
            buckets=(64,),
            min_seq_len=8,
            max_seq_len=62,
        ),
        train=config_lib.TrainConfig(model=test_utils.micro_model_config(max_seq_len=64)),
    )
    with pytest.raises(FileNotFoundError, match="--metadata-path") as exc_info:
        runner._resolve_sample_metadata_path(
            config_lib.SampleConfig(checkpoint_dir=run_dir),
            run_dir,
            saved_cfg,
        )
    message = str(exc_info.value)
    assert str(run_dir / config_lib.ArtifactName.METADATA) in message
    assert str(saved_cfg.data.metadata_path) in message


def test_run_sample_standalone_lean_checkpoint_bundle(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    data_cfg, _ = test_utils.create_synthetic_data_dir(tmp_path / "train_data")
    sampling_cfg = config_lib.SamplingConfig(num_steps=2, cfg_scale=1.5)
    run_cfg = _make_run_cfg(tmp_path / "train_out", data_cfg, sampling_cfg=sampling_cfg)
    run_dir = runner.run_train(run_cfg)

    # Sample once from the full TrainState checkpoint as reference.
    ref_seqs = runner.run_sample(
        config_lib.SampleConfig(
            checkpoint_dir=run_dir,
            sampling=sampling_cfg,
            length=18,
            num_samples=2,
            fold_family="PF00001",
            seed=31,
        )
    )

    # Export a lean inference-only checkpoint and assemble a self-contained bundle
    # with config.json pointing to a nonexistent metadata path.
    saved_cfg = config_lib.RunConfig.model_validate_json(
        (run_dir / config_lib.ArtifactName.CONFIG).read_text(encoding="utf-8")
    )
    denoiser = denoiser_lib.ProteinDenoiser(config=saved_cfg.train.model)
    bundle_dir = tmp_path / "standalone_bundle"
    bundle_ckpt = (
        bundle_dir / config_lib.ArtifactName.CHECKPOINTS_DIR / config_lib.CheckpointName.BEST
    )
    full_ckpt = run_dir / config_lib.ArtifactName.CHECKPOINTS_DIR / config_lib.CheckpointName.BEST
    checkpoint.export_inference_checkpoint(
        full_ckpt,
        bundle_ckpt,
        runner._build_variables_template(denoiser),
        use_ema=True,
    )
    assert bundle_ckpt.stat().st_size < full_ckpt.stat().st_size

    portable_cfg = saved_cfg.model_copy(
        update={
            "data": saved_cfg.data.model_copy(
                update={"metadata_path": pathlib.Path("/nonexistent/metadata.json")}
            )
        }
    )
    (bundle_dir / config_lib.ArtifactName.CONFIG).write_text(
        portable_cfg.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    shutil.copy2(data_cfg.metadata_path, bundle_dir / config_lib.ArtifactName.METADATA)

    # Run from an empty working directory with no data/ directory and guard against
    # any optimizer/TrainState allocation during inference loading.
    empty_cwd = tmp_path / "empty_workdir"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)

    def _forbid_train_state_init(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("Inference must not allocate TrainState or optimizer state.")

    monkeypatch.setattr(train_lib, "init_train_state", _forbid_train_state_init)

    bundle_seqs = runner.run_sample(
        config_lib.SampleConfig(
            checkpoint_dir=bundle_dir,
            sampling=sampling_cfg,
            length=18,
            num_samples=2,
            fold_family="PF00001",
            seed=31,
        )
    )
    assert bundle_seqs == ref_seqs
    for seq in bundle_seqs:
        assert len(seq) == 18
        assert vocab.is_canonical_sequence(seq)
