"""End-to-end tests for train, eval, and sample runners plus CLI entrypoints."""

import json
import math
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

from tinyprot import config as config_lib
from tinyprot import runner
from tinyprot.data import prompts as prompts_lib
from tinyprot.data import vocab
from tinyprot.model import denoiser as denoiser_lib
from tinyprot.training import checkpoint, test_utils
from tinyprot.training import train as train_lib

_ART = config_lib.ArtifactName
_CKPT = config_lib.CheckpointName
_FAST_SAMPLING = config_lib.SamplingConfig(num_steps=2, cfg_scale=1.5)


def _read_fasta(path: pathlib.Path) -> tuple[tuple[str, str], ...]:
    return tuple(
        (lines[0], "".join(lines[1:]))
        for block in path.read_text(encoding="utf-8").split(">")[1:]
        if (lines := [line.strip() for line in block.splitlines() if line.strip()])
    )


def _assert_canonical(seq: str, expected_len: int) -> None:
    assert len(seq) == expected_len
    assert vocab.is_canonical_sequence(seq)


def _make_run_cfg(
    root: pathlib.Path, data_cfg: config_lib.DataConfig, *, decay_steps: int = 2, **kw: object
) -> config_lib.RunConfig:
    train_cfg = test_utils.micro_train_config(
        max_seq_len=64, warmup_steps=1, decay_steps=decay_steps, ema_decay=0.9
    )
    return config_lib.RunConfig(
        data=data_cfg,
        train=train_cfg,
        sampling=_FAST_SAMPLING,
        output_dir=root / "runs",
        batch_size=2,
        eval_batch_size=4,
        num_steps=1,
        log_every=1,
        eval_every=1,
        checkpoint_every=1,
        val_num_t_draws=1,
        val_num_samples=0,
        seed=7,
    ).model_copy(update=kw)


def _make_eval_cfg(checkpoint_dir: pathlib.Path, **kw: object) -> config_lib.EvalConfig:
    return config_lib.EvalConfig(
        checkpoint_dir=checkpoint_dir,
        sampling=_FAST_SAMPLING,
        batch_size=4,
        num_t_draws=1,
        num_cond_samples=0,
        num_uncond_samples=0,
        num_inpaint_samples=0,
        run_retrieval=False,
        run_diversity=False,
    ).model_copy(update=kw)


def _sample_cfg(checkpoint_dir: pathlib.Path, **kw: object) -> config_lib.SampleConfig:
    return config_lib.SampleConfig(
        checkpoint_dir=checkpoint_dir, sampling=_FAST_SAMPLING
    ).model_copy(update=kw)


@pytest.fixture(scope="module")
def trained_micro_run(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[pathlib.Path, config_lib.DataConfig]:
    root = tmp_path_factory.mktemp("runner_micro")
    data_cfg, _ = test_utils.create_synthetic_data_dir(root)
    return runner.run_train(_make_run_cfg(root, data_cfg)), data_cfg


def _verify_sample_modes(
    run_dir: pathlib.Path,
    data_cfg: config_lib.DataConfig,
    sampling_cfg: config_lib.SamplingConfig,
    tmp_path: pathlib.Path,
) -> None:
    de_novo_fasta, motif_fasta = tmp_path / "de_novo.fasta", tmp_path / "motifs.fasta"
    de_novo_seqs = runner.run_sample(
        _sample_cfg(
            run_dir,
            sampling=sampling_cfg,
            length=22,
            num_samples=2,
            output_fasta=de_novo_fasta,
            seed=19,
        )
    )
    fasta_records = _read_fasta(de_novo_fasta)
    assert len(de_novo_seqs) == len(fasta_records) == 2
    for header, seq in fasta_records:
        assert {"prompt=de_novo[22]", "seed=19"} <= set(header.split())
        _assert_canonical(seq, 22)

    motif_cfg = _sample_cfg(
        run_dir,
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
    assert len(runner.run_sample(motif_cfg)) == 2
    (hdr_in, seq_in), (hdr_out, seq_out) = _read_fasta(motif_fasta)
    assert {"prompt=MKTLLV[8]GKLPA", "target_sk=Bacteria", "target_pfam=PF00001"} <= set(
        hdr_in.split()
    )
    _assert_canonical(seq_in, 19)
    assert (seq_in[:6], seq_in[-5:]) == ("MKTLLV", "GKLPA")
    assert "prompt=[6]MKTLLV[6]" in hdr_out
    _assert_canonical(seq_out, 18)
    assert seq_out[6:12] == "MKTLLV"


def test_end_to_end_train_resume_eval_and_sample(tmp_path: pathlib.Path):
    data_cfg, _ = test_utils.create_synthetic_data_dir(tmp_path)
    sampling_cfg = config_lib.SamplingConfig(
        sampler=config_lib.SamplerType.REMDM, num_steps=3, cfg_scale=1.5, remask_rate=0.1
    )
    run_cfg = _make_run_cfg(
        tmp_path,
        data_cfg,
        sampling=sampling_cfg,
        num_steps=3,
        eval_every=3,
        checkpoint_every=3,
        val_num_samples=4,
        decay_steps=5,
    )

    # 1. Train 3 steps with real Tier 2 validation callback, then resume for 2 more steps.
    run_dir = runner.run_train(run_cfg)
    ckpt_dir = run_dir / _ART.CHECKPOINTS_DIR
    artifacts = (
        run_dir / _ART.CONFIG,
        run_dir / _ART.METRICS,
        ckpt_dir / _CKPT.LATEST,
        ckpt_dir / _CKPT.BEST,
    )
    assert all(p.is_file() for p in artifacts)

    resumed_cfg = run_cfg.model_copy(update={"num_steps": 5, "eval_every": 5})
    assert runner.run_train(resumed_cfg, resume_dir=run_dir) == run_dir
    records = [
        json.loads(line)
        for line in (run_dir / _ART.METRICS).read_text(encoding="utf-8").splitlines()
    ]
    assert [rec["step"] for rec in records if rec["split"] == "val"] == [3, 5]

    # 2. Tier 3 full test evaluation (real pyhmmer retrieval & pyopal diversity).
    eval_cfg = _make_eval_cfg(
        run_cfg.output_dir,
        sampling=sampling_cfg,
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
    saved_keys = json.loads((run_dir / _ART.TEST_METRICS).read_text(encoding="utf-8")).keys()
    assert saved_keys == test_metrics.keys()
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

    # 3. Fast Tier 2 evaluation via --fast writing to a custom output path.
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
    assert {"nll_cond", "outpaint_n_init_M_acc"} <= fast_metrics.keys()

    # 4. Sample in de novo, inpainting, outpainting, and conditioned modes.
    _verify_sample_modes(run_dir, data_cfg, sampling_cfg, tmp_path)


def test_run_eval_and_sample_ignore_stale_cwd_metadata_and_preserve_test_metrics(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    custom_root = tmp_path / "custom_exp"
    data_cfg, _ = test_utils.create_synthetic_data_dir(custom_root)
    run_dir = runner.run_train(_make_run_cfg(custom_root, data_cfg))

    cwd_dir = tmp_path / "workdir"
    (cwd_dir / "data").mkdir(parents=True)
    (cwd_dir / "data" / "metadata.json").write_text("{not valid json", encoding="utf-8")
    monkeypatch.chdir(cwd_dir)

    base_eval = _make_eval_cfg(run_dir)
    assert "nll_full_cond" in runner.run_eval(base_eval)
    test_metrics_path = run_dir / _ART.TEST_METRICS
    original_test_text = test_metrics_path.read_text(encoding="utf-8")

    # --split VAL --fast writes val_metrics_fast.json and does NOT clobber test_metrics.json.
    assert "nll_cond" in runner.run_eval(
        base_eval.model_copy(update={"split": config_lib.Split.VAL, "fast": True})
    )
    assert (run_dir / "val_metrics_fast.json").is_file()
    assert test_metrics_path.read_text(encoding="utf-8") == original_test_text

    # Sampling without explicit --metadata-path inherits custom metadata from config.json.
    sampled = runner.run_sample(
        _sample_cfg(run_dir, length=16, num_samples=1, fold_family="PF00001")
    )
    assert len(sampled) == 1
    _assert_canonical(sampled[0], 16)


@pytest.mark.parametrize(
    ("main_fn_name", "run_fn_name", "return_value"),
    (
        ("train_main", "run_train", pathlib.Path("runs/demo")),
        ("eval_main", "run_eval", {"nll_cond": 1.5}),
        ("sample_main", "run_sample", ("MKTLLV",)),
    ),
)
def test_cli_main_entrypoints_return_none(
    monkeypatch: pytest.MonkeyPatch, main_fn_name: str, run_fn_name: str, return_value: object
):
    called: list[object] = []

    def _fake_run(cfg: object) -> object:
        called.append(cfg)
        return return_value

    monkeypatch.setattr(runner, run_fn_name, _fake_run)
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
    ("flags", "expected_source"),
    (
        ((True, True, True, True), "explicit"),
        ((True, False, False, False), "explicit"),
        ((False, True, True, True), "bundle"),
        ((False, False, True, True), "saved"),
        ((False, False, False, True), "default"),
        ((False, False, False, False), None),
    ),
)
def test_resolve_sample_metadata_path_precedence_and_missing(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[bool, bool, bool, bool],
    expected_source: str | None,
):
    cwd_dir, run_dir = tmp_path / "cwd", tmp_path / "run_bundle"
    cwd_dir.mkdir()
    run_dir.mkdir()
    monkeypatch.chdir(cwd_dir)

    has_explicit, has_bundle, has_saved, has_default = flags
    paths = {
        "explicit": tmp_path / "explicit_meta.json",
        "bundle": run_dir / _ART.METADATA,
        "saved": tmp_path / "saved_meta.json",
        "default": config_lib.DEFAULT_DATA_CONFIG.metadata_path,
    }
    for key, present in (("bundle", has_bundle), ("saved", has_saved), ("default", has_default)):
        if present:
            paths[key].parent.mkdir(parents=True, exist_ok=True)
            paths[key].write_text("{}", encoding="utf-8")

    sample_cfg = config_lib.SampleConfig(
        checkpoint_dir=run_dir, metadata_path=paths["explicit"] if has_explicit else None
    )
    saved_cfg = config_lib.DEFAULT_RUN_CONFIG.model_copy(
        update={"data": config_lib.DataConfig(metadata_path=paths["saved"])}
    )
    if expected_source is None:
        with pytest.raises(FileNotFoundError, match="--metadata-path") as exc_info:
            runner._resolve_sample_metadata_path(sample_cfg, run_dir, saved_cfg)
        assert str(paths["bundle"]) in str(exc_info.value)
        assert str(paths["saved"]) in str(exc_info.value)
    else:
        assert (
            runner._resolve_sample_metadata_path(sample_cfg, run_dir, saved_cfg)
            == paths[expected_source]
        )


def test_run_sample_standalone_lean_checkpoint_bundle(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    trained_micro_run: tuple[pathlib.Path, config_lib.DataConfig],
):
    run_dir, data_cfg = trained_micro_run
    base_sample = _sample_cfg(run_dir, length=18, num_samples=2, fold_family="PF00001", seed=31)
    ref_seqs = runner.run_sample(base_sample)

    saved_cfg = config_lib.RunConfig.model_validate_json(
        (run_dir / _ART.CONFIG).read_text(encoding="utf-8")
    )
    denoiser = denoiser_lib.ProteinDenoiser(config=saved_cfg.train.model)
    bundle_dir = tmp_path / "standalone_bundle"
    bundle_ckpt = checkpoint.export_inference_checkpoint(
        run_dir / _ART.CHECKPOINTS_DIR / _CKPT.BEST,
        bundle_dir / _ART.CHECKPOINTS_DIR / _CKPT.BEST,
        runner._build_variables_template(denoiser),
        use_ema=True,
    )
    assert bundle_ckpt.stat().st_size < (run_dir / _ART.CHECKPOINTS_DIR / _CKPT.BEST).stat().st_size

    portable_data = saved_cfg.data.model_copy(
        update={"metadata_path": pathlib.Path("/nonexistent/metadata.json")}
    )
    (bundle_dir / _ART.CONFIG).write_text(
        saved_cfg.model_copy(update={"data": portable_data}).model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    shutil.copy2(data_cfg.metadata_path, bundle_dir / _ART.METADATA)

    empty_cwd = tmp_path / "empty_workdir"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)

    def _forbid_init_train_state(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Must not allocate TrainState.")

    monkeypatch.setattr(train_lib, "init_train_state", _forbid_init_train_state)

    bundle_seqs = runner.run_sample(base_sample.model_copy(update={"checkpoint_dir": bundle_dir}))
    assert bundle_seqs == ref_seqs
    for seq in bundle_seqs:
        _assert_canonical(seq, 18)


@pytest.mark.parametrize(
    ("kind", "extra", "exc_type", "match"),
    (
        ("missing_dir", {}, FileNotFoundError, "No checkpoints directory found"),
        ("file_as_dir", {}, FileNotFoundError, "got a file"),
        ("missing_config", {}, FileNotFoundError, "Saved run config not found"),
        ("missing_ckpt", {}, FileNotFoundError, "Available checkpoints"),
        ("run", {"metadata_path": pathlib.Path("/no.json")}, FileNotFoundError, "Dataset metadata"),
        ("run", {"prompt": "mkt_invalid"}, ValueError, "Invalid prompt character"),
        ("run", {"length": 16, "superkingdom": "Atlantis"}, ValueError, "Unknown superkingdom"),
        ("run", {"length": 999}, ValueError, "exceeds max_seq_len"),
    ),
)
def test_run_sample_user_facing_errors(
    tmp_path: pathlib.Path,
    trained_micro_run: tuple[pathlib.Path, config_lib.DataConfig],
    kind: str,
    extra: dict[str, object],
    *,
    exc_type: type[Exception],
    match: str,
):
    run_dir, _ = trained_micro_run
    if kind == "run":
        target = run_dir
    elif kind == "missing_dir":
        target = tmp_path / "missing_run"
    elif kind == "file_as_dir":
        target = run_dir / _ART.CHECKPOINTS_DIR / _CKPT.BEST
    else:
        target = tmp_path / kind
        (target / _ART.CHECKPOINTS_DIR).mkdir(parents=True)
        if kind == "missing_ckpt":
            shutil.copy2(run_dir / _ART.CONFIG, target / _ART.CONFIG)
    with pytest.raises(exc_type, match=match):
        runner.run_sample(_sample_cfg(target, **extra))


def test_sample_has_no_optional_extra_or_gcloud_requirement(
    trained_micro_run: tuple[pathlib.Path, config_lib.DataConfig],
):
    run_dir, _ = trained_micro_run
    probe = (
        "import pathlib, sys\n"
        "for mod in ('pyhmmer', 'pyopal', 'httpx'): sys.modules[mod] = None\n"
        "from tinyprot import config, runner\n"
        "from tinyprot.data import vocab\n"
        "seqs = runner.run_sample(config.SampleConfig(\n"
        f"    checkpoint_dir=pathlib.Path({str(run_dir)!r}),\n"
        "    sampling=config.SamplingConfig(num_steps=2, cfg_scale=1.0),\n"
        "    length=12, num_samples=1, seed=5))\n"
        "assert len(seqs) == 1 and len(seqs[0]) == 12 and vocab.is_canonical_sequence(seqs[0])\n"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", probe],
        env={**os.environ, "PATH": ""},
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_build_sample_conditioning_rejects_superkingdom_when_disabled(tmp_path: pathlib.Path):
    _, metadata = test_utils.create_synthetic_data_dir(tmp_path)
    specs = (prompts_lib.de_novo_prompt(16),)
    no_sk_cfg = config_lib.FeaturizerConfig(num_superkingdoms=0)

    _, _, cond_cat = runner._build_sample_conditioning(
        config_lib.SampleConfig(fold_family="PF00001"), specs, metadata, no_sk_cfg
    )
    assert int(cond_cat[0, 0]) == 0

    with pytest.raises(ValueError, match="without superkingdom conditioning"):
        runner._build_sample_conditioning(
            config_lib.SampleConfig(superkingdom="Bacteria"), specs, metadata, no_sk_cfg
        )
