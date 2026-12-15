"""End-to-end tests for train, eval, and sample runners plus CLI entrypoints."""

import json
import math
import pathlib
import subprocess
import sys

import pytest

from tinyprot import config as config_lib
from tinyprot import runner
from tinyprot.data import vocab
from tinyprot.training import _test_utils as test_utils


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


def _verify_sample_modes(
    run_dir: pathlib.Path,
    data_cfg: config_lib.DataConfig,
    sampling_cfg: config_lib.SamplingConfig,
    tmp_path: pathlib.Path,
) -> None:
    # De novo sampling to FASTA.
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

    # Inpainting + outpainting multi-prompt sampling with property & family conditioning.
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
    model_cfg = test_utils.micro_model_config(max_seq_len=64)
    sampling_cfg = config_lib.SamplingConfig(
        sampler=config_lib.SamplerType.REMDM,
        num_steps=3,
        temperature=1.0,
        cfg_scale=1.5,
        remask_rate=0.1,
    )
    run_cfg = config_lib.RunConfig(
        data=data_cfg,
        train=config_lib.TrainConfig(
            model=model_cfg,
            learning_rate=1e-3,
            warmup_steps=1,
            decay_steps=5,
            ema_decay=0.9,
        ),
        sampling=sampling_cfg,
        output_dir=tmp_path / "runs",
        batch_size=2,
        eval_batch_size=4,
        num_steps=3,
        log_every=1,
        eval_every=3,
        checkpoint_every=3,
        val_num_t_draws=1,
        val_num_samples=4,
        seed=7,
    )

    # 1. Train for 3 steps with real Tier 2 validation callback.
    run_dir = runner.run_train(run_cfg)
    assert (run_dir / config_lib.ArtifactName.CONFIG).is_file()
    assert (run_dir / config_lib.ArtifactName.METRICS).is_file()
    ckpt_dir = run_dir / config_lib.ArtifactName.CHECKPOINTS_DIR
    assert (ckpt_dir / config_lib.CheckpointName.LATEST).is_file()
    assert (ckpt_dir / config_lib.CheckpointName.BEST).is_file()

    # 2. Resume for 2 more steps (total 5).
    resumed_dir = runner.run_train(
        run_cfg.model_copy(update={"num_steps": 5, "eval_every": 5}),
        resume_dir=run_dir,
    )
    assert resumed_dir == run_dir
    records = [
        json.loads(line)
        for line in (run_dir / config_lib.ArtifactName.METRICS)
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    val_steps = [rec["step"] for rec in records if rec["split"] == "val"]
    assert val_steps == [3, 5]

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
    loaded_json = json.loads(metrics_json_path.read_text(encoding="utf-8"))
    assert loaded_json.keys() == test_metrics.keys()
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
        assert key in test_metrics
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
    assert "nll_cond" in fast_metrics
    assert "outpaint_n_init_M_acc" in fast_metrics

    # 5. Sample in de novo, inpainting, outpainting, and conditioned modes.
    _verify_sample_modes(run_dir, data_cfg, sampling_cfg, tmp_path)


def test_run_sample_rejects_unknown_superkingdom(tmp_path: pathlib.Path):
    data_cfg, _ = test_utils.create_synthetic_data_dir(tmp_path)
    run_cfg = config_lib.RunConfig(
        data=data_cfg,
        train=config_lib.TrainConfig(
            model=test_utils.micro_model_config(max_seq_len=64),
            warmup_steps=1,
            decay_steps=2,
        ),
        sampling=config_lib.SamplingConfig(num_steps=2),
        output_dir=tmp_path / "runs",
        batch_size=2,
        eval_batch_size=2,
        num_steps=1,
        eval_every=1,
        val_num_t_draws=1,
        val_num_samples=0,
    )
    run_dir = runner.run_train(run_cfg)
    with pytest.raises(ValueError, match="Unknown superkingdom"):
        runner.run_sample(
            config_lib.SampleConfig(
                checkpoint_dir=run_dir,
                length=16,
                num_samples=1,
                superkingdom="Atlantis",
            )
        )


def test_run_eval_and_sample_ignore_stale_cwd_metadata_and_preserve_test_metrics(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    custom_root = tmp_path / "custom_exp"
    data_cfg, _ = test_utils.create_synthetic_data_dir(custom_root)
    sampling_cfg = config_lib.SamplingConfig(num_steps=2)
    run_cfg = config_lib.RunConfig(
        data=data_cfg,
        train=config_lib.TrainConfig(
            model=test_utils.micro_model_config(max_seq_len=64),
            warmup_steps=1,
            decay_steps=2,
        ),
        sampling=sampling_cfg,
        output_dir=custom_root / "runs",
        batch_size=2,
        eval_batch_size=4,
        num_steps=1,
        eval_every=1,
        val_num_t_draws=1,
        val_num_samples=0,
    )
    run_dir = runner.run_train(run_cfg)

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


@pytest.mark.parametrize(
    "script_name",
    ("tinyprot-train", "tinyprot-eval", "tinyprot-sample"),
)
def test_cli_console_scripts_help(script_name: str):
    script_path = pathlib.Path(sys.executable).parent / script_name
    assert script_path.is_file(), f"Console script not installed: {script_path}"
    proc = subprocess.run(  # noqa: S603
        [str(script_path), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert script_name in proc.stdout
