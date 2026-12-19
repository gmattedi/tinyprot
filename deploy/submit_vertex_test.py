"""Unit tests for deploy/submit_vertex.py."""

import datetime as dt
import io
import pathlib

import gcp_common
import pytest
from rich import console as rich_console
import submit_vertex
import tyro
import yaml

from tinyprot import config as config_lib


@pytest.mark.parametrize(
    ("mode", "expected_cmd", "expected_timeout_s"),
    (
        ("smoke", "tinyprot-train", 1_800),
        ("train", "tinyprot-train", 21_600),
        ("eval", "tinyprot-eval", 3_600),
    ),
)
def test_build_job_plan_yaml_and_cli_args_parse_with_tyro(
    monkeypatch: pytest.MonkeyPatch,
    mode: submit_vertex.JobMode,
    expected_cmd: str,
    expected_timeout_s: int,
) -> None:
    monkeypatch.delenv("GCS_BUCKET", raising=False)
    cfg = submit_vertex.SubmitConfig(project="demo-proj", mode=mode, dry_run=True)
    plan = submit_vertex.build_job_plan(cfg, now=dt.datetime(2026, 12, 15, 17, 0, 0, tzinfo=dt.UTC))

    parsed_yaml = yaml.safe_load(gcp_common.dump_yaml(plan.custom_job_spec))
    assert parsed_yaml == plan.custom_job_spec
    assert parsed_yaml["scheduling"]["timeout"] == f"{expected_timeout_s}s"
    assert parsed_yaml["scheduling"]["strategy"] == "SPOT"
    assert parsed_yaml["scheduling"]["restartJobOnWorkerRestart"] is True

    container_spec = parsed_yaml["workerPoolSpecs"][0]["containerSpec"]
    assert cfg.image_name == "train"
    assert (
        container_spec["imageUri"] == "us-central1-docker.pkg.dev/demo-proj/tinyprot/train:latest"
    )
    env_map = {entry["name"]: entry["value"] for entry in container_spec["env"]}
    assert env_map["TINYPROT_REQUIRE_GPU"] == "1"
    assert env_map["JAX_COMPILATION_CACHE_DIR"] == "/gcs/demo-proj-tinyprot/tmp/jax_cache"

    args = container_spec["args"]
    assert args[0] == expected_cmd

    if expected_cmd == "tinyprot-train":
        run_cfg = tyro.cli(config_lib.RunConfig, args=args[1:])
        assert run_cfg.data.train_path == pathlib.Path("/tmp/tinyprot_data/train.parquet")
        assert run_cfg.resume is True
        if mode == "smoke":
            assert run_cfg.batch_size == 256
            assert run_cfg.num_steps == 30
            assert run_cfg.log_every == 10
            assert run_cfg.eval_every == 30
            assert run_cfg.checkpoint_every == 15
            assert run_cfg.train.warmup_steps == 5
            assert run_cfg.train.decay_steps == 30
        else:
            assert run_cfg.num_steps == 35_000
            assert run_cfg.batch_size == 256
            assert run_cfg.eval_every == 2_500
            assert run_cfg.checkpoint_every == 2_500
            assert run_cfg.train.decay_steps == 35_000
    else:
        eval_cfg = tyro.cli(config_lib.EvalConfig, args=args[1:])
        assert eval_cfg.split is config_lib.Split.TEST
        assert eval_cfg.checkpoint_name is config_lib.CheckpointName.BEST
        assert eval_cfg.data.test_path == pathlib.Path("/tmp/tinyprot_data/test.parquet")
        assert eval_cfg.retrieval_cpus == 12


@pytest.mark.parametrize(
    ("gpu", "expected_machine", "expected_accel", "expected_vcpus"),
    (
        ("t4", "n1-standard-4", "NVIDIA_TESLA_T4", 4),
        ("l4", "g2-standard-8", "NVIDIA_L4", 8),
        ("a100", "a2-highgpu-1g", "NVIDIA_TESLA_A100", 12),
        ("h100", "a3-highgpu-1g", "NVIDIA_H100_80GB", 26),
    ),
)
def test_gpu_presets_on_demand_and_extra_args(
    gpu: submit_vertex.GpuPreset,
    expected_machine: str,
    expected_accel: str,
    expected_vcpus: int,
) -> None:
    cfg = submit_vertex.SubmitConfig(
        project="demo-proj",
        gpu=gpu,
        strategy="ON_DEMAND",
        mode="train",
        extra_args=("--seed", "42"),
        dry_run=True,
    )
    plan = submit_vertex.build_job_plan(cfg)
    assert plan.custom_job_spec["scheduling"]["strategy"] == "STANDARD"
    assert plan.custom_job_spec["scheduling"]["restartJobOnWorkerRestart"] is False
    ms = plan.custom_job_spec["workerPoolSpecs"][0]["machineSpec"]
    assert (ms["machineType"], ms["acceleratorType"]) == (expected_machine, expected_accel)

    cli_args = plan.custom_job_spec["workerPoolSpecs"][0]["containerSpec"]["args"][1:]
    run_cfg = tyro.cli(config_lib.RunConfig, args=cli_args)
    assert run_cfg.seed == 42

    eval_plan = submit_vertex.build_job_plan(
        submit_vertex.SubmitConfig(project="demo-proj", gpu=gpu, mode="eval", dry_run=True)
    )
    eval_args = eval_plan.custom_job_spec["workerPoolSpecs"][0]["containerSpec"]["args"][1:]
    eval_cfg = tyro.cli(config_lib.EvalConfig, args=eval_args)
    assert eval_cfg.retrieval_cpus == expected_vcpus


def test_smoke_mode_clamps_warmup_and_train_mode_aligns_decay_steps() -> None:
    smoke_plan = submit_vertex.build_job_plan(
        submit_vertex.SubmitConfig(project="demo-proj", mode="smoke", num_steps=3, dry_run=True)
    )
    smoke_args = smoke_plan.custom_job_spec["workerPoolSpecs"][0]["containerSpec"]["args"][1:]
    smoke_cfg = tyro.cli(config_lib.RunConfig, args=smoke_args)
    assert smoke_cfg.num_steps == 3
    assert smoke_cfg.train.warmup_steps == 3
    assert smoke_cfg.train.decay_steps == 3

    train_plan = submit_vertex.build_job_plan(
        submit_vertex.SubmitConfig(
            project="demo-proj", mode="train", num_steps=20_000, dry_run=True
        )
    )
    train_args = train_plan.custom_job_spec["workerPoolSpecs"][0]["containerSpec"]["args"][1:]
    train_cfg = tyro.cli(config_lib.RunConfig, args=train_args)
    assert train_cfg.num_steps == 20_000
    assert train_cfg.train.decay_steps == 20_000


def test_run_submit_dry_run_prints_cost_table_and_yaml() -> None:
    buf = io.StringIO()
    console = rich_console.Console(file=buf, force_terminal=False, width=200)
    plan = submit_vertex.run_submit(
        submit_vertex.SubmitConfig(project="demo-proj", mode="smoke", dry_run=True),
        console=console,
    )
    output = buf.getvalue()
    assert plan.max_cost_usd == pytest.approx(0.60)
    assert "Pre-Spend Estimate" in output
    assert "Generated Vertex AI config.yaml" in output
    assert "gcloud ai custom-jobs create" in output


def test_tyro_cli_parses_presets_and_extra_args() -> None:
    parsed = submit_vertex.parse_submit_config(
        [
            "--project",
            "demo-proj",
            "--gpu",
            "l4",
            "--strategy",
            "ON_DEMAND",
            "--mode",
            "train",
            "--run-name",
            "exp-l4",
            "--timeout-s",
            "7200",
            "--dry-run",
            "--",
            "--seed",
            "7",
        ]
    )
    assert parsed.gpu == "l4"
    assert parsed.strategy == "ON_DEMAND"
    assert parsed.mode == "train"
    assert parsed.timeout_s == 7200
    assert parsed.extra_args == ("--seed", "7")
    assert parsed.dry_run is True


def test_rejects_multi_region() -> None:
    with pytest.raises(ValueError, match="single GCP region"):
        submit_vertex.build_job_plan(
            submit_vertex.SubmitConfig(project="demo-proj", region="US", dry_run=True)
        )


@pytest.mark.parametrize(
    ("cfg", "expected_field"),
    (
        (submit_vertex.SubmitConfig(project="demo-proj", timeout_s=0, dry_run=True), "timeout_s"),
        (submit_vertex.SubmitConfig(project="demo-proj", timeout_s=-60, dry_run=True), "timeout_s"),
        (submit_vertex.SubmitConfig(project="demo-proj", batch_size=0, dry_run=True), "batch_size"),
        (submit_vertex.SubmitConfig(project="demo-proj", num_steps=0, dry_run=True), "num_steps"),
        (submit_vertex.SubmitConfig(project="demo-proj", eval_every=0, dry_run=True), "eval_every"),
        (
            submit_vertex.SubmitConfig(project="demo-proj", checkpoint_every=-1, dry_run=True),
            "checkpoint_every",
        ),
    ),
)
def test_rejects_non_positive_overrides(
    cfg: submit_vertex.SubmitConfig,
    expected_field: str,
) -> None:
    with pytest.raises(ValueError, match=f"{expected_field} must be positive"):
        submit_vertex.build_job_plan(cfg)


@pytest.mark.parametrize(
    ("data_prefix", "expected_gcs_dir"),
    (
        ("tinyprot/data", "/gcs/demo-proj-tinyprot/tinyprot/data"),
        ("tinyprot/data_v02/", "/gcs/demo-proj-tinyprot/tinyprot/data_v02"),
        (" /tinyprot/data_v02/ ", "/gcs/demo-proj-tinyprot/tinyprot/data_v02"),
        ("", None),
        ("   ", None),
        ("///", None),
    ),
)
def test_data_prefix_normalization_and_validation(
    monkeypatch: pytest.MonkeyPatch,
    data_prefix: str,
    expected_gcs_dir: str | None,
) -> None:
    monkeypatch.delenv("GCS_BUCKET", raising=False)
    cfg = submit_vertex.SubmitConfig(
        project="demo-proj",
        data_prefix=data_prefix,
        dry_run=True,
    )
    if expected_gcs_dir is None:
        with pytest.raises(ValueError, match="data_prefix must be non-empty"):
            submit_vertex.build_job_plan(cfg)
        return
    plan = submit_vertex.build_job_plan(cfg)
    env_list = plan.custom_job_spec["workerPoolSpecs"][0]["containerSpec"]["env"]
    env_map = {entry["name"]: entry["value"] for entry in env_list}
    assert env_map["TINYPROT_GCS_DATA_DIR"] == expected_gcs_dir


@pytest.mark.parametrize("mode", ("smoke", "train", "eval"))
def test_pfam256_preset_resolves_v04_defaults_and_parses_with_tyro(
    monkeypatch: pytest.MonkeyPatch,
    mode: submit_vertex.JobMode,
) -> None:
    monkeypatch.delenv("GCS_BUCKET", raising=False)
    cfg = submit_vertex.SubmitConfig(project="demo-proj", preset="pfam256", mode=mode, dry_run=True)
    plan = submit_vertex.build_job_plan(cfg)
    container = plan.custom_job_spec["workerPoolSpecs"][0]["containerSpec"]
    env_map = {entry["name"]: entry["value"] for entry in container["env"]}
    assert env_map["TINYPROT_GCS_DATA_DIR"] == "/gcs/demo-proj-tinyprot/tinyprot/data_v04"

    args = container["args"]
    if mode == "eval":
        assert args[0] == "tinyprot-eval"
        eval_cfg = tyro.cli(config_lib.EvalConfig, args=args[1:])
        assert eval_cfg.data.buckets == (128, 256)
        assert eval_cfg.data.min_seq_len == 50
        assert eval_cfg.data.max_seq_len == 254
        assert eval_cfg.sampling.sampler is config_lib.SamplerType.MAXPROB_CONF
        assert eval_cfg.sampling.temperature == pytest.approx(0.80)
        return

    assert args[0] == "tinyprot-train"
    run_cfg = tyro.cli(config_lib.RunConfig, args=args[1:])
    assert run_cfg.data.buckets == (128, 256)
    assert run_cfg.data.min_seq_len == 50
    assert run_cfg.data.max_seq_len == 254
    assert run_cfg.data.cluster_balance_gamma == 0.0
    assert run_cfg.train.model.trunk.max_seq_len == 256
    assert run_cfg.train.model.trunk.remat is False
    assert run_cfg.train.model.trunk.dropout_rate == pytest.approx(0.05)
    assert run_cfg.train.model.trunk.drop_path_rate == pytest.approx(0.05)
    assert run_cfg.train.model.featurizer.num_superkingdoms == 0
    assert run_cfg.train.model.featurizer.cont_jitter_std == pytest.approx(0.03)
    assert run_cfg.train.model.featurizer.cont_dropout_rate == pytest.approx(0.05)
    assert run_cfg.train.model.featurizer.p_prop_drop == pytest.approx(0.35)
    assert run_cfg.train.learning_rate == pytest.approx(4e-4)
    assert run_cfg.train.min_learning_rate == pytest.approx(2e-5)
    assert run_cfg.train.weight_decay == pytest.approx(0.03)
    if mode == "smoke":
        assert run_cfg.num_steps == 30
        assert run_cfg.train.warmup_steps == 5
        assert run_cfg.train.decay_steps == 30
    else:
        assert run_cfg.num_steps == 80_000
        assert run_cfg.eval_every == 5_000
        assert run_cfg.checkpoint_every == 5_000
        assert run_cfg.train.warmup_steps == 2_000
        assert run_cfg.train.decay_steps == 80_000
        assert "80k-step" in plan.expected_cost_note


def test_pfam256_preset_cli_parsing_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GCS_BUCKET", raising=False)
    parsed = submit_vertex.parse_submit_config(
        [
            "--project",
            "demo-proj",
            "--preset",
            "pfam256",
            "--mode",
            "train",
            "--data-prefix",
            "tinyprot/custom_pfam",
            "--num-steps",
            "1000",
            "--dry-run",
            "--",
            "--train.learning-rate",
            "2e-4",
        ]
    )
    assert parsed.preset == "pfam256"
    plan = submit_vertex.build_job_plan(parsed)
    container = plan.custom_job_spec["workerPoolSpecs"][0]["containerSpec"]
    env_map = {entry["name"]: entry["value"] for entry in container["env"]}
    assert env_map["TINYPROT_GCS_DATA_DIR"] == "/gcs/demo-proj-tinyprot/tinyprot/custom_pfam"
    run_cfg = tyro.cli(config_lib.RunConfig, args=container["args"][1:])
    assert run_cfg.num_steps == 1_000
    assert run_cfg.train.warmup_steps == 1_000
    assert run_cfg.train.learning_rate == pytest.approx(2e-4)
