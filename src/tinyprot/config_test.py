"""Unit tests for tinyprot configuration validators and serialization."""

from collections.abc import Callable

import pydantic
import pytest

from tinyprot import config


def test_default_run_config_json_round_trip():
    run_cfg = config.DEFAULT_RUN_CONFIG
    assert run_cfg.sampling.sampler is config.SamplerType.ANCESTRAL
    restored = config.RunConfig.model_validate_json(run_cfg.model_dump_json())
    assert restored == run_cfg

    eval_cfg = config.DEFAULT_EVAL_CONFIG
    assert eval_cfg.sampling.sampler is config.SamplerType.ANCESTRAL
    assert eval_cfg.num_t_draws == 8
    assert eval_cfg.num_uncond_samples == 512
    assert eval_cfg.num_cond_samples == 512
    assert eval_cfg.family_samples_per_family == 2
    assert eval_cfg.num_inpaint_samples == 128


def test_v1_run_config_json_loads_with_v2_defaults():
    v1_json = """
    {
      "data": {
        "train_path": "data/train.parquet",
        "val_path": "data/val.parquet",
        "test_path": "data/test.parquet",
        "metadata_path": "data/metadata.json",
        "buckets": [128, 256, 384, 512],
        "cluster_balance_gamma": 0.75,
        "min_seq_len": 32,
        "max_seq_len": 510
      },
      "train": {
        "model": {
          "featurizer": {
            "hidden_dim": 512,
            "num_cont_props": 6,
            "num_superkingdoms": 5,
            "num_fold_families": 258,
            "time_embed_dim": 128,
            "p_uncond": 0.1,
            "p_prop_drop": 0.3
          },
          "trunk": {
            "hidden_dim": 512,
            "num_layers": 12,
            "num_heads": 8,
            "mlp_dim": 1408,
            "rope_base": 10000.0,
            "max_seq_len": 512,
            "use_bf16": true,
            "attention_impl": "auto",
            "remat": true
          }
        },
        "noise": {
          "schedule": "log_linear",
          "t_min": 0.001,
          "eps": 0.001,
          "max_loss_weight": 100.0
        },
        "masking": {
          "p_active_region": 0.2,
          "p_inpaint": 0.5,
          "p_outpaint_n": 0.25,
          "p_outpaint_c": 0.25,
          "min_span_frac": 0.1,
          "max_span_frac": 0.5
        },
        "learning_rate": 0.0003,
        "warmup_steps": 1000,
        "decay_steps": 50000,
        "min_learning_rate": 1e-05,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "ema_decay": 0.999
      },
      "sampling": {
        "sampler": "remdm",
        "num_steps": 64,
        "temperature": 0.9,
        "cfg_scale": 1.5,
        "remask_rate": 0.1
      },
      "output_dir": "runs/base-50k-v1",
      "batch_size": 256,
      "eval_batch_size": 128,
      "num_steps": 50000,
      "log_every": 50,
      "eval_every": 2500,
      "checkpoint_every": 1000,
      "val_num_t_draws": 4,
      "val_num_samples": 256,
      "seed": 0,
      "resume": true
    }
    """
    loaded = config.RunConfig.model_validate_json(v1_json)
    assert loaded.train.noise.schedule is config.ScheduleType.LOG_LINEAR
    assert loaded.train.noise.max_loss_weight == 100.0
    assert loaded.train.noise.min_active_tokens == 16.0
    assert loaded.data.cluster_balance_gamma == 0.75
    assert loaded.data.cluster_balance_pseudocount == 2.0
    assert loaded.train.model.featurizer.p_prop_drop == 0.30
    assert loaded.train.model.featurizer.cont_jitter_std == 0.05
    assert loaded.train.model.featurizer.cont_dropout_rate == 0.10
    assert loaded.train.model.trunk.dropout_rate == 0.10
    assert loaded.train.model.trunk.drop_path_rate == 0.10
    assert loaded.train.weight_decay == 0.01
    assert loaded.train.logit_z_loss_weight == 1e-4
    assert loaded.sampling.sampler is config.SamplerType.REMDM
    assert loaded.sampling.gumbel_noise_scale == 0.5
    assert loaded.num_steps == 50_000
    assert config.FeaturizerConfig(num_superkingdoms=0).num_superkingdoms == 0


@pytest.mark.parametrize(
    ("factory", "match"),
    (
        (lambda: config.FeaturizerConfig(time_embed_dim=63), "time_embed_dim must be even"),
        (lambda: config.FeaturizerConfig(num_superkingdoms=1), "num_superkingdoms must be 0"),
        (lambda: config.TrunkConfig(hidden_dim=512, num_heads=6), "divisible by num_heads"),
        (lambda: config.TrunkConfig(hidden_dim=36, num_heads=4), "must be even for RoPE"),
        (
            lambda: config.ModelConfig(
                featurizer=config.FeaturizerConfig(hidden_dim=256),
                trunk=config.TrunkConfig(hidden_dim=512),
            ),
            "must match",
        ),
        (
            lambda: config.MaskingConfig(p_inpaint=0.5, p_outpaint_n=0.3, p_outpaint_c=0.3),
            r"must equal 1\.0",
        ),
        (lambda: config.MaskingConfig(min_span_frac=0.6, max_span_frac=0.5), "min_span_frac"),
        (lambda: config.DataConfig(buckets=()), "non-empty"),
        (lambda: config.DataConfig(buckets=(0, 128)), "must be positive"),
        (lambda: config.DataConfig(buckets=(128, 128, 512)), "strictly sorted"),
        (lambda: config.DataConfig(buckets=(512, 256)), "strictly sorted"),
        (lambda: config.DataConfig(buckets=(128, 256), max_seq_len=255), r"max_seq_len \+ 2"),
        (lambda: config.DataConfig(min_seq_len=100, max_seq_len=50), "min_seq_len"),
        (
            lambda: config.TrainConfig(learning_rate=1e-4, min_learning_rate=2e-4),
            "min_learning_rate",
        ),
        (lambda: config.TrainConfig(warmup_steps=100, decay_steps=50), "warmup_steps"),
        (
            lambda: config.RunConfig(
                data=config.DataConfig(buckets=(128, 256), max_seq_len=254),
                train=config.TrainConfig(model=config.tiny_model_config()),
            ),
            "largest data bucket",
        ),
        (
            lambda: config.SampleConfig(prompt="MKT[4]GKL", prompts=("MKT[4]GKL",)),
            "prompt or prompts",
        ),
        (lambda: config.SamplingConfig(temperature=float("inf")), "finite"),
        (lambda: config.SamplingConfig(cfg_scale=float("nan")), "finite"),
        (lambda: config.SamplingConfig(gumbel_noise_scale=float("nan")), "finite"),
        (lambda: config.SampleConfig(gravy=float("nan")), "finite"),
        (lambda: config.SampleConfig(isoelectric_point=15.0), "less than or equal to 14"),
        (lambda: config.SampleConfig(aromaticity=1.5), "less than or equal to 1"),
        (lambda: config.SampleConfig(frac_charged=-0.1), "greater than or equal to 0"),
    ),
)
def test_custom_config_validators(factory: Callable[[], object], match: str):
    with pytest.raises(pydantic.ValidationError, match=match):
        factory()
