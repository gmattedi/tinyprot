"""Unit tests for tinyprot Pydantic configuration models."""

import pydantic
import pytest

from tinyprot import config


def test_default_configs_and_json_round_trip():
    run_cfg = config.DEFAULT_RUN_CONFIG
    restored = config.RunConfig.model_validate_json(run_cfg.model_dump_json())
    assert restored == run_cfg
    assert config.DEFAULT_EVAL_CONFIG.split is config.Split.TEST
    assert config.DEFAULT_SAMPLE_CONFIG.checkpoint_name is config.CheckpointName.BEST
    assert config.ArtifactName.CONFIG == "config.json"


def test_configs_are_frozen_and_forbid_extra_fields():
    with pytest.raises(pydantic.ValidationError):
        config.FeaturizerConfig(unknown_field=123)  # ty: ignore[unknown-argument]

    cfg = config.NoiseConfig()
    with pytest.raises(pydantic.ValidationError):
        cfg.t_min = 0.05  # ty: ignore[invalid-assignment]


def test_featurizer_rejects_odd_time_embed_dim():
    with pytest.raises(pydantic.ValidationError, match="time_embed_dim must be even"):
        config.FeaturizerConfig(time_embed_dim=63)


@pytest.mark.parametrize(
    ("hidden_dim", "num_heads", "match"),
    (
        (512, 6, "divisible by num_heads"),
        (36, 4, "must be even for RoPE"),
    ),
)
def test_trunk_head_dim_validation(hidden_dim: int, num_heads: int, match: str):
    with pytest.raises(pydantic.ValidationError, match=match):
        config.TrunkConfig(hidden_dim=hidden_dim, num_heads=num_heads)


def test_model_config_requires_matching_hidden_dims():
    with pytest.raises(pydantic.ValidationError, match="must match"):
        config.ModelConfig(
            featurizer=config.FeaturizerConfig(hidden_dim=256),
            trunk=config.TrunkConfig(hidden_dim=512),
        )


def test_masking_config_validation():
    with pytest.raises(pydantic.ValidationError, match=r"must equal 1\.0"):
        config.MaskingConfig(p_inpaint=0.5, p_outpaint_n=0.3, p_outpaint_c=0.3)

    with pytest.raises(pydantic.ValidationError, match="min_span_frac"):
        config.MaskingConfig(min_span_frac=0.6, max_span_frac=0.5)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    (
        ({"buckets": ()}, "non-empty"),
        ({"buckets": (0, 128)}, "must be positive"),
        ({"buckets": (128, 128, 512)}, "strictly sorted"),
        ({"buckets": (512, 256)}, "strictly sorted"),
        ({"buckets": (128, 256), "max_seq_len": 255}, "max_seq_len \\+ 2"),
        ({"min_seq_len": 100, "max_seq_len": 50}, "min_seq_len"),
    ),
)
def test_data_config_validation(kwargs: dict[str, object], match: str):
    with pytest.raises(pydantic.ValidationError, match=match):
        config.DataConfig.model_validate(kwargs)


def test_validate_buckets_returns_tuple():
    assert config.validate_buckets([64, 128, 256]) == (64, 128, 256)


def test_train_and_run_config_cross_validations():
    with pytest.raises(pydantic.ValidationError, match="min_learning_rate"):
        config.TrainConfig(learning_rate=1e-4, min_learning_rate=2e-4)

    with pytest.raises(pydantic.ValidationError, match="warmup_steps"):
        config.TrainConfig(warmup_steps=100, decay_steps=50)

    with pytest.raises(pydantic.ValidationError, match="largest data bucket"):
        config.RunConfig(
            data=config.DataConfig(buckets=(128, 256), max_seq_len=254),
            train=config.TrainConfig(model=config.tiny_model_config()),
        )


def test_tiny_model_config_is_valid_and_cpu_friendly():
    tiny = config.tiny_model_config()
    assert tiny.featurizer.hidden_dim == 128
    assert tiny.trunk.hidden_dim == 128
    assert tiny.trunk.num_layers == 2
    assert tiny.trunk.num_heads == 4
    assert tiny.trunk.max_seq_len == 128
    assert tiny.trunk.use_bf16 is False
    assert tiny.trunk.attention_impl == "xla"


def test_sample_config_rejects_both_prompt_and_prompts():
    with pytest.raises(pydantic.ValidationError, match="prompt or prompts"):
        config.SampleConfig(prompt="MKT[4]GKL", prompts=("MKT[4]GKL",))
