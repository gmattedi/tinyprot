"""Unit tests for tinyprot configuration validators and serialization."""

from collections.abc import Callable

import pydantic
import pytest

from tinyprot import config


def test_default_run_config_json_round_trip():
    run_cfg = config.DEFAULT_RUN_CONFIG
    restored = config.RunConfig.model_validate_json(run_cfg.model_dump_json())
    assert restored == run_cfg


@pytest.mark.parametrize(
    ("factory", "match"),
    (
        (lambda: config.FeaturizerConfig(time_embed_dim=63), "time_embed_dim must be even"),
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
    ),
)
def test_custom_config_validators(factory: Callable[[], object], match: str):
    with pytest.raises(pydantic.ValidationError, match=match):
        factory()
