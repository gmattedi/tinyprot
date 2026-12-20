"""Frozen Pydantic configuration models for tinyprot."""

from collections.abc import Sequence
import enum
import itertools
import math
import pathlib
from typing import Final, Literal, Self

import pydantic


def validate_buckets(buckets: Sequence[int]) -> tuple[int, ...]:
    """Validates static length buckets are non-empty, positive, and ascending.

    Args:
        buckets: Candidate sequence of static bucket lengths.

    Returns:
        Validated bucket lengths as a tuple.

    Raises:
        ValueError: If the bucket sequence is empty, contains non-positive
            lengths, or is not strictly sorted in ascending order.
    """
    bucket_tuple = tuple(buckets)
    if not bucket_tuple:
        raise ValueError("buckets must be non-empty.")
    if any(bucket <= 0 for bucket in bucket_tuple):
        raise ValueError(f"All bucket lengths must be positive, got {bucket_tuple}.")
    if not all(left < right for left, right in itertools.pairwise(bucket_tuple)):
        raise ValueError(f"buckets must be strictly sorted in ascending order, got {bucket_tuple}.")
    return bucket_tuple


class _FrozenConfig(pydantic.BaseModel):
    """Base model enforcing immutability and rejecting unknown fields."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")


class Split(enum.StrEnum):
    """Dataset split identifiers."""

    TRAIN = enum.auto()
    VAL = enum.auto()
    TEST = enum.auto()


class CheckpointName(enum.StrEnum):
    """Standard checkpoint filenames inside a run's checkpoints directory."""

    LATEST = "latest.msgpack"
    BEST = "best.msgpack"


class ArtifactName(enum.StrEnum):
    """Standard artifact filenames and subdirectories inside a run directory."""

    CONFIG = "config.json"
    METADATA = "metadata.json"
    METRICS = "metrics.jsonl"
    TEST_METRICS = "test_metrics.json"
    CHECKPOINTS_DIR = "checkpoints"


class ScheduleType(enum.StrEnum):
    """Forward masking noise schedules."""

    LOG_LINEAR = enum.auto()
    COSINE = enum.auto()


class SamplerType(enum.StrEnum):
    """Reverse discrete diffusion samplers."""

    ANCESTRAL = enum.auto()
    REMDM = enum.auto()
    REMDM_CAP = enum.auto()
    MAXPROB_CONF = enum.auto()


class FeaturizerConfig(_FrozenConfig):
    """Configuration for token, time, and conditioning featurization."""

    hidden_dim: int = pydantic.Field(default=512, gt=0)
    num_cont_props: int = pydantic.Field(default=6, gt=0)
    num_superkingdoms: int = pydantic.Field(default=5, ge=0)
    num_fold_families: int = pydantic.Field(default=258, ge=2)
    time_embed_dim: int = pydantic.Field(default=128, gt=0)
    p_uncond: float = pydantic.Field(default=0.10, ge=0.0, le=1.0)
    p_prop_drop: float = pydantic.Field(default=0.40, ge=0.0, le=1.0)
    cont_jitter_std: float = pydantic.Field(default=0.05, ge=0.0)
    cont_dropout_rate: float = pydantic.Field(default=0.10, ge=0.0, lt=1.0)

    @pydantic.model_validator(mode="after")
    def _validate_featurizer(self) -> Self:
        if self.time_embed_dim % 2 != 0:
            raise ValueError(
                f"time_embed_dim must be even for sinusoidal embeddings, got {self.time_embed_dim}."
            )
        if self.num_superkingdoms == 1:
            raise ValueError(
                "num_superkingdoms must be 0 (disabled) or >= 2 (NULL + classes), got 1."
            )
        return self


class TrunkConfig(_FrozenConfig):
    """Configuration for the domain-agnostic 1D Diffusion Transformer trunk."""

    hidden_dim: int = pydantic.Field(default=512, gt=0)
    num_layers: int = pydantic.Field(default=12, gt=0)
    num_heads: int = pydantic.Field(default=8, gt=0)
    mlp_dim: int = pydantic.Field(default=1408, gt=0)
    rope_base: float = pydantic.Field(default=10_000.0, gt=0.0)
    max_seq_len: int = pydantic.Field(default=512, gt=0)
    use_bf16: bool = True
    attention_impl: Literal["auto", "cudnn", "xla"] = "auto"
    remat: bool = True
    dropout_rate: float = pydantic.Field(default=0.10, ge=0.0, lt=1.0)
    drop_path_rate: float = pydantic.Field(default=0.10, ge=0.0, lt=1.0)

    @pydantic.model_validator(mode="after")
    def _validate_heads(self) -> Self:
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})."
            )
        head_dim = self.hidden_dim // self.num_heads
        if head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({head_dim}) must be even for RoPE; "
                f"got hidden_dim={self.hidden_dim}, num_heads={self.num_heads}."
            )
        return self


class ModelConfig(_FrozenConfig):
    """Top-level denoiser architecture configuration."""

    featurizer: FeaturizerConfig = pydantic.Field(default_factory=FeaturizerConfig)
    trunk: TrunkConfig = pydantic.Field(default_factory=TrunkConfig)

    @pydantic.model_validator(mode="after")
    def _validate_matching_dims(self) -> Self:
        if self.featurizer.hidden_dim != self.trunk.hidden_dim:
            raise ValueError(
                f"featurizer.hidden_dim ({self.featurizer.hidden_dim}) must match "
                f"trunk.hidden_dim ({self.trunk.hidden_dim})."
            )
        return self


class NoiseConfig(_FrozenConfig):
    """Continuous-time absorbing-state diffusion noise schedule configuration."""

    schedule: ScheduleType = ScheduleType.COSINE
    t_min: float = pydantic.Field(default=1e-3, gt=0.0, lt=1.0)
    eps: float = pydantic.Field(default=1e-3, ge=0.0, lt=1.0)
    max_loss_weight: float = pydantic.Field(default=20.0, gt=0.0)
    min_active_tokens: float = pydantic.Field(default=16.0, ge=1.0)


class MaskingConfig(_FrozenConfig):
    """Training masking mixture for i.i.d. MDLM and active-region conditioning."""

    p_active_region: float = pydantic.Field(default=0.20, ge=0.0, le=1.0)
    p_inpaint: float = pydantic.Field(default=0.50, ge=0.0, le=1.0)
    p_outpaint_n: float = pydantic.Field(default=0.25, ge=0.0, le=1.0)
    p_outpaint_c: float = pydantic.Field(default=0.25, ge=0.0, le=1.0)
    min_span_frac: float = pydantic.Field(default=0.10, gt=0.0, le=1.0)
    max_span_frac: float = pydantic.Field(default=0.50, gt=0.0, le=1.0)

    @pydantic.model_validator(mode="after")
    def _validate_masking(self) -> Self:
        region_prob_sum = self.p_inpaint + self.p_outpaint_n + self.p_outpaint_c
        if not math.isclose(region_prob_sum, 1.0, abs_tol=1e-6):
            raise ValueError(
                "p_inpaint + p_outpaint_n + p_outpaint_c must equal 1.0, "
                f"got {region_prob_sum:.8f}."
            )
        if self.min_span_frac > self.max_span_frac:
            raise ValueError(
                f"min_span_frac ({self.min_span_frac}) must be <= "
                f"max_span_frac ({self.max_span_frac})."
            )
        return self


class SamplingConfig(_FrozenConfig):
    """Reverse diffusion sampling and classifier-free guidance settings."""

    sampler: SamplerType = SamplerType.ANCESTRAL
    num_steps: int = pydantic.Field(default=64, gt=0)
    temperature: float = pydantic.Field(default=1.0, gt=0.0, allow_inf_nan=False)
    cfg_scale: float = pydantic.Field(default=1.5, ge=0.0, allow_inf_nan=False)
    remask_rate: float = pydantic.Field(default=0.05, ge=0.0, lt=1.0, allow_inf_nan=False)
    gumbel_noise_scale: float = pydantic.Field(default=0.5, ge=0.0, allow_inf_nan=False)


class DataConfig(_FrozenConfig):
    """Dataset paths, static length buckets, and cluster-balanced sampling."""

    train_path: pathlib.Path = pathlib.Path("data/train.parquet")
    val_path: pathlib.Path = pathlib.Path("data/val.parquet")
    test_path: pathlib.Path = pathlib.Path("data/test.parquet")
    metadata_path: pathlib.Path = pathlib.Path("data/metadata.json")
    buckets: tuple[int, ...] = (128, 256, 384, 512)
    cluster_balance_gamma: float = pydantic.Field(default=0.50, ge=0.0)
    cluster_balance_pseudocount: float = pydantic.Field(default=2.0, ge=0.0)
    min_seq_len: int = pydantic.Field(default=32, ge=1)
    max_seq_len: int = pydantic.Field(default=510, ge=1)

    @pydantic.model_validator(mode="after")
    def _validate_data(self) -> Self:
        validate_buckets(self.buckets)
        if self.min_seq_len > self.max_seq_len:
            raise ValueError(
                f"min_seq_len ({self.min_seq_len}) must be <= max_seq_len ({self.max_seq_len})."
            )
        required_tokens = self.max_seq_len + 2
        if self.buckets[-1] < required_tokens:
            raise ValueError(
                f"Largest bucket ({self.buckets[-1]}) must be >= max_seq_len + 2 "
                f"({required_tokens}) to fit [BOS] and [EOS]."
            )
        return self


class TrainConfig(_FrozenConfig):
    """Model, diffusion, masking, and optimizer hyperparameters for training."""

    model: ModelConfig = pydantic.Field(default_factory=ModelConfig)
    noise: NoiseConfig = pydantic.Field(default_factory=NoiseConfig)
    masking: MaskingConfig = pydantic.Field(default_factory=MaskingConfig)
    learning_rate: float = pydantic.Field(default=3e-4, gt=0.0)
    warmup_steps: int = pydantic.Field(default=1_000, ge=0)
    decay_steps: int = pydantic.Field(default=35_000, gt=0)
    min_learning_rate: float = pydantic.Field(default=1e-5, ge=0.0)
    weight_decay: float = pydantic.Field(default=0.05, ge=0.0)
    logit_z_loss_weight: float = pydantic.Field(default=1e-4, ge=0.0)
    max_grad_norm: float = pydantic.Field(default=1.0, gt=0.0)
    ema_decay: float = pydantic.Field(default=0.999, ge=0.0, lt=1.0)

    @pydantic.model_validator(mode="after")
    def _validate_schedule(self) -> Self:
        if self.min_learning_rate > self.learning_rate:
            raise ValueError(
                f"min_learning_rate ({self.min_learning_rate}) must be <= "
                f"learning_rate ({self.learning_rate})."
            )
        if self.warmup_steps > self.decay_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) must be <= decay_steps ({self.decay_steps})."
            )
        return self


class RunConfig(_FrozenConfig):
    """End-to-end training run configuration."""

    data: DataConfig = pydantic.Field(default_factory=DataConfig)
    train: TrainConfig = pydantic.Field(default_factory=TrainConfig)
    sampling: SamplingConfig = pydantic.Field(default_factory=SamplingConfig)
    output_dir: pathlib.Path = pathlib.Path("runs/default")
    batch_size: int = pydantic.Field(default=256, gt=0)
    eval_batch_size: int = pydantic.Field(default=128, gt=0)
    num_steps: int = pydantic.Field(default=35_000, gt=0)
    log_every: int = pydantic.Field(default=50, gt=0)
    eval_every: int = pydantic.Field(default=2_500, gt=0)
    checkpoint_every: int = pydantic.Field(default=2_500, gt=0)
    val_num_t_draws: int = pydantic.Field(default=4, gt=0)
    val_num_samples: int = pydantic.Field(default=256, ge=0)
    seed: int = 0
    resume: bool = True

    @pydantic.model_validator(mode="after")
    def _validate_seq_len(self) -> Self:
        max_bucket = self.data.buckets[-1]
        if self.train.model.trunk.max_seq_len < max_bucket:
            raise ValueError(
                f"trunk.max_seq_len ({self.train.model.trunk.max_seq_len}) must be >= "
                f"largest data bucket ({max_bucket})."
            )
        return self


class EvalConfig(_FrozenConfig):
    """Post-training evaluation configuration."""

    checkpoint_dir: pathlib.Path = pathlib.Path("runs/default")
    data: DataConfig = pydantic.Field(default_factory=DataConfig)
    sampling: SamplingConfig = pydantic.Field(default_factory=SamplingConfig)
    split: Split = Split.TEST
    checkpoint_name: CheckpointName = CheckpointName.BEST
    use_ema: bool = True
    fast: bool = False
    batch_size: int = pydantic.Field(default=128, gt=0)
    num_t_draws: int = pydantic.Field(default=8, gt=0)
    num_uncond_samples: int = pydantic.Field(default=512, ge=0)
    num_cond_samples: int = pydantic.Field(default=512, ge=0)
    family_samples_per_family: int = pydantic.Field(default=2, ge=0)
    num_inpaint_samples: int = pydantic.Field(default=128, ge=0)
    num_within_cond_targets: int = pydantic.Field(default=32, ge=0)
    within_cond_k: int = pydantic.Field(default=16, ge=0)
    run_retrieval: bool = True
    run_diversity: bool = True
    retrieval_cpus: int = pydantic.Field(default=1, gt=0)
    output_path: pathlib.Path | None = None
    seed: int = 0


class SampleConfig(_FrozenConfig):
    """Inference and sequence sampling CLI configuration."""

    checkpoint_dir: pathlib.Path = pathlib.Path("runs/default")
    metadata_path: pathlib.Path | None = None
    checkpoint_name: CheckpointName = CheckpointName.BEST
    use_ema: bool = True
    sampling: SamplingConfig = pydantic.Field(default_factory=SamplingConfig)
    prompt: str | None = None
    prompts: tuple[str, ...] = ()
    length: int = pydantic.Field(default=128, gt=0)
    num_samples: int = pydantic.Field(default=8, gt=0)
    superkingdom: str | None = None
    fold_family: str | None = None
    net_charge_per_res: float | None = pydantic.Field(default=None, allow_inf_nan=False)
    gravy: float | None = pydantic.Field(default=None, allow_inf_nan=False)
    isoelectric_point: float | None = pydantic.Field(
        default=None, ge=0.0, le=14.0, allow_inf_nan=False
    )
    aromaticity: float | None = pydantic.Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    frac_charged: float | None = pydantic.Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    output_fasta: pathlib.Path | None = None
    seed: int = 0

    @pydantic.model_validator(mode="after")
    def _validate_prompts(self) -> Self:
        if self.prompt is not None and self.prompts:
            raise ValueError("Specify at most one of prompt or prompts.")
        return self


DEFAULT_FEATURIZER_CONFIG: Final = FeaturizerConfig()
DEFAULT_TRUNK_CONFIG: Final = TrunkConfig()
DEFAULT_MODEL_CONFIG: Final = ModelConfig()
DEFAULT_NOISE_CONFIG: Final = NoiseConfig()
DEFAULT_MASKING_CONFIG: Final = MaskingConfig()
DEFAULT_SAMPLING_CONFIG: Final = SamplingConfig()
DEFAULT_DATA_CONFIG: Final = DataConfig()
DEFAULT_TRAIN_CONFIG: Final = TrainConfig()
DEFAULT_RUN_CONFIG: Final = RunConfig()
DEFAULT_EVAL_CONFIG: Final = EvalConfig()
DEFAULT_SAMPLE_CONFIG: Final = SampleConfig()


def tiny_model_config() -> ModelConfig:
    """Returns a lightweight CPU-friendly model configuration for tests.

    Returns:
        Small two-layer model configuration with disabled stochastic regularization
        and float32 execution.
    """
    return ModelConfig(
        featurizer=FeaturizerConfig(
            hidden_dim=128,
            time_embed_dim=64,
            cont_jitter_std=0.0,
            cont_dropout_rate=0.0,
        ),
        trunk=TrunkConfig(
            hidden_dim=128,
            num_layers=2,
            num_heads=4,
            mlp_dim=352,
            max_seq_len=128,
            use_bf16=False,
            attention_impl="xla",
            remat=False,
            dropout_rate=0.0,
            drop_path_rate=0.0,
        ),
    )
