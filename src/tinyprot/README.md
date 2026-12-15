# `tinyprot`

Top-level package for `tinyprot`, a compact JAX/Flax discrete diffusion model for 1D protein sequence generation.

- **`config.py`**: Frozen Pydantic configuration models (`ModelConfig`, `NoiseConfig`, `MaskingConfig`, `SamplingConfig`, `DataConfig`, `TrainConfig`, `RunConfig`, `EvalConfig`, `SampleConfig`), enums, and `tiny_model_config()`.
- **`jaxtypes.py`**: Runtime shape-checked array typing (`typed`, `disable_typechecking`, and `jaxtyping` re-exports).
- **`runner.py`**: Programmatic runners (`run_train`, `run_eval`, `run_sample`) and `tyro` CLI entrypoints (`tinyprot-train`, `tinyprot-eval`, `tinyprot-sample`).
- **Subpackages**: [`data/`](data/README.md) (schema, tokenizer, properties, prompts, batching), [`model/`](model/README.md) (featurizer, 1D DiT trunk, SUBS head, denoiser), [`diffusion/`](diffusion/README.md) (schedules, masking, NELBO loss, samplers, metrics, retrieval), and [`training/`](training/README.md) (checkpointing, train loop, Tier 2/3 evaluation).
