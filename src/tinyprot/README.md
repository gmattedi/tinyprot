# `tinyprot`

Top-level package for `tinyprot`, a compact JAX/Flax discrete diffusion model for protein sequence generation.

- **`config.py`**: Frozen Pydantic configuration models (`FeaturizerConfig`, `TrunkConfig`, `ModelConfig`, `NoiseConfig`, `MaskingConfig`, `SamplingConfig`, `DataConfig`, `TrainConfig`, `RunConfig`, `EvalConfig`, `SampleConfig`), enums, `validate_buckets()`, `DEFAULT_*_CONFIG` presets, and `tiny_model_config()`.
- **`jaxtypes.py`**: Runtime shape-checked array typing (`typed`, `disable_typechecking`, and `jaxtyping` re-exports).
- **`runner.py`**: Programmatic runners (`run_train`, `run_eval`, `run_sample`) and `tyro` CLI entrypoints (`tinyprot-train`, `tinyprot-eval`, `tinyprot-sample`).
- **Subpackages**: [`data/`](data/README.md) (schema, tokenizer, properties, prompts, batching), [`model/`](model/README.md) (featurizer, 1D DiT trunk, SUBS output head, denoiser), [`diffusion/`](diffusion/README.md) (schedules, masking, NELBO loss, samplers, metrics, retrieval), and [`training/`](training/README.md) (checkpointing, `selection.py` / `selection_score`, train loop, Tier 2/3 evaluation).
