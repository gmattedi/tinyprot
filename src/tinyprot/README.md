# `tinyprot`

Top-level package for `tinyprot`, a compact JAX/Flax discrete diffusion model for protein sequence generation.

- **`config.py`**: Frozen Pydantic configuration models (model, diffusion, data, training, eval, and sampling configs), enums, bucket validation, and preset builders (`tiny_model_config()`).
- **`jaxtypes.py`**: Runtime shape-checked array typing (`typed`, `disable_typechecking`, and `jaxtyping` re-exports).
- **`runner.py`**: Programmatic runners (`run_train`, `run_eval`, `run_sample`) and `tyro` CLI entrypoints (`tinyprot-train`, `tinyprot-eval`, `tinyprot-sample`).
- **Subpackages**: [`data/`](data/README.md) (schema, tokenizer, properties, prompts, batching), [`model/`](model/README.md) (featurizer, DiT trunk, output head, denoiser), [`diffusion/`](diffusion/README.md) (schedules, masking, NELBO loss, samplers, metrics, retrieval), and [`training/`](training/README.md) (checkpointing, checkpoint selection, training loop, validation & test evaluation).
