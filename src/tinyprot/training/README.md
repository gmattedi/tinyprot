# `tinyprot.training`

Atomic MessagePack checkpointing, JIT-compiled EMA training loop, and Tier 2 / Tier 3 evaluation runners.

- **`checkpoint.py`**: Atomic fsync + rename MessagePack serialization (`save_checkpoint`, `load_checkpoint`) preserving JAX PyTree structure, dtypes, shapes, and typed PRNG keys, plus `resolve_run_dir()`.
- **`train.py`**: `TrainState` / `TrainStepOutput` PyTrees, linear-warmup cosine-decay AdamW with global-norm clipping (`learning_rate_schedule`, `build_optimizer`), JIT-compiled `make_train_step()` with EMA tracking, and resumable `train_loop()` with TensorBoardX + `metrics.jsonl` logging.
- **`eval.py`**: Tier 2 fast validation (`evaluate_validation`, `make_val_eval_fn`) for periodic EMA checks and Tier 3 full test evaluation (`evaluate_test`) covering conditioning attribution, multi-fraction spans, `pyhmmer` novelty/retrieval, and `pyopal` diversity.
