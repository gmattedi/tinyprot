# `tinyprot.training`

Atomic MessagePack checkpointing, JIT-compiled EMA training loop, and Tier 2 / Tier 3 evaluation runners.

- **`checkpoint.py`**: Atomic fsync + rename MessagePack serialization (`save_checkpoint`, `load_checkpoint`) preserving JAX PyTree structure, dtypes, shapes, and typed PRNG keys (with abstract `jax.ShapeDtypeStruct` template support), lean variable loading/export (`load_variables_checkpoint`, `export_inference_checkpoint`), and `resolve_run_dir()`.
- **`selection.py`**: Unified lower-is-better online checkpoint selection score (`compute_selection_score`, `extract_selection_score`, `load_best_selection_score`) combining likelihoods, span NLLs, conditioning fidelity, and collapse penalties.
- **`train.py`**: `TrainState` / `TrainStepOutput` PyTrees, linear-warmup cosine-decay AdamW with global-norm clipping (`learning_rate_schedule`, `build_optimizer`), JIT-compiled `make_train_step()` with EMA warmup (`min(ema_decay, (1 + step) / (10 + step))`) and logit z-loss regularization, and resumable `train_loop()` with windowed train logging (`loss_z`, `grad_norm_max`, `grad_clip_frac`), TensorBoardX, and `metrics.jsonl`.
- **`eval.py`**: Tier 2 fast validation (`evaluate_validation`, `make_val_eval_fn`) for periodic EMA checks and Tier 3 full test evaluation (`evaluate_test`) covering conditioning attribution, multi-fraction spans, separate `novelty_uncond/*` & `novelty_cond/*` (plus combined `novelty/*`) `pyhmmer` novelty/retrieval, and `pyopal` diversity.
