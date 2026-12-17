# `tinyprot.training`

Atomic MessagePack checkpointing, checkpoint selection, JIT-compiled EMA training loop, and validation/test evaluation runners.

- **`checkpoint.py`**: Atomic MessagePack serialization (`save_checkpoint`, `load_checkpoint`) preserving JAX PyTree structure, dtypes, shapes, and typed PRNG keys, dual-format inference weight loading and export (`load_variables_checkpoint`, `export_inference_checkpoint`), and `resolve_run_dir()`.
- **`selection.py`**: Unified lower-is-better online checkpoint selection score (`compute_selection_score`, `extract_selection_score`, `load_best_selection_score`) combining likelihoods, span NLLs, conditioning fidelity, and collapse penalties.
- **`train.py`**: `TrainState` / `TrainStepOutput` PyTrees, linear-warmup cosine-decay AdamW with gradient clipping (`learning_rate_schedule`, `build_optimizer`), JIT-compiled `make_train_step()` with EMA warmup and logit z-loss, and resumable `train_loop()` logging to TensorBoardX and `metrics.jsonl`.
- **`eval.py`**: Periodic EMA validation (`evaluate_validation`, `make_val_eval_fn`) and full post-training test evaluation (`evaluate_test`) covering conditioning attribution, multi-fraction spans, `pyhmmer` novelty/Pfam retrieval, and `pyopal` diversity.
