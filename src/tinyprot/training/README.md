# `tinyprot.training`

Training, checkpointing, and evaluation infrastructure for `tinyprot`. Handles atomic MessagePack checkpoint serialization and lean inference-weight export, unified validation checkpoint selection, the JIT-compiled EMA training loop with warmup-cosine AdamW, and periodic validation plus full post-training test evaluation.

See [CLI & Evaluation](../../../docs/cli.md) for training and evaluation workflows.
