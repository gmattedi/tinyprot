# `tinyprot.model`

Modular Flax/JAX discrete diffusion denoiser composed of a domain-specific featurizer, 1D DiT trunk, and exact SUBS 20-AA output head.

- **`featurizer.py`**: `ProteinFeaturizer` embedding the 24-token vocabulary, continuous-time sinusoidal embeddings, 6 continuous properties with explicit observation masks (with continuous-MLP dropout), and categorical `superkingdom` + `fold_family` IDs into `TrunkInputs`, plus `apply_cfg_dropout()` for conditioning dropout and jitter.
- **`trunk.py`**: Domain-agnostic `DiT1DTrunk` and `DiTBlock` using Pre-RMSNorm, QK-RMSNorm, 1D RoPE, shared AdaLN-Single modulation, SwiGLU FFN, residual dropout, linearly scheduled DropPath, gradient checkpointing (`nn.remat`), and length-masked attention.
- **`head.py`**: `ProteinDiffusionHead`, the final AdaLN-Zero + RMSNorm + linear output head projecting trunk hidden states to `float32` logits over the 20 canonical amino acids (exact SUBS).
- **`denoiser.py`**: `ProteinDenoiser` composing featurizer, trunk, and head with optional training CFG dropout, plus `init_batch()` and `forward_batch()` helpers for `ProteinBatch` inputs.
