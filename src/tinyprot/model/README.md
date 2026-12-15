# `tinyprot.model`

Modular Flax/JAX discrete diffusion denoiser composed of a domain-specific featurizer, domain-agnostic 1D DiT trunk, and exact SUBS 20-AA head.

- **`featurizer.py`**: `ProteinFeaturizer` embedding the 24-token vocabulary, continuous-time sinusoidal embeddings, 6 continuous properties with explicit observation masks, and categorical `superkingdom` + `fold_family` IDs into `TrunkInputs`, plus `apply_cfg_dropout()`.
- **`trunk.py`**: Domain-agnostic `DiT1DTrunk` and `DiTBlock` using Pre-RMSNorm, QK-RMSNorm, 1D RoPE, shared AdaLN-Single modulation, SwiGLU FFN, and length-masked attention (`cudnn` Flash on bf16 GPU or `xla`).
- **`head.py`**: `ProteinDiffusionHead` applying final AdaLN-Zero + RMSNorm and projecting to `float32` logits over the 20 canonical amino acids (exact SUBS).
- **`denoiser.py`**: `ProteinDenoiser` composing featurizer, trunk, and head with optional training CFG dropout, plus the `forward_batch()` helper for `ProteinBatch` inputs.
