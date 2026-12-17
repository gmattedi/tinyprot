# `tinyprot.model`

Modular Flax/JAX discrete diffusion denoiser composed of a domain-specific featurizer, domain-agnostic 1D DiT trunk, and exact SUBS 20-AA head.

- **`featurizer.py`**: `ProteinFeaturizer` embedding the 24-token vocabulary, continuous-time sinusoidal embeddings, 6 continuous properties with explicit observation masks (plus `cont_dropout_rate=0.10` in the continuous MLP), and categorical `superkingdom` + `fold_family` IDs into `TrunkInputs`, plus `apply_cfg_dropout()` (`p_uncond=0.10`, `p_prop_drop=0.40`, `cont_jitter_std=0.05`).
- **`trunk.py`**: Domain-agnostic `DiT1DTrunk` and `DiTBlock` using Pre-RMSNorm, QK-RMSNorm, 1D RoPE, shared AdaLN-Single modulation, SwiGLU FFN, residual dropout (`dropout_rate=0.10`), linearly scheduled DropPath (`drop_path_rate=0.10`), per-block gradient checkpointing (`remat=True` via `nn.remat`), and length-masked attention (`cudnn` Flash on bf16 GPU or `xla`).
- **`head.py`**: `ProteinDiffusionHead`, the final AdaLN-Zero + RMSNorm + linear output head projecting to `float32` logits over the 20 canonical amino acids (exact SUBS; the iterative reverse diffusion loop wraps the full `ProteinDenoiser` in `tinyprot.diffusion.sampling`).
- **`denoiser.py`**: `ProteinDenoiser` composing featurizer, trunk, and head with optional training CFG dropout, plus the `init_batch()` and `forward_batch()` helpers for `ProteinBatch` inputs.
