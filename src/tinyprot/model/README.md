# `tinyprot.model`

Flax/JAX discrete diffusion denoiser composed of a protein featurizer, a 1D Diffusion Transformer backbone, and a SUBS output head. Embeds sequence tokens, continuous diffusion time, six physicochemical properties with observation masks, Pfam fold families, and optional superkingdom conditioning into a Pre-RMSNorm/RoPE/AdaLN-Single transformer that predicts logits over the 20 canonical amino acids.

See [Architecture](../../../docs/architecture.md) for equations and hyperparameter details.
