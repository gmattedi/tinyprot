<div align="center">

# tinyprot

<p><strong>Compact, hackable masked discrete diffusion (MDLM) for protein sequence generation in JAX/Flax.</strong></p>

<p>
  <img src="https://img.shields.io/badge/python-3.12--3.13-3776ab?style=flat-square" alt="Python 3.12–3.13">
  <img src="https://img.shields.io/badge/JAX-Flax-0d9488?style=flat-square" alt="JAX / Flax">
  <a href="https://github.com/gmattedi/tinyprot/releases/tag/v0.2.0"><img src="https://img.shields.io/badge/release-v0.2.0-0f172a?style=flat-square" alt="Release v0.2.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-16a34a?style=flat-square" alt="License MIT"></a>
</p>

<p>
  <a href="#quickstart">Quickstart</a> ·
  <a href="#pretrained-models">Pretrained Models</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#training-and-evaluation">Train &amp; Eval</a> ·
  <a href="#documentation">Docs</a>
</p>

</div>

Generate de novo globular protein domains, steer Pfam fold families and physicochemical properties with classifier-free guidance, scaffold fixed catalytic motifs, or outpaint N- and C-terminal extensions — all from a single ~41M-parameter Diffusion Transformer.

<p align="center">
  <img src="docs/assets/capabilities.svg" alt="tinyprot discrete protein diffusion capabilities overview" width="100%">
</p>

## Quickstart

Install dependencies, download the `v0.2.0` pretrained checkpoint, and sample sequences locally:

```bash
# 1. Install runtime dependencies (add --extra cuda12 on NVIDIA GPUs)
uv sync --no-dev

# 2. Download the v0.2.0 pretrained checkpoint (Pfam 39.0 globular domains)
mkdir -p runs
curl -fL https://github.com/gmattedi/tinyprot/releases/download/v0.2.0/tinyprot-base-v0.2.0.tar.gz \
  | tar -xz -C runs

# 3. Generate Ubiquitin-fold domains with confidence-guided unmasking
uv run --no-dev tinyprot-sample \
  --checkpoint-dir runs/base-v0.2.0 \
  --fold-family PF00240 --length 72 --num-samples 4 \
  --sampling.sampler MAXPROB_CONF --sampling.temperature 0.80 \
  --output-fasta outputs/ubiquitin.fasta

# 4. Scaffold around a catalytic motif or steer physicochemical properties
uv run --no-dev tinyprot-sample \
  --checkpoint-dir runs/base-v0.2.0 \
  --prompt "[25]HE__H[25]" --num-samples 4 \
  --sampling.sampler MAXPROB_CONF --sampling.temperature 0.80 \
  --output-fasta outputs/scaffold.fasta
```

## Pretrained Models

[`v0.2.0`](https://github.com/gmattedi/tinyprot/releases/tag/v0.2.0) trains on 256 soluble globular Pfam 39.0 domains (`50–254` aa, joint cross-family 40%-identity split), while [`v0.1.0`](https://github.com/gmattedi/tinyprot/releases/tag/v0.1.0) covers broader full-length Swiss-Prot sequences (`32–510` aa, 30%-identity split). Structure foldability is evaluated with ESMFold (`pLDDT >= 70` and `pTM >= 0.50`) and TM-align against held-out native structures using `MAXPROB_CONF` sampling:

| Metric | `v0.2.0` (Pfam 39.0 domains) | `v0.1.0` (Swiss-Prot) |
| :--- | :--- | :--- |
| **Parameters / steps** | `41.45M` / `80k` steps | `41.45M` / `35k` steps |
| **Test perplexity** | `10.1` cond / `13.4` uncond | `15.1` cond / `16.2` uncond |
| **ESMFold foldability** | `84.4%` Pfam (`T=0.80`), `71.9%` uncond (`T=0.65`), `68.8%` long `140–240` aa *(vs. `1.6%` Pfam HMM)* | — |
| **Structural fidelity** | `100%` TM-align `>= 0.50` (`TM 0.84`, `1.2 Å` RMSD vs. `0.54` HMM); `98.4%` Pfam Top-1 | `50%` Pfam retention on `30%` masked spans |
| **Property steering** | `R² = 0.994` across continuous properties | `R² = 0.991` across continuous properties |
| **Novelty** | `0%` exact train matches (`38–52%` fold at `<50%` nearest-neighbor ID) | `0%` exact train matches |

<p align="center">
  <img src="docs/assets/folded_samples.png" alt="ESMFold-predicted 3D structures of novel tinyprot v0.2.0 sequences" width="100%">
  <sub><em>ESMFold-predicted 3D structures of novel <code>v0.2.0</code> designs across six Pfam families (55–229 aa, all &lt;50% sequence identity to training data), colored by per-residue pLDDT.</em></sub>
</p>

## Architecture

- **Conditioning & embeddings:** 24-token vocabulary (20 canonical amino acids + 4 special tokens), sinusoidal diffusion-time embeddings, 6 continuous physicochemical properties with explicit observation masks, top-256 Pfam fold-family embeddings, and optional superkingdom conditioning (`v0.1.0`) trained for classifier-free guidance.
- **Backbone:** 12-layer Diffusion Transformer (DiT) with Pre-RMSNorm, QK-RMSNorm, RoPE, AdaLN-Single, and SwiGLU.
- **Discrete diffusion:** Continuous-time absorbing-state MDLM (SUBS parameterization) with ancestral, confidence-guided ReMDM, ReMDM-cap, and max-probability confidence (`MAXPROB_CONF`) reverse samplers, log-probability CFG, and a unified prompt DSL for inpainting, scaffolding, and outpainting.

See [Architecture](docs/architecture.md) for equations and hyperparameter details.

## Training and Evaluation

Install the data and evaluation extras (`uv sync --extra data --extra eval`) to build datasets, train from scratch, or run the evaluation suite (see [Cloud Training](deploy/README.md) for Vertex AI GPU runs):

```bash
# Build the Pfam 39.0 globular domain dataset (or use prepare_swissprot.py for Swiss-Prot)
uv run python data/prepare_pfam.py --output-dir data --threads 8
uv run tinyprot-train --output-dir runs/base
uv run tinyprot-eval --checkpoint-dir runs/base --split TEST --checkpoint-name BEST
```

## Documentation

Run `make check` for formatting, linting, type checks, tests, and docs builds, or install `--extra docs` and run `uv run mkdocs serve` to preview the documentation site locally.

- **Guides:** [Architecture](docs/architecture.md) · [Data & Conditioning](docs/data.md) · [Data Preparation](data/README.md) · [CLI & Evaluation](docs/cli.md) · [Cloud Training](deploy/README.md) · [Package Overview](src/tinyprot/README.md)
