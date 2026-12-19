<div align="center">

# tinyprot

<p><strong>Compact, hackable masked discrete diffusion (MDLM) for protein sequence generation in JAX/Flax.</strong></p>

<p>
  <img src="https://img.shields.io/badge/python-3.12--3.13-3776ab?style=flat-square" alt="Python 3.12–3.13">
  <img src="https://img.shields.io/badge/JAX-Flax-0d9488?style=flat-square" alt="JAX / Flax">
  <a href="https://github.com/gmattedi/tinyprot/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/release-v0.1.0-0f172a?style=flat-square" alt="Release v0.1.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-16a34a?style=flat-square" alt="License MIT"></a>
</p>

<p>
  <a href="#quickstart">Quickstart</a> ·
  <a href="#pretrained-model">Pretrained Model</a> ·
  <a href="#examples">Examples</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#training-and-evaluation">Train &amp; Eval</a> ·
  <a href="#documentation">Docs</a>
</p>

</div>

Generate de novo protein sequences, steer physicochemical properties with classifier-free guidance, scaffold fixed catalytic motifs, or outpaint N- and C-terminal extensions — all from a single ~41M-parameter Diffusion Transformer.

<p align="center">
  <img src="docs/assets/capabilities.svg" alt="tinyprot discrete protein diffusion capabilities overview" width="100%">
</p>

## Quickstart

Install dependencies, download the pretrained checkpoint, and sample sequences locally:

```bash
# 1. Install runtime dependencies (add --extra cuda12 on NVIDIA GPUs)
uv sync --no-dev

# 2. Download the v0.1.0 pretrained checkpoint
mkdir -p runs
curl -fL https://github.com/gmattedi/tinyprot/releases/download/v0.1.0/tinyprot-base-v0.1.0.tar.gz \
  | tar -xz -C runs

# 3. Scaffold around a catalytic HE__H motif with 25-residue flanks
uv run --no-dev tinyprot-sample \
  --checkpoint-dir runs/base-v0.1.0 \
  --prompt "[25]HE__H[25]" \
  --num-samples 4 --seed 3 \
  --output-fasta outputs/scaffold.fasta

# 4. Steer physicochemical properties with classifier-free guidance
uv run --no-dev tinyprot-sample \
  --checkpoint-dir runs/base-v0.1.0 \
  --length 80 --num-samples 4 \
  --gravy -0.6 --isoelectric-point 9.5 \
  --sampling.cfg-scale 1.5 \
  --output-fasta outputs/steered.fasta
```

## Pretrained Model

Summary of the [`v0.1.0`](https://github.com/gmattedi/tinyprot/releases/tag/v0.1.0) checkpoint evaluated on a homology-filtered 30%-identity Swiss-Prot test split (`N = 3,021`; see [`docs/cli.md`](docs/cli.md) for the evaluation protocol):

| Metric | `v0.1.0` |
| :--- | :--- |
| **Model** | `41.45M` parameters, `35k` steps on Swiss-Prot |
| **Test perplexity** | `15.1` conditioned / `16.2` unconditioned *(vs. `18.2` unigram)* |
| **Property steering** | `R² = 0.99` across all 5 non-length physicochemical properties (`GRAVY MAE 0.02`, `pI MAE 0.25`) |
| **Motif & span editing** | `100%` motif preservation, `50%` Pfam retention on `30%` masked spans |
| **Novelty** | `0%` exact training matches (`0%` above `80%` sequence identity) |

## Examples

Sample outputs from the pretrained checkpoint:

- **Motif scaffolding (`[25]HE__H[25]`):**
  `GTVEKDSQIPPERLKCSVCKPHGMW` **`HERYH`** `CDNSSCRACNARKAPHVREQECGPR` *(flanked by `CSVC` / `CDNSSC` cysteines)*
- **Property steering (`80` residues):**
  `GRAVY +1.20` → `+1.200` · `GRAVY -1.00, pI 4.5` → `-1.01, pI 4.0`

## Architecture

- **Conditioning & embeddings:** 24-token vocabulary (20 canonical amino acids + 4 special tokens), sinusoidal diffusion-time embeddings, 6 continuous physicochemical properties, and categorical superkingdom / top-256 Pfam embeddings trained for classifier-free guidance.
- **Backbone:** 12-layer Diffusion Transformer (DiT) with Pre-RMSNorm, QK-RMSNorm, RoPE, AdaLN-Single, and SwiGLU.
- **Discrete diffusion:** Continuous-time absorbing-state MDLM (SUBS parameterization) with ancestral (default), confidence-guided ReMDM, ReMDM-cap, and max-probability confidence unmasking reverse samplers, log-probability CFG, and a unified prompt DSL for inpainting, scaffolding, and outpainting.

See [`docs/architecture.md`](docs/architecture.md) for equations, hyperparameters, and module details.

## Training and Evaluation

Install the training and evaluation extras (`uv sync --extra data --extra eval`) to build Swiss-Prot splits, train from scratch, or run the evaluation suite (see [`deploy/README.md`](deploy/README.md) for cloud GPU training):

```bash
uv run python data/prepare_swissprot.py --output-dir data --threads 8
uv run tinyprot-train --output-dir runs/base
uv run tinyprot-eval --checkpoint-dir runs/base --split TEST --checkpoint-name BEST
```

## Documentation

Run `make check` (see [`Makefile`](Makefile)) for formatting, linting, type checks, tests, and docs builds, or install `--extra docs` and run `uv run mkdocs serve` to preview the documentation site locally.

- **Guides:** [Architecture](docs/architecture.md) · [Data & Conditioning](docs/data.md) · [Data Preparation](data/README.md) · [CLI & Evaluation](docs/cli.md) · [Cloud Training](deploy/README.md)
- **Packages:** [`tinyprot`](src/tinyprot/README.md) · [`tinyprot.data`](src/tinyprot/data/README.md) · [`tinyprot.model`](src/tinyprot/model/README.md) · [`tinyprot.diffusion`](src/tinyprot/diffusion/README.md) · [`tinyprot.training`](src/tinyprot/training/README.md)
