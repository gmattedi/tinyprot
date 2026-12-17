<div align="center">

# tinyprot

<p><strong>Compact, hackable absorbing-state discrete diffusion (MDLM) for protein sequence generation in JAX/Flax.</strong></p>

<p>
  <img src="https://img.shields.io/badge/python-3.12--3.13-3776ab?style=flat-square" alt="Python 3.12–3.13">
  <img src="https://img.shields.io/badge/JAX-Flax-0d9488?style=flat-square" alt="JAX / Flax">
  <a href="https://github.com/gmattedi/tinyprot/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/release-v0.1.0-0f172a?style=flat-square" alt="Release v0.1.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-16a34a?style=flat-square" alt="License MIT"></a>
</p>

<p>
  <a href="#quickstart">Quickstart</a> ·
  <a href="#pretrained-model-base-35k-v2">Results</a> ·
  <a href="#example-outputs">Examples</a> ·
  <a href="#training-evaluation-and-data">CLI</a> ·
  <a href="#documentation-and-development">Docs</a>
</p>

</div>

<p align="center">
  <img src="docs/assets/capabilities.svg" alt="tinyprot discrete protein diffusion capabilities overview" width="100%">
</p>

## Quickstart

Run inference locally in under a minute — works on CPU with no GPU, `gcloud`, `pyhmmer`, or dataset download required.

```bash
# 1. Install core runtime dependencies (add --extra cuda12 on NVIDIA GPUs)
uv sync --no-dev

# 2. Download the self-contained v0.1.0 bundle (weights, config, metadata, test_metrics)
mkdir -p runs
curl -fL https://github.com/gmattedi/tinyprot/releases/download/v0.1.0/tinyprot-base-35k-v2.tar.gz \
  | tar -xz -C runs

# 3. Sample (metadata.json is auto-discovered from runs/base-35k-v2/)
# Motif scaffolding: clamp catalytic HE__H with 25-AA flanks
uv run --no-dev tinyprot-sample \
  --checkpoint-dir runs/base-35k-v2 \
  --prompt "[25]HE__H[25]" \
  --num-samples 4 --seed 3 \
  --output-fasta outputs/scaffold.fasta

# Property-steered generation with classifier-free guidance
uv run --no-dev tinyprot-sample \
  --checkpoint-dir runs/base-35k-v2 \
  --length 80 --num-samples 4 \
  --gravy -0.6 --isoelectric-point 9.5 \
  --sampling.cfg-scale 1.5 \
  --output-fasta outputs/steered.fasta
```

## Pretrained Model (`base-35k-v2`)

Evaluated on the homology-free 30%-ID Swiss-Prot `TEST` split (`N = 3,021`). Full metrics are bundled in `runs/base-35k-v2/test_metrics.json` inside the [`v0.1.0`](https://github.com/gmattedi/tinyprot/releases/tag/v0.1.0) tarball; see [`docs/cli.md`](docs/cli.md) for the evaluation protocol.

| Benchmark | `base-35k-v2` (`TEST`) |
| :--- | :--- |
| **Model & Cost** | `41.45M` params, `35k` steps on Swiss-Prot (`~$3.85` on 1× Spot A100) |
| **Perplexity (`TEST`, `N = 3,021`)** | `15.1` cond / `16.2` uncond *(vs. `18.2` unigram)* |
| **Property Steering** | `R² = 0.99` across 5 physicochemical properties (`GRAVY MAE 0.02`, `pI MAE 0.25`) |
| **Motif & Span Editing** | `100%` clamp integrity, `50%` Pfam retention on 30% masked spans |
| **Novelty & Diversity** | `0%` exact train matches (`0%` `>80%` ID), `99%` initiator-Met, `2.9%` one-shot Pfam `phmmer` recall (`65%` precision given hit) |

> [!NOTE]
> **Scope & Limitations:** `tinyprot` is a sequence-only educational proof-of-concept (`<= 510` AA) without 3D structure folding (ESMFold / AlphaFold) or wet-lab validation yet. Treat Pfam conditioning as a soft steering signal rather than reliable one-shot homolog generation.

## Example Outputs

Verified local CPU draws from `base-35k-v2`:

- **Motif scaffolding (`[25]HE__H[25]`):**
  `GTVEKDSQIPPERLKCSVCKPHGMW` **`HERYH`** `CDNSSCRACNARKAPHVREQECGPR` *(flanked by `CSVC`/`CDNSSC` cysteines)*
- **Property steering (`80` AA):**
  `GRAVY +1.20` → realized `+1.200`; `GRAVY -1.00, pI 4.5` → realized `-1.01, pI 4.0`

## Architecture

- **`ProteinFeaturizer`:** 24-token AA vocabulary, sinusoidal time embeddings, 6 continuous physicochemical properties with observation masks, and categorical superkingdom / Top-256 Pfam embeddings with CFG dropout.
- **`DiT1DTrunk`:** 12-layer domain-agnostic 1D Diffusion Transformer with Pre-RMSNorm, QK-RMSNorm, 1D RoPE, AdaLN-Single, SwiGLU, and static length buckets.
- **`ProteinDiffusionHead` & Diffusion Loop:** Exact continuous-time absorbing-state MDLM (SUBS) with `Ancestral` (default) and `ReMDM-cap` reverse samplers, log-prob CFG, and a unified prompt DSL. See [`docs/architecture.md`](docs/architecture.md) for formulas and hyperparameters.

## Training, Evaluation, and Data

Install full extras (`uv sync --extra eval --extra data --extra docs`) to prepare Swiss-Prot splits, train locally, or run Tier 2/3 evaluation (see [`deploy/README.md`](deploy/README.md) for Vertex AI Spot GPU training):

```bash
uv run python data/prepare_swissprot.py --output-dir data --threads 8
uv run tinyprot-train --output-dir runs/base
uv run tinyprot-eval --checkpoint-dir runs/base --split TEST --checkpoint-name BEST
```

## Documentation and Development

Run `make check` for formatting, linting, type checks, tests, and strict docs build, or `uv run mkdocs serve` to preview the documentation site locally.

- **Guides:** [Architecture](docs/architecture.md) · [Data & Conditioning](docs/data.md) · [CLI & Evaluation](docs/cli.md) · [Cloud Training](deploy/README.md)
- **Package READMEs:** [`tinyprot`](src/tinyprot/README.md) · [`data`](src/tinyprot/data/README.md) · [`model`](src/tinyprot/model/README.md) · [`diffusion`](src/tinyprot/diffusion/README.md) · [`training`](src/tinyprot/training/README.md) · [`data/`](data/README.md) · [`deploy/`](deploy/README.md)
