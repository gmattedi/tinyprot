# tinyprot

`tinyprot` is a compact, hackable JAX/Flax **discrete diffusion model for 1D protein sequence generation**.

## Overview

- **Formulation:** Absorbing-state continuous-time **MDLM (SUBS)** training (`log-linear` or `cosine` schedules, exact continuous-time NELBO loss) paired with **Ancestral MDLM** and **Confidence-Guided ReMDM** reverse samplers and log-probability-space classifier-free guidance (CFG).
- **Architecture (`Featurizer` / `Trunk` / `Head`):**
  - `ProteinFeaturizer`: 24-token vocabulary (`20` canonical AAs + `[MASK]`, `[PAD]`, `[BOS]`, `[EOS]`), sinusoidal time embeddings, continuous physicochemical conditioning (`log_length`, `net_charge_per_res`, `gravy`, `isoelectric_point`, `aromaticity`, `frac_charged`) with explicit observation masks, categorical conditioning (`superkingdom`, Top-256 `fold_family`), and per-property CFG dropout.
  - `DiT1DTrunk`: Domain-agnostic 1D Diffusion Transformer with Pre-RMSNorm, QK-RMSNorm, RoPE, AdaLN-Single, and SwiGLU FFN across 4 static length buckets (`128 / 256 / 384 / 512`).
  - `ProteinDiffusionHead`: Final AdaLN-Zero + float32 projection over the 20 canonical amino acids (exact SUBS).
- **Inpainting, Outpainting & Motif Scaffolding:** Trained with an 80/20 mixture of pure i.i.d. MDLM and structured active-region masking (internal spans, N-terminal prefixes, C-terminal suffixes) and exposed via a unified prompt DSL (`MKTLLV[30]GKLPA`, `[40]MKTLLVAGK[40]`, `[25]HE__H[40]E[20]`).
- **3-Tier Evaluation Suite:** Tier 1 training scalars (TensorBoard + JSONL), Tier 2 periodic EMA validation (exact NELBO/PPL, fixed-`t` recovery, span NLL/acc, biophysical realism & property fidelity), and Tier 3 post-training test evaluation (conditioning attribution, multi-fraction spans, `pyhmmer` novelty & Pfam retrieval, and `pyopal` SIMD pairwise identity diversity).

## Setup

Install dependencies (including `eval` for `pyhmmer`/`pyopal` and `data` for Swiss-Prot downloads) and set up pre-commit hooks with `uv`:

```bash
uv sync --extra eval --extra data
uv run pre-commit install
```

On NVIDIA CUDA 12 GPUs, include `--extra cuda12`.

## Data Preparation (Swiss-Prot)

Prepare homology-free (30% MMseqs2 identity) `train.parquet`, `val.parquet`, `test.parquet`, and `metadata.json` splits from UniProtKB/Swiss-Prot:

```bash
uv run python data/prepare_swissprot.py --output-dir data --threads 8
```

See [data/README.md](data/README.md) for MMseqs2 installation, Parquet schema details, and offline/cached TSV options.

## CLI Quickstart

### Train (`tinyprot-train`)

```bash
uv run tinyprot-train \
  --output-dir runs/base \
  --data.train-path data/train.parquet \
  --data.val-path data/val.parquet \
  --data.test-path data/test.parquet \
  --data.metadata-path data/metadata.json
```

Training writes `config.json`, `metrics.jsonl`, TensorBoard events, and atomic MessagePack checkpoints (`checkpoints/latest.msgpack` and `checkpoints/best.msgpack`). Re-running with `--output-dir <run_dir>` resumes automatically from `latest.msgpack`.

### Evaluate (`tinyprot-eval`)

Full Tier 3 evaluation on `test` (conditioning attribution, multi-fraction spans, `pyhmmer` novelty/retrieval, and `pyopal` diversity):

```bash
uv run tinyprot-eval \
  --checkpoint-dir runs/base \
  --split TEST \
  --checkpoint-name BEST
```

Fast Tier 2 validation check without `pyhmmer` retrieval:

```bash
uv run tinyprot-eval \
  --checkpoint-dir runs/base \
  --split VAL \
  --fast
```

### Sample (`tinyprot-sample`)

De novo generation:

```bash
uv run tinyprot-sample \
  --checkpoint-dir runs/base \
  --length 150 \
  --num-samples 8 \
  --output-fasta outputs/de_novo.fasta
```

Inpainting (internal span) and N-/C-terminal outpainting:

```bash
uv run tinyprot-sample \
  --checkpoint-dir runs/base \
  --prompt "MKTLLV[30]GKLPA" \
  --num-samples 4 \
  --output-fasta outputs/inpaint.fasta

uv run tinyprot-sample \
  --checkpoint-dir runs/base \
  --prompt "[40]MKTLLVAGK[40]" \
  --num-samples 4 \
  --output-fasta outputs/outpaint.fasta
```

Property- and family-conditioned generation:

```bash
uv run tinyprot-sample \
  --checkpoint-dir runs/base \
  --length 160 \
  --num-samples 8 \
  --superkingdom Bacteria \
  --fold-family PF00069 \
  --gravy -0.4 \
  --net-charge-per-res 0.05 \
  --sampling.cfg-scale 1.5 \
  --output-fasta outputs/conditioned.fasta
```

Run `--help` on any command (`uv run tinyprot-train --help`, `uv run tinyprot-eval --help`, `uv run tinyprot-sample --help`) for all configuration flags.

## Cloud Training (Vertex AI)

For GPU training and evaluation on Google Cloud Vertex AI (lean `python:3.12-slim` + `jax[cuda12]` Docker image, single-region `us-central1` co-location, Spot auto-resume, and hard timeout/cost guardrails), see [`deploy/README.md`](deploy/README.md).

## Documentation

Build or serve the MkDocs Material + `mkdocstrings` documentation site locally:

```bash
uv sync --extra docs
uv run mkdocs serve
uv run mkdocs build --strict
```

Package-level overviews live alongside the source tree:

- [`src/tinyprot/README.md`](src/tinyprot/README.md) — top-level config, jaxtyping, and CLI runner
- [`src/tinyprot/data/README.md`](src/tinyprot/data/README.md) — vocabulary, physicochemical properties, prompt DSL, and bucketed batching
- [`src/tinyprot/model/README.md`](src/tinyprot/model/README.md) — `ProteinFeaturizer`, `DiT1DTrunk`, `ProteinDiffusionHead`, and `ProteinDenoiser`
- [`src/tinyprot/diffusion/README.md`](src/tinyprot/diffusion/README.md) — schedules, masking, NELBO loss, reverse samplers, metrics, and retrieval
- [`src/tinyprot/training/README.md`](src/tinyprot/training/README.md) — atomic checkpointing, EMA training loop, and Tier 2/3 evaluation
- [`data/README.md`](data/README.md) — Swiss-Prot preparation, MMseqs2 clustering, and Parquet schema

## Development

Run linting, formatting, type checking, tests, and pre-commit hooks:

```bash
uv run ruff check --fix .
uv run ruff format .
uv run ty check
uv run pytest
uv run pre-commit run --all-files
```
