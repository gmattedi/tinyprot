# tinyprot

`tinyprot` is a compact, hackable JAX/Flax **discrete diffusion model for 1D protein sequence generation** — an educational proof-of-concept for controllable sequence design, inpainting, outpainting, and motif scaffolding.

## Overview

- **Formulation:** Absorbing-state continuous-time **MDLM (SUBS)** training (`cosine` default or `log-linear` schedules, exact continuous-time NELBO loss with `max_loss_weight=20.0`, `min_active_tokens=16.0`, and `logit_z_loss_weight=1e-4`) paired with **Ancestral MDLM**, **Confidence-Guided ReMDM** (stored masked-time confidence), and **ReMDM-cap** (unbiased uniform remasking) reverse samplers with log-probability-space classifier-free guidance (CFG).
- **Architecture (`Featurizer` / `Trunk` / `Head`):**
  - `ProteinFeaturizer`: 24-token vocabulary (`20` canonical AAs + `[MASK]`, `[PAD]`, `[BOS]`, `[EOS]`), sinusoidal time embeddings, continuous physicochemical conditioning (`log_length`, `net_charge_per_res`, `gravy`, `isoelectric_point`, `aromaticity`, `frac_charged`) with explicit observation masks, continuous jitter (`cont_jitter_std=0.05`) + MLP dropout (`cont_dropout_rate=0.10`), categorical conditioning (`superkingdom`, Top-256 `fold_family`), and per-property CFG dropout (`p_uncond=0.10`, `p_prop_drop=0.40`).
  - `DiT1DTrunk`: Domain-agnostic 1D Diffusion Transformer with Pre-RMSNorm, QK-RMSNorm, RoPE, AdaLN-Single, SwiGLU FFN, residual dropout (`0.10`), and linearly scheduled DropPath (`0.10`) across 4 static length buckets (`128 / 256 / 384 / 512`).
  - `ProteinDiffusionHead`: Final AdaLN-Zero + float32 projection over the 20 canonical amino acids (exact SUBS).
- **Inpainting, Outpainting & Motif Scaffolding:** Trained with an 80/20 mixture of pure i.i.d. MDLM and structured active-region masking (internal spans, N-terminal prefixes, C-terminal suffixes) and exposed via a unified prompt DSL (`MKTLLV[30]GKLPA`, `[40]MKTLLVAGK[40]`, `[25]HE__H[40]E[20]`).
- **3-Tier Evaluation Suite:** Tier 1 windowed training scalars (TensorBoard + JSONL, including `loss_z`, `grad_norm_max`, `grad_clip_frac`), Tier 2 periodic EMA validation (exact NELBO/PPL, fixed-`t` recovery, span NLL/acc, biophysical realism, `distinct_3mer_ratio`, property fidelity, and unified `selection_score` best-checkpointing), and Tier 3 post-training test evaluation (conditioning attribution, multi-fraction spans, separate `novelty_uncond/*` & `novelty_cond/*` `pyhmmer` novelty & Pfam retrieval, and `pyopal` SIMD pairwise identity diversity).

## Setup

**Core inference only (CPU):** sampling from a pretrained checkpoint only requires core dependencies — no `gcloud`, `pyhmmer`, or dataset download needed:

```bash
uv sync
```

On NVIDIA CUDA 12 GPUs, include `--extra cuda12`.

**Full training, data preparation, evaluation, and docs:** install the `eval` (`pyhmmer`/`pyopal`), `data` (Swiss-Prot downloads), and `docs` extras plus pre-commit hooks:

```bash
uv sync --extra eval --extra data --extra docs
uv run pre-commit install
```

## Pretrained Model (`base-35k-v2`)

### 60-Second Inference Quickstart (CPU or GPU)

1. Install core dependencies with `uv sync` (or `uv sync --extra cuda12` on NVIDIA GPUs).
2. Download the self-contained [`v0.1.0`](https://github.com/gmattedi/tinyprot/releases/tag/v0.1.0) GitHub Release bundle (~`150 MB`: lean EMA weights + `config.json` + `metadata.json` + `test_metrics.json`):

```bash
mkdir -p runs
curl -fL https://github.com/gmattedi/tinyprot/releases/download/v0.1.0/tinyprot-base-35k-v2.tar.gz \
  | tar -xz -C runs
```

3. Generate sequences directly from `--checkpoint-dir runs/base-35k-v2` (`metadata.json` is auto-discovered from `runs/base-35k-v2/metadata.json`, so no `--metadata-path` or `data/` directory is needed):

```bash
# De novo generation
uv run tinyprot-sample \
  --checkpoint-dir runs/base-35k-v2 \
  --length 150 \
  --num-samples 4 \
  --output-fasta outputs/de_novo.fasta

# Physicochemical property steering
uv run tinyprot-sample \
  --checkpoint-dir runs/base-35k-v2 \
  --length 80 \
  --num-samples 4 \
  --superkingdom Bacteria \
  --gravy 1.20 \
  --frac-charged 0.08 \
  --sampling.cfg-scale 1.5 \
  --output-fasta outputs/steered.fasta

# Motif scaffolding (clamp catalytic HE__H with 25-AA flanks)
uv run tinyprot-sample \
  --checkpoint-dir runs/base-35k-v2 \
  --prompt "[25]HE__H[25]" \
  --num-samples 4 \
  --seed 3 \
  --output-fasta outputs/scaffold.fasta
```

### Held-Out `TEST` Benchmarks (`base-35k-v2`)

**Model & Cost:** **41.45M parameters**, trained for **35,000 steps** (~3h14m on 1× Spot NVIDIA A100 40GB, **~$3.85**), best EMA checkpoint selected at step 30,000, evaluated with `Ancestral` (64 steps, `T=1.0`, `CFG=1.5`) on the homology-free (30% MMseqs2 ID) Swiss-Prot `TEST` split (`N = 3,021`).

| Category | `base-35k-v2` (`TEST`) | Matched Swiss-Prot Baseline / Notes |
| :--- | :--- | :--- |
| **Perplexity (`PPL`)** | `15.13` full cond / `16.20` uncond (`ΔNLL_cond = +0.068 nats`) | Unigram `18.21`, bigram `18.00` |
| **Physicochemical Steering** (`5` properties) | `R²_mean = 0.9906` (`GRAVY R² = 0.996` / MAE `0.023`, `pI R² = 0.978` / MAE `0.252`, `aromaticity R² = 0.996`, `frac_charged R² = 0.994`, `net_charge R² = 0.989`) | Target vs. realized across held-out `TEST` conditioning targets |
| **Sequence Realism** (cond / uncond) | `aa_jsd_1mer = 0.00014 / 0.00079`, `aa_jsd_2mer = 0.00098 / 0.00253`, `init_M = 98.8% / 99.0%`, `low_complexity = 1.31% / 0.59%`, `distinct_3mer = 0.955 / 0.963` | Real `val512`: `aa_jsd_2mer = 0.00086`, `init_M = 99.3%`, `low_complexity = 1.52%`, `distinct_3mer = 0.951` |
| **Pfam Family Retrieval** (`phmmer E < 1e-3`, 512 draws / 256 families) | `2.93%` Top-1 recall (`15/512`), `2.15%` novel `<40%` train-ID recall, **`65.2%` precision given hit** (`15/23`) | ~690× hit-conditional precision enrichment (`65.2%` vs. `0.095%` mean train Pfam prior); `0.0%` exact train matches & `0.0%` `nn_id > 80%` |
| **Diversity & Span Editing** (`pyopal` + 30% spans) | `effective_50id = 1.000`, `global_pw_id = 6.00%` (`p95 = 13.46%`), `clamp_integrity = 100%`, `span family_retention = 50.0%`, `within_inpaint_pos_entropy = 3.12 bits`, `junction_2mer_jsd = 0.409` | Real `test`: `global_pw_id = 5.92%` (`p95 = 13.46%`); real Swiss-Prot finite-sample baseline at `128/256` seams: `0.419` |

### Example Outputs (CPU, `base-35k-v2`)

Real outputs generated locally on CPU with `base-35k-v2`:

- **Motif scaffolding (`[25]HE__H[25]`, seed 3):**
  `GTVEKDSQIPPERLKCSVCKPHGMW` **`HERYH`** `CDNSSCRACNARKAPHVREQECGPR`
  *(55 AA, `GRAVY -1.200`, `pI 8.38` — flanked the `HE__H` catalytic motif with zinc-finger-like `CSVC` / `CDNSSC` cysteines.)*
- **N-terminal outpainting (`[25]MKTLVQAGLP`, seed 3):**
  `MDPINDHIQPSLGLTTAILVVVTFI` **`MKTLVQAGLP`**
  *(35 AA, `GRAVY 0.863`, naturally starts with initiator `M`.)*
- **Physicochemical steering (80 AA, Bacteria / Eukaryota):**
  - Target `gravy=+1.20, frac_charged=0.08` → realized `GRAVY = 1.200` (exact) and `1.185`.
  - Target `gravy=-1.00, net_charge=-0.15, pI=4.50` → realized `GRAVY = -1.010`, `Charge/res = -0.143`, `pI = 4.01`.
- **Soft Pfam steering:** In uncherry-picked `PF00046` (Homeobox) CPU draws, the model spontaneously synthesized the canonical Homeobox helix-3 DNA-binding motif `VQIWFQNQR` (`W-F-Q-N-R`).

### Limitations & Scope

> **Proof-of-concept notice:** `tinyprot` (`base-35k-v2`) is a sequence-only **41.45M-parameter educational demo** trained on Swiss-Prot (`<= 510` AA), not a SOTA or production protein design system.
>
> - **No structural or wet-lab validation:** outputs have not yet been evaluated with 3D structure folding (ESMFold / AlphaFold) or experimental assays.
> - **Modest one-shot Pfam recall:** conditional `phmmer` Top-1 recall is `2.93%` at `T=1.0` (though precision among significant hits is `65.2%`) — Pfam conditioning is best treated as a soft steering signal, alongside strong continuous property control and span editing.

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

Common development workflows are available through the root [`Makefile`](Makefile) (run `make` or `make help` to list all targets):

```bash
make sync         # uv sync --extra eval --extra data --extra docs + pre-commit install
make format       # ruff check --fix + ruff format
make lint         # ruff check + ruff format --check + ty check
make pre-commit   # pre-commit run --all-files
make test         # pytest
make docs         # mkdocs build --strict
make check        # pre-commit + test + docs
```
