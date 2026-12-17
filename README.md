<div align="center">

# tinyprot

<p><strong>Compact, hackable absorbing-state discrete diffusion (MDLM) for protein sequence generation in JAX/Flax.</strong></p>

<p>
  <img src="https://img.shields.io/badge/python-3.12%2B-3776ab?style=flat-square" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/JAX-Flax-0d9488?style=flat-square" alt="JAX / Flax">
  <img src="https://img.shields.io/badge/params-41.45M-4f46e5?style=flat-square" alt="Model 41.45M">
  <a href="https://github.com/gmattedi/tinyprot/releases/tag/v0.1.0"><img src="https://img.shields.io/badge/release-v0.1.0-0f172a?style=flat-square" alt="Release v0.1.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-16a34a?style=flat-square" alt="License MIT"></a>
</p>

<p>
  <a href="#60-second-quickstart-cpu-or-gpu">60s Quickstart</a> ·
  <a href="#held-out-test-benchmarks-base-35k-v2">Benchmarks</a> ·
  <a href="#example-outputs">Examples</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#cli-reference">CLI &amp; Training</a> ·
  <a href="#documentation">Docs</a>
</p>

</div>

<p align="center">
  <img src="docs/assets/capabilities.svg" alt="tinyprot discrete protein diffusion capabilities overview" width="100%">
</p>

## 60-Second Quickstart (CPU or GPU)

Sampling from the pretrained [`v0.1.0`](https://github.com/gmattedi/tinyprot/releases/tag/v0.1.0) checkpoint (`base-35k-v2`) runs locally on CPU or GPU with core dependencies only — no `gcloud`, `pyhmmer`, or dataset download required.

**1. Install core dependencies** (add `--extra cuda12` on NVIDIA CUDA 12 GPUs):

```bash
uv sync
```

**2. Download the self-contained `v0.1.0` bundle** (`146.6 MiB`: lean EMA weights, `config.json`, `metadata.json`, and `test_metrics.json`):

```bash
mkdir -p runs
curl -fL https://github.com/gmattedi/tinyprot/releases/download/v0.1.0/tinyprot-base-35k-v2.tar.gz \
  | tar -xz -C runs
```

**3. Sample sequences** (`metadata.json` is auto-discovered from `runs/base-35k-v2/metadata.json`):

```bash
# Motif scaffolding (clamp catalytic HE__H with 25-AA flanks)
uv run tinyprot-sample \
  --checkpoint-dir runs/base-35k-v2 \
  --prompt "[25]HE__H[25]" \
  --num-samples 4 \
  --seed 3 \
  --output-fasta outputs/scaffold.fasta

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

# De novo generation
uv run tinyprot-sample \
  --checkpoint-dir runs/base-35k-v2 \
  --length 150 \
  --num-samples 4 \
  --output-fasta outputs/de_novo.fasta
```

> **Full training, data prep, eval, and docs extras:** run `uv sync --extra eval --extra data --extra docs` and `uv run pre-commit install` (or `make sync`).

## Held-Out `TEST` Benchmarks (`base-35k-v2`)

**Model & Training:** `41.45M` parameters · `35,000` steps (`~3h14m` on `1× Spot A100 40GB`, `~$3.85`) · best EMA selected at step `30,000` · evaluated with `Ancestral` (`64` steps, `T = 1.0`, `CFG = 1.5`) on the homology-free 30%-ID Swiss-Prot `TEST` split (`N = 3,021`).

| Category | `base-35k-v2` (`TEST`) | Matched Swiss-Prot Baseline / Notes |
| :--- | :--- | :--- |
| **Perplexity (`PPL`)** | `15.13` full cond / `16.20` uncond (`ΔNLL_cond = +0.068 nats`) | Unigram `18.21`, bigram `18.00` |
| **Physicochemical Steering** (`5` properties) | `R²_mean = 0.9906` (`GRAVY R² = 0.996` / MAE `0.023`, `pI R² = 0.978` / MAE `0.252`, `aromaticity R² = 0.996`, `frac_charged R² = 0.994`, `net_charge R² = 0.989`) | Target vs. realized across held-out `TEST` conditioning targets |
| **Sequence Realism** (cond / uncond) | `aa_jsd_1mer = 0.00014 / 0.00079`, `aa_jsd_2mer = 0.00098 / 0.00253`, `init_M = 98.8% / 99.0%`, `low_complexity = 1.31% / 0.59%`, `distinct_3mer = 0.955 / 0.963` | Real `val512`: `aa_jsd_2mer = 0.00086`, `init_M = 99.3%`, `low_complexity = 1.52%`, `distinct_3mer = 0.951` |
| **Pfam Family Retrieval** (`phmmer E < 1e-3`, 512 draws / 256 families) | `2.93%` Top-1 recall (`15/512`), `2.15%` novel `<40%` train-ID recall, **`65.2%` precision given hit** (`15/23`) | ~690× hit-conditional precision enrichment (`65.2%` vs. `0.095%` mean train Pfam prior); `0.0%` exact train matches & `0.0%` `nn_id > 80%` |
| **Diversity & Span Editing** (`pyopal` + 30% spans) | `effective_50id = 1.000`, `global_pw_id = 6.00%` (`p95 = 13.46%`), `clamp_integrity = 100%`, `span family_retention = 50.0%`, `within_inpaint_pos_entropy = 3.12 bits`, `junction_2mer_jsd = 0.409` | Real `test`: `global_pw_id = 5.92%` (`p95 = 13.46%`); real Swiss-Prot finite-sample baseline at `128/256` seams: `0.419` |

## Example Outputs

Verified outputs generated locally on CPU with `base-35k-v2`:

- **Motif scaffolding (`[25]HE__H[25]`, seed 3):**
  `GTVEKDSQIPPERLKCSVCKPHGMW` **`HERYH`** `CDNSSCRACNARKAPHVREQECGPR`
  *(55 AA, `GRAVY -1.200`, `pI 8.38` — preserves the clamped `HE__H` catalytic motif while flanking it with zinc-finger-like `CSVC` / `CDNSSC` cysteines.)*
- **N-terminal outpainting (`[25]MKTLVQAGLP`, seed 3):**
  `MDPINDHIQPSLGLTTAILVVVTFI` **`MKTLVQAGLP`**
  *(35 AA, `GRAVY 0.863`, naturally initiates with `M`.)*
- **Physicochemical steering (80 AA, Bacteria / Eukaryota):**
  - Target `gravy=+1.20, frac_charged=0.08` → realized `GRAVY = 1.200` (exact) and `1.185`.
  - Target `gravy=-1.00, net_charge=-0.15, pI=4.50` → realized `GRAVY = -1.010`, `Charge/res = -0.143`, `pI = 4.01`.
- **Soft Pfam steering (`PF00046`, Homeobox):**
  In uncherry-picked CPU draws, the model spontaneously synthesized the canonical Homeobox helix-3 DNA-binding motif `VQIWFQNQR` (`W-F-Q-N-R`).

> [!NOTE]
> **Limitations & Scope:** `tinyprot` (`base-35k-v2`) is a sequence-only **41.45M-parameter educational proof-of-concept** trained on Swiss-Prot (`<= 510` AA), not a SOTA or production protein design system.
> - **No structural or wet-lab validation:** outputs have not yet been evaluated with 3D structure folding (ESMFold / AlphaFold) or experimental assays.
> - **Modest one-shot Pfam recall:** conditional `phmmer` Top-1 recall is `2.93%` at `T = 1.0` (though precision among significant hits is `65.2%`) — treat Pfam conditioning as a soft steering signal alongside strong continuous property control and span editing.

## Architecture

- **Modular `Featurizer` / `Trunk` / `Head` (`41.45M` params):**
  - `ProteinFeaturizer`: 24-token vocabulary (`20` canonical AAs + `[MASK]`, `[PAD]`, `[BOS]`, `[EOS]`), sinusoidal time embeddings, 6 continuous physicochemical properties (`log_length`, `net_charge_per_res`, `gravy`, `isoelectric_point`, `aromaticity`, `frac_charged`) with explicit observation masks, continuous jitter (`cont_jitter_std=0.05`) + MLP dropout (`cont_dropout_rate=0.10`), categorical `superkingdom` + Top-256 `fold_family`, and per-property CFG dropout (`p_uncond=0.10`, `p_prop_drop=0.40`).
  - `DiT1DTrunk`: 12-layer (`512d`, `8H`) domain-agnostic 1D Diffusion Transformer with Pre-RMSNorm, QK-RMSNorm, 1D RoPE, AdaLN-Single, SwiGLU FFN, residual dropout (`0.10`), linearly scheduled DropPath (`0.10`), and per-block gradient checkpointing (`remat=True`) across 4 static length buckets (`128 / 256 / 384 / 512`).
  - `ProteinDiffusionHead`: Final AdaLN-Zero + RMSNorm + linear output head projecting in `float32` onto the 20 canonical amino acids (exact SUBS; the iterative reverse diffusion loop calls the full `ProteinDenoiser` in `src/tinyprot/diffusion/sampling.py`).
- **Continuous-Time MDLM (SUBS) & Reverse Samplers:**
  - Exact continuous-time absorbing-state NELBO (`cosine` default or `log_linear` schedules, `max_loss_weight=20.0`, `min_active_tokens=16.0`, `logit_z_loss_weight=1e-4`).
  - Reverse sampling via **Ancestral MDLM** (default), **Confidence-Guided ReMDM** (stored un-tempered guided masked-time confidence), and **ReMDM-cap** (unbiased uniform remasking), all with log-probability-space CFG.
- **Unified Span Editing & 3-Tier Evaluation:**
  - Trained with an 80/20 mixture of pure i.i.d. MDLM and structured active-region masking (internal inpainting, N-terminal and C-terminal outpainting) and exposed via a single prompt DSL (`MKTLLV[30]GKLPA`, `[40]MKTLLVAGK[40]`, `[25]HE__H[40]E[20]`).
  - Evaluated across Tier 1 windowed training scalars (`loss_z`, `grad_norm_max`, `grad_clip_frac`), Tier 2 periodic EMA validation with unified `selection_score` best-checkpointing, and Tier 3 full test evaluation (paired conditioning attribution, `{15%, 30%, 50%}` spans, `pyhmmer` novelty/Pfam retrieval, and `pyopal` SIMD diversity).

## Data Preparation (Swiss-Prot)

Build homology-free (30% MMseqs2 identity + post-split leakage audit) `train.parquet`, `val.parquet`, `test.parquet`, and `metadata.json` splits from UniProtKB/Swiss-Prot:

```bash
uv run python data/prepare_swissprot.py --output-dir data --threads 8
```

See [data/README.md](data/README.md) for MMseqs2 installation, Parquet schema details, and offline/cached TSV options.

## CLI Reference

Run `--help` on any command (`tinyprot-train`, `tinyprot-eval`, `tinyprot-sample`) for all nested `tyro` configuration flags.

### Train (`tinyprot-train`)

```bash
uv run tinyprot-train \
  --output-dir runs/base \
  --data.train-path data/train.parquet \
  --data.val-path data/val.parquet \
  --data.test-path data/test.parquet \
  --data.metadata-path data/metadata.json
```

Writes `config.json`, `metrics.jsonl`, TensorBoard events, and atomic MessagePack checkpoints (`checkpoints/latest.msgpack`, `checkpoints/best.msgpack`). Re-running against an existing run directory resumes automatically from `latest.msgpack`.

### Evaluate (`tinyprot-eval`)

```bash
# Full Tier 3 evaluation on TEST (attribution, multi-fraction spans, pyhmmer, pyopal)
uv run tinyprot-eval \
  --checkpoint-dir runs/base \
  --split TEST \
  --checkpoint-name BEST

# Fast Tier 2 validation check without pyhmmer retrieval or pyopal diversity
uv run tinyprot-eval \
  --checkpoint-dir runs/base \
  --split VAL \
  --fast
```

### Sample (`tinyprot-sample`)

```bash
# Internal inpainting & bidirectional outpainting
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

# Property- and Pfam-conditioned generation with CFG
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

## Cloud Training (Vertex AI)

For GPU training and evaluation on Google Cloud Vertex AI (lean `python:3.12-slim` + `jax[cuda12]` Docker image, single-region `us-central1` co-location, Spot auto-resume, and hard timeout/cost guardrails), see [`deploy/README.md`](deploy/README.md).

## Documentation

Build or serve the MkDocs Material + `mkdocstrings` site locally:

```bash
uv sync --extra docs
uv run mkdocs serve
uv run mkdocs build --strict
```

Package and directory guides:

| Path | Contents |
| :--- | :--- |
| [`src/tinyprot/README.md`](src/tinyprot/README.md) | Top-level config, jaxtyping, and CLI runner |
| [`src/tinyprot/data/README.md`](src/tinyprot/data/README.md) | Vocabulary, physicochemical properties, prompt DSL, and bucketed batching |
| [`src/tinyprot/model/README.md`](src/tinyprot/model/README.md) | `ProteinFeaturizer`, `DiT1DTrunk`, `ProteinDiffusionHead`, and `ProteinDenoiser` |
| [`src/tinyprot/diffusion/README.md`](src/tinyprot/diffusion/README.md) | Schedules, masking, NELBO loss, reverse samplers, metrics, and retrieval |
| [`src/tinyprot/training/README.md`](src/tinyprot/training/README.md) | Atomic checkpointing, `selection.py` (`selection_score`), EMA training loop, and Tier 2/3 evaluation |
| [`data/README.md`](data/README.md) | Swiss-Prot preparation, MMseqs2 clustering, leakage audit, and Parquet schema |
| [`deploy/README.md`](deploy/README.md) | Vertex AI Spot GPU training, Cloud Build image, and cost guardrails |

## Development

Common workflows via the root [`Makefile`](Makefile) (run `make help` to list all targets):

```bash
make sync         # uv sync --extra eval --extra data --extra docs + pre-commit install
make format       # ruff check --fix + ruff format
make lint         # ruff check + ruff format --check + ty check
make pre-commit   # pre-commit run --all-files
make test         # pytest
make docs         # mkdocs build --strict
make check        # pre-commit + test + docs
```
