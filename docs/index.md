# tinyprot

`tinyprot` is a compact, hackable JAX/Flax **discrete diffusion model for protein sequence generation**.

It combines continuous-time absorbing-state **MDLM (SUBS)** training (`cosine` default schedule), a domain-agnostic **1D Diffusion Transformer** (`DiT1DTrunk`) with AdaLN-Single, RoPE, dropout, and DropPath, **Ancestral MDLM**, **Confidence-Guided ReMDM**, **ReMDM-cap**, and **Max-Probability Confidence (`MAXPROB_CONF`)** sampling with log-probability classifier-free guidance (CFG), and a unified prompt DSL for de novo design, inpainting, outpainting, and motif scaffolding.

![tinyprot capabilities](assets/capabilities.svg)

## Architecture Overview

```mermaid
flowchart LR
    T["Noised Tokens (B, L)<br/>24-token vocab"] --> F
    C["Time t + 6 Cont Props & Masks<br/>+ Superkingdom & Pfam"] --> F
    F["ProteinFeaturizer<br/>(token embed + time/cont MLPs + cat embeds)"] -->|"x (B, L, D), c (B, D)"| K
    K["DiT1DTrunk<br/>(AdaLN-Single, QK-RMSNorm, RoPE, SwiGLU)"] -->|"h (B, L, D)"| H
    F -->|"c (B, D)"| H
    H["ProteinDiffusionHead<br/>(Final Output Head: AdaLN-Zero + RMSNorm + float32 Linear)"] --> L["20-AA SUBS Logits<br/>(B, L, 20)"]
```

## Pretrained Model (`base-v0.2.0`)

Try `tinyprot` on CPU or GPU using the self-contained [`v0.2.0`](https://github.com/gmattedi/tinyprot/releases/tag/v0.2.0) GitHub Release bundle (~`147 MB`: lean EMA weights + `config.json` + `metadata.json` + `test_metrics.json`; inference only needs `uv sync --no-dev`, or `uv sync --no-dev --extra cuda12` on NVIDIA GPUs):

```bash
uv sync --no-dev
mkdir -p runs
curl -fL https://github.com/gmattedi/tinyprot/releases/download/v0.2.0/tinyprot-base-v0.2.0.tar.gz \
  | tar -xz -C runs

# Generate Ubiquitin-fold domains (metadata.json is auto-discovered)
uv run --no-dev tinyprot-sample \
  --checkpoint-dir runs/base-v0.2.0 \
  --fold-family PF00240 \
  --length 72 \
  --num-samples 4 \
  --sampling.sampler MAXPROB_CONF \
  --sampling.temperature 0.80 \
  --output-fasta outputs/ubiquitin.fasta
```

Headline held-out `TEST` benchmarks (41.45M params, 80k steps on 256 soluble Pfam 39.0 globular domains; see [`README.md`](https://github.com/gmattedi/tinyprot#pretrained-models)): `PPL = 10.06` full cond (`13.38` uncond), physicochemical steering `R²_mean = 0.994`, ESMFold foldability (`pLDDT >= 70` & `pTM >= 0.50`) `84.4%` Pfam-conditioned (`100%` TM-align `>= 0.50`, `TM_max = 0.841`, `98.4%` Pfam Top-1 vs. `1.6%` / `0.538` for Pfam profile HMMs), `71.9%` unconditioned (`T=0.65`), `68.8%` long domains (`140–240` aa), and `0%` exact train matches.

## Quickstart (Train from Scratch)

### 1. Install Dependencies

```bash
make sync
# or directly with uv:
uv sync --extra eval --extra data --extra docs
uv run pre-commit install
```

On NVIDIA CUDA 12 GPUs, include `--extra cuda12`.

### 2. Prepare Swiss-Prot Splits

```bash
uv run python data/prepare_swissprot.py --output-dir data --threads 8
```

### 3. Train, Evaluate, and Sample

```bash
# Train with periodic Tier 2 EMA validation
uv run tinyprot-train \
  --output-dir runs/base \
  --data.train-path data/train.parquet \
  --data.val-path data/val.parquet \
  --data.test-path data/test.parquet \
  --data.metadata-path data/metadata.json

# Full Tier 3 test evaluation (attribution, spans, pyhmmer, pyopal)
uv run tinyprot-eval \
  --checkpoint-dir runs/base \
  --split TEST \
  --checkpoint-name BEST

# Conditioned generation & inpainting
uv run tinyprot-sample \
  --checkpoint-dir runs/base \
  --prompt "MKTLLV[30]GKLPA" \
  --superkingdom Bacteria \
  --gravy -0.4 \
  --sampling.cfg-scale 1.5 \
  --output-fasta outputs/inpaint.fasta
```

## Where to Go Next

- **Guide:**
  - [Architecture & Diffusion Formulation](architecture.md) — continuous-time MDLM (SUBS), Ancestral MDLM / ReMDM / ReMDM-cap, log-prob CFG, 80/20 masking, and `Featurizer -> Trunk -> Head`.
  - [Data & Conditioning](data.md) — homology-free Swiss-Prot pipeline, 30%-id MMseqs2 clustering, MMseqs2 / `pyhmmer` leakage audit, conditioning signals, static buckets, and prompt DSL.
  - [CLI & Evaluation](cli.md) — `tinyprot-train`, `tinyprot-eval`, `tinyprot-sample` workflows and the 3-tier evaluation suite.
  - [Cloud Training (Vertex AI)](https://github.com/gmattedi/tinyprot/blob/main/deploy/README.md) — single-region Spot GPU training, Cloud Build image, and built-in cost guardrails.
- **API Reference:**
  - [Config & Jaxtyping](api/config.md) · [Data](api/data.md) · [Model](api/model.md) · [Diffusion](api/diffusion.md) · [Training](api/training.md) · [Runner](api/runner.md)
