# tinyprot

`tinyprot` is a compact, hackable JAX/Flax **discrete diffusion model for protein sequence generation**.

It combines continuous-time absorbing-state **MDLM (SUBS)** training (`cosine` default schedule), a domain-agnostic **1D Diffusion Transformer** (`DiT1DTrunk`) with AdaLN-Single, RoPE, dropout, and DropPath, **Ancestral MDLM** (default), **Confidence-Guided ReMDM**, and **ReMDM-cap** sampling with log-probability classifier-free guidance (CFG), and a unified prompt DSL for de novo design, inpainting, outpainting, and motif scaffolding.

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

## Pretrained Model (`base-35k-v2`)

Try `tinyprot` on CPU or GPU in under a minute using the self-contained [`v0.1.0`](https://github.com/gmattedi/tinyprot/releases/tag/v0.1.0) GitHub Release bundle (~`150 MB`: lean EMA weights + `config.json` + `metadata.json` + `test_metrics.json`; inference only needs `uv sync --no-dev`, or `uv sync --no-dev --extra cuda12` on NVIDIA GPUs):

```bash
uv sync --no-dev
mkdir -p runs
curl -fL https://github.com/gmattedi/tinyprot/releases/download/v0.1.0/tinyprot-base-35k-v2.tar.gz \
  | tar -xz -C runs

# metadata.json is auto-discovered from runs/base-35k-v2/metadata.json
uv run --no-dev tinyprot-sample \
  --checkpoint-dir runs/base-35k-v2 \
  --prompt "[25]HE__H[25]" \
  --num-samples 4 \
  --seed 3 \
  --output-fasta outputs/scaffold.fasta
```

Headline held-out `TEST` benchmarks (41.45M params, 35k steps, ~$3.85 on 1× Spot A100; see summary table and limitations in [`README.md`](https://github.com/gmattedi/tinyprot#pretrained-model-base-35k-v2)): `PPL = 15.13` full cond (`16.20` uncond), physicochemical steering `R²_mean = 0.9906`, `aa_jsd_2mer = 0.00098 (cond) / 0.00253 (uncond)`, `effective_50id = 1.000`, `clamp_integrity = 100%`, and `65.2%` Pfam precision among significant `phmmer` hits (`2.93%` Top-1 recall, `0.0%` exact train matches).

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
