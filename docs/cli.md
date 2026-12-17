# CLI & Evaluation Reference

`tinyprot` exposes three `tyro`-powered CLIs defined in [`tinyprot.runner`](api/runner.md): `tinyprot-train`, `tinyprot-eval`, and `tinyprot-sample`. Pass `--help` to any command to inspect all nested Pydantic configuration flags.

## CLI Workflows

### Training (`tinyprot-train`)

```bash
uv run tinyprot-train \
  --output-dir runs/base \
  --data.train-path data/train.parquet \
  --data.val-path data/val.parquet \
  --data.test-path data/test.parquet \
  --data.metadata-path data/metadata.json \
  --batch-size 256 \
  --num-steps 35000 \
  --train.learning-rate 3e-4 \
  --train.ema-decay 0.999
```

Key behaviors:

- Creates a timestamped run directory `<output-dir>/YYYYMMDD_HHMMSS/` (unless resuming an existing run directory directly via `--output-dir <run_dir>` with `--resume`).
- Uses EMA warmup `min(ema_decay, (1 + step) / (10 + step))` so early validation checkpoints are not dragged toward random initialization.
- Persists `config.json`, `metrics.jsonl`, TensorBoard event files, and atomic MessagePack checkpoints (`checkpoints/latest.msgpack` and `checkpoints/best.msgpack` tracked by the unified validation [`selection_score`](api/training.md#tinyprot.training.selection.compute_selection_score)).
- Saves `checkpoints/latest.msgpack` cleanly on `KeyboardInterrupt`.

### Evaluation (`tinyprot-eval`)

Full Tier 3 evaluation on the held-out `TEST` split using the best EMA checkpoint:

```bash
uv run tinyprot-eval \
  --checkpoint-dir runs/base \
  --split TEST \
  --checkpoint-name BEST \
  --retrieval-cpus 12
```

Default Tier 3 `TEST` evaluation uses `num_t_draws=8`, `num_uncond_samples=512`, `num_cond_samples=512`, `family_samples_per_family=2`, `num_inpaint_samples=128`, `num_within_cond_targets=32`, and `within_cond_k=16` (the local CLI defaults to `retrieval_cpus=1`; setting `--retrieval-cpus` to match machine vCPUs completes in ~15–16 min on a Spot A100).

Fast Tier 2 validation pass (skips `pyhmmer` retrieval and `pyopal` diversity):

```bash
uv run tinyprot-eval \
  --checkpoint-dir runs/base \
  --split VAL \
  --fast
```

Passing a parent experiment directory (e.g., `runs/base`) automatically resolves the latest timestamped run containing `checkpoints/`. Metrics are printed as a Rich table and saved as JSON (`test_metrics.json` for full `TEST` runs, or `<split>_metrics[_fast].json`).

### Sampling (`tinyprot-sample`)

Sampling only requires the core dependencies (`uv sync --no-dev` on CPU, or `uv sync --no-dev --extra cuda12` on NVIDIA GPUs — no `gcloud`, `pyhmmer`, or dataset download needed). Both `tinyprot-sample` and `tinyprot-eval` restore weights via [`load_variables_checkpoint`](api/training.md#tinyprot.training.checkpoint.load_variables_checkpoint), seamlessly loading either full `TrainState` training checkpoints or lean inference-only checkpoints exported with [`export_inference_checkpoint`](api/training.md#tinyprot.training.checkpoint.export_inference_checkpoint) without allocating optimizer state. When sampling from a self-contained release bundle (e.g., `runs/base-35k-v2`), `metadata.json` is automatically discovered from `<checkpoint-dir>/metadata.json` — no `--metadata-path` flag or local `data/` directory is required.

De novo sampling:

```bash
uv run tinyprot-sample \
  --checkpoint-dir runs/base \
  --length 150 \
  --num-samples 8 \
  --sampling.sampler ANCESTRAL \
  --sampling.num-steps 64 \
  --sampling.temperature 1.0 \
  --output-fasta outputs/de_novo.fasta
```

Inpainting, outpainting, and motif scaffolding:

```bash
uv run tinyprot-sample \
  --checkpoint-dir runs/base \
  --prompt "MKTLLV[30]GKLPA" \
  --num-samples 4 \
  --output-fasta outputs/inpaint.fasta

uv run tinyprot-sample \
  --checkpoint-dir runs/base \
  --prompt "[25]HE__H[40]E[20]" \
  --num-samples 4 \
  --output-fasta outputs/motif.fasta
```

Property- and family-conditioned generation with CFG:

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

Every FASTA header records the prompt label, realized length, seed, realized physicochemical properties (`gravy`, `charge`, `pI`, `arom`, `charged`), and any requested taxonomy/Pfam targets.

## 3-Tier Evaluation Suite

### Tier 1 — Training Step Scalars (`log_every`)

Window-averaged on device across each `log_every` interval and logged to TensorBoard (`train/*`) and `metrics.jsonl` by [`train_loop`](api/training.md#tinyprot.training.train.train_loop):

- `loss_total`, `loss_mdlm`, `loss_active_region`, `loss_z` — window-mean overall, pure-MDLM, and structured active-region continuous-time NELBO plus mean masked-position logit z-loss.
- `grad_norm`, `grad_norm_max`, `grad_clip_frac`, `lr` — window-mean and peak pre-clipping global L2 gradient norm, fraction of clipped steps, and active learning rate.
- `real_aa_per_sec`, `pad_frac` — non-padding amino-acid throughput (excluding eval/checkpoint pauses) and padding overhead across static buckets.

### Tier 2 — Periodic EMA Validation (`eval_every` / `tinyprot-eval --fast`)

Computed on `ema_params` by [`evaluate_validation`](api/training.md#tinyprot.training.eval.evaluate_validation) and summarized by [`compute_selection_score`](api/training.md#tinyprot.training.selection.compute_selection_score) into `selection_score` for online `best.msgpack` selection:

- **Exact Unclipped NELBO & Perplexity:** `nll_cond`, `ppl_cond`, `nll_uncond`, `ppl_uncond`, and `delta_nll_cond = nll_uncond - nll_cond`.
- **Fixed-$t$ Masked Recovery:** `acc_t15`, `acc_t50`, `acc_t85` at $t \in \{0.15, 0.50, 0.85\}$.
- **Deterministic 25% Span Evaluation:** `inpaint_{nll,acc}`, `outpaint_n_{nll,acc,init_M_acc}`, and `outpaint_c_{nll,acc}`.
- **Generation Health & Property Fidelity (`gen/*`, `gen_cond/*`):**
  - Composition: `aa_jsd_1mer`, `aa_jsd_2mer` (base-2 Jensen-Shannon divergence vs. reference).
  - Biophysical sanity: `init_M_rate`, `homopolymer_rate` (runs $\ge 4$), `low_complexity_rate` (12-AA window entropy $< 2.0$ bits).
  - Marginal property match: 1D Wasserstein distances `w1_<prop>` across the 5 sequence-computable properties.
  - Conditioning fidelity: `r2_<prop>`, `pearson_<prop>`, `mae_<prop>`, and `r2_mean`.
  - Fast diversity & repeat collapse: `unique_frac`, `pw_3mer_jaccard_mean`, `pw_3mer_jaccard_p05`, `distinct_3mer_ratio`.

### Tier 3 — Full Post-Training Test Evaluation (`tinyprot-eval`)

Computed by [`evaluate_test`](api/training.md#tinyprot.training.eval.evaluate_test) on the held-out `test` split — extends Tier 2 while replacing unsuffixed `nll_cond`/`ppl_cond` with paired ablations (`*_full_cond`, `*_physchem_only`, `*_family_only`) and replacing the single 25% span eval with `{15%, 30%, 50%}` suffixed spans:

- **Conditioning Attribution:** Paired exact NELBO and perplexity across 4 ablations (`uncond`, `physchem_only`, `family_only`, `full_cond`) with `delta_nll_physchem`, `delta_nll_family`, and `delta_nll_full_cond`.
- **Multi-Fraction Spans:** Deterministic `inpaint`, `outpaint_n`, and `outpaint_c` likelihoods and accuracies across `{15%, 30%, 50%}` span fractions.
- **Inpainting/Outpainting Sampling (`inpaint_sample/*`):** Generates 30% span completions and measures `clamp_integrity` (must be `1.0`), `span_recovery_id`, `junction_2mer_jsd` across splice seams, and `family_retention_acc` (via `pyhmmer`). Note that `junction_2mer_jsd` has a high finite-sample floor at `N=128` (`128–256` seams across 400 dipeptides: `256` for internal inpaint, `128` for N-/C-outpaint): unedited real Swiss-Prot at the same sample size scores `~0.419`, so values around `~0.409` match real splice-seam statistics.
- **`pyhmmer` Novelty & Pfam Retrieval (`novelty_uncond/*`, `novelty_cond/*`, `novelty/*`, `retrieval/*`):**
  - Pre-digitizes the training reference database once (`digitize_reference_database`) and reuses the `DigitalSequenceBlock` across all Tier 3 `phmmer` searches (`E < 1e-3`, identity normalized by $\min(L_q, L_t)$), reporting unconditional (`novelty_uncond/*`), conditioned (`novelty_cond/*`), and combined (`novelty/*`) novelty via `phmmer_novelty_by_group`, plus stage-level wall-clock progress logs.
  - Novelty/memorization: `exact_match_rate`, `median_nn_id`, `p95_nn_id`, `max_nn_id`, `frac_nn_id_gt_50`, `frac_nn_id_gt_80`, `hit_rate_e1e3`.
  - Conditioned retrieval (matching against multi-domain `all_pfam_ids`): `family_top1_acc`, `family_top5_acc`, `novel_family_top1_acc` ($<50\%$ train identity), `novel_family_top1_acc_40` ($<40\%$ train identity), and `superkingdom_top1_acc`.
- **`pyopal` SIMD Diversity (`diversity/*`):**
  - BLOSUM62 Smith-Waterman pairwise identity (gap open `11`, gap extend `1`, normalized by $\min(L_a, L_b)$): `global_pw_id_mean`, `global_pw_id_p95`, `effective_50id_cluster_ratio` (CD-HIT-style greedy 50%-id clustering).
  - Within-condition diversity: `within_cond_pw_id_mean` across $K$ repeated de novo draws per conditioning target, and `within_inpaint_pos_entropy` (mean base-2 Shannon entropy across active residues of repeated inpaint completions).
