# Cloud Training on Vertex AI (`deploy/`)

Workflow for building a `linux/amd64` GPU container via Cloud Build and running `tinyprot` training and full test evaluation on **Vertex AI Custom Jobs** (Spot or On-Demand GPUs co-located in a single region).

All deploy CLIs are typed Python scripts powered by `tyro` (run `--help` on any script for full options).

## Design Highlights

- **Single-region co-location:** GCS bucket, Artifact Registry, and Vertex AI workers live in the same region (default `us-central1`).
- **Lean container image:** `python:3.12-slim` + `uv` + `jax[cuda12]` wheels with a strict `.dockerignore`.
- **Automatic cleanup policies:** Artifact Registry retains the 3 most recent versions and purges older tagged/untagged images after 1 day; GCS aborts incomplete multipart uploads after 1 day and expires `tmp/` after 7 days.
- **Spot auto-resume & persistent XLA cache:** Defaults to `scheduling.strategy: SPOT` with a hard `scheduling.timeout`. `deploy/entrypoint.py` stages the dataset once into `/tmp/tinyprot_data`, auto-resumes from the latest `checkpoints/latest.msgpack` under `TINYPROT_AUTO_RESUME_ROOT` after Spot preemption, and caches compiled XLA artifacts in `/gcs/<bucket>/tmp/jax_cache`.
- **Fail-fast GPU check:** Every Vertex AI job sets `TINYPROT_REQUIRE_GPU=1`, so `deploy/entrypoint.py` verifies `jax.default_backend() == "gpu"` at startup and exits non-zero if CUDA fails to initialize.

---

## 1. One-Time GCP Bootstrap

Set your project and run `deploy/setup_gcp.py` (preview first with `--dry-run`):

```bash
export GCP_PROJECT="your-gcp-project-id"
export GCP_REGION="us-central1"
export GCS_BUCKET="${GCP_PROJECT}-tinyprot"

uv run python deploy/setup_gcp.py --region "${GCP_REGION}" --dry-run
uv run python deploy/setup_gcp.py --region "${GCP_REGION}"
```

> **Note:** Pass `--region` explicitly if not using `us-central1` (the scripts read `GCP_PROJECT` and `GCS_BUCKET` from the environment, not `GCP_REGION`).

This idempotently enables required APIs (`aiplatform`, `artifactregistry`, `cloudbuild`, `storage`), creates the regional GCS bucket with lifecycle rules, creates the `tinyprot` Artifact Registry repository with cleanup policies, and attaches a 7-day lifecycle rule to `gs://${GCP_PROJECT}_cloudbuild` if it already exists.

## 2. Upload Dataset Splits

Upload the prepared Swiss-Prot splits from `data/` to your bucket:

```bash
gcloud storage cp \
  data/train.parquet \
  data/val.parquet \
  data/test.parquet \
  data/metadata.json \
  "gs://${GCS_BUCKET}/tinyprot/data/"
```

## 3. Build `linux/amd64` GPU Image via Cloud Build

Build remotely on Cloud Build so ARM hosts (e.g., Apple Silicon) do not need local `x86_64` cross-compilation:

```bash
gcloud builds submit \
  --project="${GCP_PROJECT}" \
  --region="${GCP_REGION}" \
  --gcs-source-staging-dir="gs://${GCS_BUCKET}/tmp/cloudbuild-source" \
  --tag="${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT}/tinyprot/train:latest" \
  .
```

Staging build sources under `gs://${GCS_BUCKET}/tmp/cloudbuild-source` keeps tarballs inside your regional bucket's 7-day `tmp/` expiry prefix instead of creating a separate multi-region Cloud Build bucket.

## 4. Smoke Test

Verify CUDA/cuDNN, dataset staging, VRAM headroom at full batch size (`256`, max sequence length `512`), throughput, and GCS checkpointing with a short 30-step smoke job (writes to `runs/smoke-test/` by default):

```bash
# Preview generated Vertex AI config.yaml without submitting
uv run python deploy/submit_vertex.py --mode smoke --region "${GCP_REGION}" --dry-run

# Submit 30-step Spot A100 smoke test (hard timeout: 1800s; typical runtime: 5–8 min)
uv run python deploy/submit_vertex.py --mode smoke --region "${GCP_REGION}"
```

## 5. Full GPU Training

Launch a training run with `--preset swissprot` (default, 35k steps, `max_seq_len=512`) or `--preset pfam256` (Pfam-256 domain preset: `tinyprot/data_v04`, 80k steps, `buckets=(128, 256)`, `num_superkingdoms=0`, no remat, tuned regularization & LR):

```bash
# Default Swiss-Prot preset (35k steps; ~3–3.5h on Spot A100)
uv run python deploy/submit_vertex.py --mode train --run-name tinyprot-base --region "${GCP_REGION}" --dry-run
uv run python deploy/submit_vertex.py --mode train --run-name tinyprot-base --region "${GCP_REGION}"

# Pfam-256 domain preset (v0.4 defaults; works with --mode smoke, train, or eval)
uv run python deploy/submit_vertex.py --preset pfam256 --mode train --run-name tinyprot-pfam256 --region "${GCP_REGION}" --dry-run
uv run python deploy/submit_vertex.py --preset pfam256 --mode train --run-name tinyprot-pfam256 --region "${GCP_REGION}"
```

Dataset presets:

| Preset (`--preset`) | Default Data Prefix | Training Profile | Eval Profile |
| :--- | :--- | :--- | :--- |
| `swissprot` *(default)* | `tinyprot/data` | 35k steps, eval/ckpt every 2.5k, full `RunConfig` defaults | Default `EvalConfig` |
| `pfam256` | `tinyprot/data_v04` | 80k steps, eval/ckpt every 5k, `buckets=128 256`, `50–254` aa, `num_superkingdoms=0`, `--no-remat`, `lr=4e-4` (`warmup=2000`, `min_lr=2e-5`, `wd=0.03`) | `buckets=128 256`, `50–254` aa, `MAXPROB_CONF`, `temperature=0.80` |

GPU presets:

| Preset (`--gpu`) | Machine Type | vCPUs | Accelerator |
| :--- | :--- | ---: | :--- |
| `t4` | `n1-standard-4` | 4 | 1× NVIDIA T4 16 GB |
| `l4` | `g2-standard-8` | 8 | 1× NVIDIA L4 24 GB |
| `a100` *(default)* | `a2-highgpu-1g` | 12 | 1× NVIDIA A100 40 GB |
| `h100` | `a3-highgpu-1g` | 26 | 1× NVIDIA H100 80 GB |

Pass extra `tinyprot-train` or `tinyprot-eval` flags after `--` (e.g., `-- --seed 42`). If Spot capacity is unavailable, switch to `--strategy ON_DEMAND`.

## 6. Post-Training Evaluation

Run full `tinyprot-eval` (conditioning attribution, `pyhmmer` novelty/Pfam retrieval, and `pyopal` diversity) on the saved `BEST` checkpoint (`--retrieval-cpus` automatically matches the selected GPU preset's vCPUs; typical runtime ~15 min on A100):

```bash
uv run python deploy/submit_vertex.py --mode eval --run-name tinyprot-base --region "${GCP_REGION}" --dry-run
uv run python deploy/submit_vertex.py --mode eval --run-name tinyprot-base --region "${GCP_REGION}"
```

## 7. Monitor & Pull Artifacts

Stream logs and list jobs:

```bash
gcloud ai custom-jobs list --region="${GCP_REGION}" --project="${GCP_PROJECT}"
gcloud ai custom-jobs stream-logs <JOB_ID> --region="${GCP_REGION}" --project="${GCP_PROJECT}"
```

Download checkpoints, config, logs, and `test_metrics.json` locally for sampling and inspection:

```bash
gcloud storage cp -r \
  "gs://${GCS_BUCKET}/tinyprot/runs/tinyprot-base/" \
  runs/tinyprot-base/
```

## 8. Cleanup

Verify no jobs remain running and remove temporary or smoke-test run directories from GCS:

```bash
gcloud ai custom-jobs list \
  --region="${GCP_REGION}" \
  --project="${GCP_PROJECT}" \
  --filter="state=JOB_STATE_RUNNING OR state=JOB_STATE_PENDING"

gcloud storage rm -r "gs://${GCS_BUCKET}/tinyprot/runs/smoke-test/"
```
