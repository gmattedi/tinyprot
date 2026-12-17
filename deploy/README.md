# Cloud Training on Vertex AI (`deploy/`)

Lean, cost-guarded workflow for building a `linux/amd64` GPU container via Cloud Build and running `tinyprot` training and Tier 3 evaluation on **Vertex AI Custom Jobs** (auto-terminating Spot GPUs co-located in `us-central1`).

All deploy CLIs are typed Python scripts powered by `tyro` (run `--help` on any script for full options).

## Cost Guardrails Built In

- **Single-region co-location (`us-central1`):** GCS bucket, Artifact Registry, and Vertex AI workers all live in `us-central1` for **$0.00** intra-region egress.
- **Lean image (~3.5–4 GB):** `python:3.12-slim` + `uv` + `jax[cuda12]` wheels (no 15+ GB CUDA-devel base image) with a strict `.dockerignore` (< 1 MB Cloud Build upload).
- **Automatic cleanup policies:** Artifact Registry keeps only the 3 most recent versions and purges older tagged and untagged images after 1 day; GCS aborts incomplete multipart uploads after 1 day and purges `tmp/` after 7 days; the Cloud Build bucket purges tarballs after 7 days.
- **Spot + atomic auto-resume + persistent XLA cache:** Defaults to `scheduling.strategy: SPOT` (~65–70% cheaper than On-Demand) with a hard `scheduling.timeout`. `deploy/entrypoint.py` stages the ~95 MB dataset once into `/tmp/tinyprot_data` and automatically detects the latest `checkpoints/latest.msgpack` under `TINYPROT_AUTO_RESUME_ROOT` on Spot restart. `JAX_COMPILATION_CACHE_DIR` points to `/gcs/<bucket>/tmp/jax_cache` (inside the 7-day auto-expiring `tmp/` prefix) so Spot restarts skip XLA recompilation.
- **Fail-fast GPU guard:** Every Vertex AI job sets `TINYPROT_REQUIRE_GPU=1`, so `deploy/entrypoint.py` checks `jax.default_backend() == "gpu"` at startup and exits non-zero immediately if CUDA fails to initialize rather than burning GPU VM billing on CPU fallback.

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

> **Note:** `deploy/setup_gcp.py` and `deploy/submit_vertex.py` read `GCP_PROJECT` and `GCS_BUCKET` from the environment, but default `--region` to `us-central1` rather than reading `GCP_REGION` — always pass `--region "${GCP_REGION}"` explicitly if you override the default region.

This idempotently enables APIs (`aiplatform`, `artifactregistry`, `cloudbuild`, `storage`), creates the `us-central1` Standard GCS bucket + lifecycle rules, creates the `tinyprot` Artifact Registry repo + 3-version cleanup policy, and attaches a 7-day lifecycle rule to `gs://${GCP_PROJECT}_cloudbuild`.

## 2. Upload Dataset Splits (~95 MB)

Upload the prepared Swiss-Prot splits from `data/` to your single-region bucket:

```bash
gcloud storage cp \
  data/train.parquet \
  data/val.parquet \
  data/test.parquet \
  data/metadata.json \
  "gs://${GCS_BUCKET}/tinyprot/data/"
```

## 3. Build `linux/amd64` GPU Image via Cloud Build

Build remotely on Cloud Build's default `e2-medium` machine (covered by the 2,500 free build-minutes/month tier) so ARM hosts (e.g. Raspberry Pi / Apple Silicon) never cross-compile locally:

```bash
gcloud builds submit \
  --project="${GCP_PROJECT}" \
  --region="${GCP_REGION}" \
  --gcs-source-staging-dir="gs://${GCS_BUCKET}/tmp/cloudbuild-source" \
  --tag="${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT}/tinyprot/train:latest" \
  .
```

> **Tip:** Passing `--gcs-source-staging-dir="gs://${GCS_BUCKET}/tmp/cloudbuild-source"` stages Cloud Build source tarballs inside your single-region bucket (covered by its 7-day `tmp/` lifecycle deletion rule) so builds never create a stray multi-region `gs://${GCP_PROJECT}_cloudbuild` bucket.

## 4. Smoke Test First (< $0.25)

Always verify CUDA/cuDNN, `/tmp/tinyprot_data` staging, production `batch_size=256` VRAM headroom across bucket 512, throughput, and GCS checkpointing with a short 30-step smoke job before launching a multi-hour run:

```bash
# Preview generated Vertex AI config.yaml and cost ceiling without submitting
uv run python deploy/submit_vertex.py --mode smoke --region "${GCP_REGION}" --dry-run

# Submit 30-step Spot A100 smoke test (batch_size=256, hard timeout: 1800s; typical runtime: 5-8 min, < $0.25)
uv run python deploy/submit_vertex.py --mode smoke --region "${GCP_REGION}"
```

## 5. Full Spot A100 Training (~$3.50–$4.00)

Launch the full 35k-step `tinyprot-base` run (`batch_size=256`, `eval_every=2500`, `checkpoint_every=2500`, `timeout_s=21600`):

```bash
uv run python deploy/submit_vertex.py --mode train --run-name tinyprot-base --region "${GCP_REGION}" --dry-run
uv run python deploy/submit_vertex.py --mode train --run-name tinyprot-base --region "${GCP_REGION}"
```

GPU and strategy options:

| Preset (`--gpu`) | Machine Type | vCPUs | Accelerator | Approx. Spot | Approx. On-Demand |
| :--- | :--- | ---: | :--- | ---: | ---: |
| `t4` | `n1-standard-4` | 4 | 1× NVIDIA T4 16 GB | ~$0.18/hr | ~$0.55/hr |
| `l4` | `g2-standard-8` | 8 | 1× NVIDIA L4 24 GB | ~$0.35/hr | ~$1.05/hr |
| `a100` *(default)* | `a2-highgpu-1g` | 12 | 1× NVIDIA A100 40 GB | ~$1.20/hr | ~$3.70/hr |
| `h100` | `a3-highgpu-1g` | 26 | 1× NVIDIA H100 80 GB | ~$3.50/hr | ~$11.00/hr |

Pass extra `tinyprot-train` or `tinyprot-eval` flags after `--` (e.g., `-- --seed 42`). If Spot capacity is unavailable, switch to `--strategy ON_DEMAND`.

## 6. Post-Training Tier 3 Evaluation (~$0.30)

Run full `tinyprot-eval` (conditioning attribution, `pyhmmer` novelty/Pfam retrieval, `pyopal` diversity) on the saved `BEST` checkpoint (`--retrieval-cpus` automatically matches the selected GPU preset's vCPUs; typical runtime ~15 min on Spot A100):

```bash
uv run python deploy/submit_vertex.py --mode eval --run-name tinyprot-base --region "${GCP_REGION}" --dry-run
uv run python deploy/submit_vertex.py --mode eval --run-name tinyprot-base --region "${GCP_REGION}"
```

## 7. Monitor & Pull Artifacts

Stream logs and check active jobs:

```bash
gcloud ai custom-jobs list --region="${GCP_REGION}" --project="${GCP_PROJECT}"
gcloud ai custom-jobs stream-logs <JOB_ID> --region="${GCP_REGION}" --project="${GCP_PROJECT}"
```

Download `best.msgpack`, `config.json`, `metrics.jsonl`, and `test_metrics.json` locally for sampling and inspection (note: recursive `cp -r` also pulls `checkpoints/latest.msgpack`; full training checkpoints are ~633 MB each before lean inference export):

```bash
gcloud storage cp -r \
  "gs://${GCS_BUCKET}/tinyprot/runs/tinyprot-base/" \
  runs/tinyprot-base/
```

## 8. Post-Run Cost Hygiene

Verify no jobs remain running and delete failed or smoke-test run directories from GCS:

```bash
gcloud ai custom-jobs list \
  --region="${GCP_REGION}" \
  --project="${GCP_PROJECT}" \
  --filter="state=JOB_STATE_RUNNING OR state=JOB_STATE_PENDING"

# Remove smoke-test artifacts once verified
gcloud storage rm -r "gs://${GCS_BUCKET}/tinyprot/runs/smoke-test/"
```
