# Cloud Training on Vertex AI

Workflow for building a `linux/amd64` GPU container via Cloud Build and running `tinyprot` smoke tests, training, and evaluation on Vertex AI Custom Jobs (Spot or On-Demand GPUs co-located in a single region). All deploy scripts are typed `tyro` CLIs—pass `--help` for full options or `--dry-run` to preview commands and job specs before executing.

## Highlights

- **Single-region co-location:** GCS bucket, Artifact Registry, and Vertex AI workers share one region (default `us-central1`).
- **Retention & lifecycle policies:** Artifact Registry retains the 3 latest images and expires older versions after 1 day; GCS aborts incomplete uploads after 1 day and expires temporary files after 7 days.
- **Spot resilience:** Jobs default to Spot scheduling with a hard timeout, local dataset staging, automatic resume from the latest checkpoint after preemption, persistent XLA compilation caching, and a startup GPU verification check.

## 1. One-Time GCP Bootstrap

Enable required APIs (`aiplatform`, `artifactregistry`, `cloudbuild`, `storage`) and create the regional bucket and Artifact Registry repository:

```bash
export GCP_PROJECT="your-gcp-project-id"
export GCP_REGION="us-central1"
export GCS_BUCKET="${GCP_PROJECT}-tinyprot"

uv run python deploy/setup_gcp.py --region "${GCP_REGION}"
```

Pass `--region` explicitly if not using `us-central1` (the deploy scripts read `GCP_PROJECT` and `GCS_BUCKET` from the environment).

## 2. Upload Dataset Splits

Upload prepared splits to the prefix expected by your chosen preset (`tinyprot/data` for `swissprot`, or pass `--data-prefix` to match any custom prefix):

```bash
gcloud storage cp \
  data/train.parquet data/val.parquet data/test.parquet data/metadata.json \
  "gs://${GCS_BUCKET}/tinyprot/data/"
```

## 3. Build GPU Container Image

Build remotely on Cloud Build (works from ARM and x86 hosts alike):

```bash
gcloud builds submit \
  --project="${GCP_PROJECT}" \
  --region="${GCP_REGION}" \
  --gcs-source-staging-dir="gs://${GCS_BUCKET}/tmp/cloudbuild-source" \
  --tag="${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT}/tinyprot/train:latest" \
  .
```

## 4. Smoke Test, Train, and Evaluate

Run a short 30-step smoke test to verify CUDA, dataset staging, and checkpointing, then launch full training and post-training test evaluation:

```bash
# 30-step smoke test (Spot A100 by default)
uv run python deploy/submit_vertex.py --mode smoke --region "${GCP_REGION}"

# Full training with the Pfam-256 globular domain preset (or omit --preset for Swiss-Prot)
uv run python deploy/submit_vertex.py \
  --preset pfam256 --mode train --run-name tinyprot-pfam256 --region "${GCP_REGION}"

# Post-training test evaluation on the BEST checkpoint
uv run python deploy/submit_vertex.py \
  --preset pfam256 --mode eval --run-name tinyprot-pfam256 --region "${GCP_REGION}"
```

Dataset presets (`--preset`):

| Preset | Training Profile | Eval Profile |
| :--- | :--- | :--- |
| `swissprot` *(default)* | `35k` steps, `32–510` aa, buckets `(128, 256, 384, 512)`, superkingdom + Pfam conditioning | Default `tinyprot-eval` settings |
| `pfam256` | `80k` steps, `50–254` aa, buckets `(128, 256)`, `cluster_balance_gamma=0.0`, no superkingdom, no remat, `lr=4e-4` | Buckets `(128, 256)`, `MAXPROB_CONF` at `T=0.80` |

GPU presets (`--gpu`): `t4` (16 GB), `l4` (24 GB), `a100` (40 GB, default), and `h100` (80 GB). Pass extra training or evaluation flags after `--` (e.g., `-- --seed 42`), override the GCS data folder with `--data-prefix`, or switch to `--strategy ON_DEMAND` if Spot capacity is unavailable.

## 5. Monitor, Pull Artifacts, and Clean Up

```bash
# List jobs and stream logs
gcloud ai custom-jobs list --region="${GCP_REGION}" --project="${GCP_PROJECT}"
gcloud ai custom-jobs stream-logs <JOB_ID> --region="${GCP_REGION}" --project="${GCP_PROJECT}"

# Download checkpoints and metrics locally
gcloud storage cp -r "gs://${GCS_BUCKET}/tinyprot/runs/tinyprot-pfam256/" runs/tinyprot-pfam256/

# Remove temporary smoke-test artifacts when done
gcloud storage rm -r "gs://${GCS_BUCKET}/tinyprot/runs/smoke-test/"
```
