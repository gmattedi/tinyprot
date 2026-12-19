# Data Preparation

Reproducible dataset preparation pipelines for `tinyprot`. Each script builds homology-separated `train.parquet`, `val.parquet`, and `test.parquet` splits alongside a train-only `metadata.json` conforming to the shared `tinyprot.data` Parquet schema.

| Script | Source | Default Length / Buckets | Homology Separation |
| :--- | :--- | :--- | :--- |
| `prepare_swissprot.py` | UniProtKB/Swiss-Prot (`reviewed:true`) | `32..510` / `(128, 256, 384, 512)` | MMseqs2 30% id + post-split leakage audit |
| `prepare_pfam.py` | EMBL-EBI Pfam `39.0` globular Domains | `50..254` / `(128, 256)` | Joint cross-family MMseqs2 40% id (`k`-mer fallback) |

Install the `data` extra before running (add `--extra eval` for the optional `pyhmmer` fallback leakage audit when `mmseqs` is not installed):

```bash
uv sync --extra data --extra eval
```

## Shared Parquet Schema

Each of `train.parquet`, `val.parquet`, and `test.parquet` has the following columns:

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `accession` | `string` | Sequence accession |
| `sequence` | `string` | Canonical 20-AA sequence (`ACDEFGHIKLMNPQRSTVWY`) |
| `superkingdom_id` | `int32` | `0=NULL`, `1=Bacteria`, `2=Archaea`, `3=Eukaryota`, `4=Viruses` |
| `fold_family_id` | `int32` | `0=NULL`, `1=OTHER`, `2..K+1` = Top-K train Pfam families |
| `cluster_id` | `string` | Cluster identifier within the dataset |
| `cluster_size` | `int32` | Number of retained members in the cluster within this split |
| `all_pfam_ids` | `list<string>` | Sorted unique Pfam accessions (`PFxxxxx`) for multi-domain retrieval eval |
| `log_length` | `float32` | $\ln(L)$ |
| `net_charge_per_res` | `float32` | Henderson-Hasselbalch net charge at pH 7.4 divided by $L$ |
| `gravy` | `float32` | Kyte-Doolittle mean hydropathy |
| `isoelectric_point` | `float32` | Exact bisection isoelectric point (pI) |
| `aromaticity` | `float32` | Fraction of `F`, `W`, `Y` |
| `frac_charged` | `float32` | Fraction of `D`, `E`, `K`, `R` |

All six physicochemical properties are computed deterministically and their z-score normalization statistics (`mean`, `std`) in `metadata.json` are fit strictly on `train`.

## Swiss-Prot (`prepare_swissprot.py`)

### Data Provenance & Cleaning

1. **Source:** UniProtKB/Swiss-Prot REST stream (`reviewed:true`) fetching `accession`, `sequence`, `fragment`, `lineage`, and `xref_pfam`.
2. **Filtering & Exact Deduplication:**
   - Drops fragment entries (`fragment` non-empty/truthy) so truncated N-/C-termini do not corrupt `[BOS]`/`[EOS]` anchoring or outpainting.
   - Keeps only canonical 20-amino-acid sequences (`ACDEFGHIKLMNPQRSTVWY`) with length `32 <= L <= 510`.
   - Parses `superkingdom_id` (`0=NULL`, `1=Bacteria`, `2=Archaea`, `3=Eukaryota`, `4=Viruses`) from UniProt `Taxonomic lineage`.
   - Deduplicates 100%-identical sequences, retaining the entry with the most Pfam annotations (tie-break: lexicographically smallest accession).

### Homology Clustering (MMseqs2)

Cleaned sequences are clustered at **30% sequence identity** using MMseqs2:

```bash
mmseqs easy-cluster cleaned.fasta clusters tmp \
  --min-seq-id 0.3 -c 0.8 --cov-mode 1 --threads 4
```

Using `--cov-mode 1` (target coverage $\ge 80\%$) clusters single-domain sequences together with multi-domain parents to prevent domain-level train/eval leakage.

Install `mmseqs` via any of:

- **conda / mamba:** `conda install -c bioconda mmseqs2`
- **Homebrew (macOS/Linux):** `brew install mmseqs2`
- **Static Linux binary:** download from `https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz` and place `mmseqs` on `PATH`

If you already have a 2-column `(rep_accession, member_accession)` TSV, pass `--clusters-tsv` to skip running `mmseqs`.

### Splits, Leakage Audit & Train-Only Metadata

- **Stratified 3-Way Split:** Clusters are stratified by `(length_bucket, superkingdom_id)` of their representative sequence across static buckets `(128, 256, 384, 512)`:
  - `val.parquet`: `4,000` clusters pre-audit default quota (**1 representative per cluster**, `cluster_size = 1`).
  - `test.parquet`: `4,000` clusters pre-audit default quota (**1 representative per cluster**, `cluster_size = 1`).
  - `train.parquet`: all remaining clusters (**all members retained**, with `cluster_id` and `cluster_size` for inverse-cluster-size sampling).
- **Post-Split Leakage Audit:** Enabled by default (`--run-leakage-audit`, `--leakage-audit-backend {auto,mmseqs,pyhmmer}`). In `auto` mode it runs `mmseqs easy-search -s 7.5` when `mmseqs` is on `PATH` and falls back to `pyhmmer` otherwise, dropping any `val` or `test` sequence with an exact match in `train` or a local hit at `identity >= 0.30` and `>= 80%` coverage. On Swiss-Prot, the post-audit splits contain `316,766` train, `2,970` val, and `3,021` test sequences.
- **Train-Only Pfam Vocabulary:** Fits the Top-256 primary Pfam vocabulary strictly on `train`, ranking Pfams by distinct `train` `cluster_id` count (tie-break by Pfam accession ascending) so large redundant clusters do not dominate. Each sequence's `fold_family_id` is its rarest Pfam in `all_pfam_ids` present in Top-256 (highest vocabulary index in `2..257`), else `1` (`OTHER`) if annotated, else `0` (`NULL`).

### CLI Usage

```bash
# Full pipeline (downloads Swiss-Prot TSV, runs MMseqs2, audits leakage, writes Parquet + metadata.json)
uv run python data/prepare_swissprot.py --output-dir data --threads 8

# Reuse a local Swiss-Prot TSV and/or precomputed MMseqs2 cluster TSV
uv run python data/prepare_swissprot.py \
  --input-tsv data/raw/swissprot.tsv \
  --clusters-tsv data/raw/mmseqs_work/clusters_cluster.tsv \
  --output-dir data

# Select a specific leakage audit backend, or disable the post-split audit
uv run python data/prepare_swissprot.py --leakage-audit-backend mmseqs
uv run python data/prepare_swissprot.py --no-run-leakage-audit
```

## Pfam 39.0 Globular Domains (`prepare_pfam.py`)

`data/prepare_pfam.py` builds a leak-free, membrane-clean globular domain dataset by streaming the pinned EMBL-EBI **Pfam 39.0** release (`Pfam-A.hmm.dat.gz` and `Pfam-A.fasta.gz`) directly over HTTP with bounded memory (or from local plain/gzip files via `--hmm-dat-path` and `--fasta-path`).

- **Globular Domain & Biophysical TM-Helix Filtering:**
  - Parses Stockholm HMM metadata and keeps only `TP == "Domain"` families whose model length falls in `55..240` (default) and whose identifier and description exclude membrane, coiled-coil, disordered, repeat, and structural viral/flagellar terms.
  - Streams the Top `num_families + tm_candidate_buffer` (`256 + 64 = 320`) candidate families in one pass with bounded per-family min-hash reservoirs (default `4,200` sequences), then screens each candidate family with a 19-residue Kyte-Doolittle sliding-window hydropathy detector (`tm_kd_threshold=1.6`, `max_tm_family_frac=0.25`) to purge integral membrane families whose descriptions omit `"membrane"`. Keeps the top `256` passing soluble globular families and removes exact cross-family duplicates.
- **Joint Cross-Family MMseqs2 40%-ID Clustering:**
  - By default (`--cluster-backend auto`), writes all globally-deduplicated sequences across all `256` families into one joint FASTA file and runs `mmseqs easy-cluster --min-seq-id 0.40 -c 0.80 --cov-mode 0` so homologous sequences—even across distinct Pfam families in the same Pfam Clan—land in the exact same global cluster (`mmseqs_c<id>`) and can never split across `train`, `val`, and `test`.
  - Assigns each joint cluster atomically to `train`, `val`, or `test` (`val_per_family=12`, `test_per_family=12`), preserving non-empty `train` for every family and guaranteeing zero cluster overlap globally.
  - When `mmseqs` is unavailable (or `--cluster-backend kmer` is passed), falls back to deterministic per-family 4-mer Jaccard clustering with a warning.

```bash
uv run python data/prepare_pfam.py \
  --output-dir data_v04 \
  --threads 8
```
