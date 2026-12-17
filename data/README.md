# Swiss-Prot Data Preparation

This directory contains the reproducible data preparation pipeline (`prepare_swissprot.py`) that builds homology-free training, validation, and test splits from **UniProtKB/Swiss-Prot** (`reviewed:true`).

## Data Provenance & Cleaning

1. **Source:** UniProtKB/Swiss-Prot REST stream (`reviewed:true`) fetching `accession`, `sequence`, `fragment`, `lineage`, and `xref_pfam`.
2. **Filtering & Exact Deduplication:**
   - Drops fragment entries (`fragment` non-empty/truthy) so truncated N-/C-termini do not corrupt `[BOS]`/`[EOS]` anchoring or outpainting.
   - Keeps only canonical 20-amino-acid sequences (`ACDEFGHIKLMNPQRSTVWY`) with length `32 <= L <= 510`.
   - Parses `superkingdom_id` (`0=NULL`, `1=Bacteria`, `2=Archaea`, `3=Eukaryota`, `4=Viruses`) from UniProt `Taxonomic lineage`.
   - Deduplicates 100%-identical sequences, retaining the entry with the most Pfam annotations (tie-break: lexicographically smallest accession).

## Homology Clustering (MMseqs2)

Cleaned sequences are clustered at **30% sequence identity** using MMseqs2:

```bash
mmseqs easy-cluster cleaned.fasta clusters tmp \
  --min-seq-id 0.3 -c 0.8 --cov-mode 1 --threads 4
```

Using `--cov-mode 1` (target coverage $\ge 80\%$) clusters single-domain sequences together with multi-domain parents to prevent domain-level train/eval leakage.

### Installing MMseqs2

Install `mmseqs` via any of:

- **conda / mamba:** `conda install -c bioconda mmseqs2`
- **Homebrew (macOS/Linux):** `brew install mmseqs2`
- **Static Linux binary:** download from `https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz` and place `mmseqs` on `PATH`

If you already have a 2-column `(rep_accession, member_accession)` TSV, pass `--clusters-tsv` to skip running `mmseqs`.

## Splits, Leakage Audit & Train-Only Metadata

- **Stratified 3-Way Split:** Clusters are stratified by `(length_bucket, superkingdom_id)` of their representative sequence across static buckets `(128, 256, 384, 512)`:
  - `val.parquet`: `4,000` clusters pre-audit default quota (**1 representative per cluster**, `cluster_size = 1`).
  - `test.parquet`: `4,000` clusters pre-audit default quota (**1 representative per cluster**, `cluster_size = 1`).
  - `train.parquet`: all remaining clusters (**all members retained**, with `cluster_id` and `cluster_size` for inverse-cluster-size sampling).
  - *(After the default `-s 7.5` leakage audit below, Swiss-Prot yields `316,766` train / `2,970` val / `3,021` test sequences.)*
- **Post-Split Leakage Audit:** By default (`--run-leakage-audit`, `--leakage-audit-backend {auto,mmseqs,pyhmmer}`), `auto` uses `mmseqs easy-search -s 7.5` when `mmseqs` is on `PATH` and falls back to `pyhmmer.hmmer.phmmer` otherwise. Any `val` or `test` sequence with an exact match in `train` or a local hit having `identity >= 0.30` and `max(qcov, tcov) >= 0.80` (or `aligned_len / min(qlen, tlen) >= 0.80` for `pyhmmer`) is dropped.
- **Train-Only Metadata (`metadata.json`):**
  - Fits the Top-256 primary Pfam vocabulary strictly on `train`, ranking Pfams by distinct `train` `cluster_id` count (deterministic tie-break by Pfam ID ascending) so large redundant clusters do not dominate. Each sequence's `fold_family_id` is the ID (`2..257`) of its **rarest (largest-ID)** Pfam in `all_pfam_ids` present in Top-256 (preventing ubiquitous domains from shadowing rarer families), else `1` (`OTHER`) if annotated, else `0` (`NULL`).
  - Computes the 6 deterministic physicochemical properties and fits z-score `PropertyStats` (`mean`, `std`) strictly on `train`.

## Parquet Schema

Each of `train.parquet`, `val.parquet`, and `test.parquet` has the following columns:

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `accession` | `string` | UniProt accession |
| `sequence` | `string` | Canonical 20-AA sequence (`32..510` residues) |
| `superkingdom_id` | `int32` | `0=NULL`, `1=Bacteria`, `2=Archaea`, `3=Eukaryota`, `4=Viruses` |
| `fold_family_id` | `int32` | `0=NULL`, `1=OTHER`, `2..257` = Top-256 train Pfam families |
| `cluster_id` | `string` | Representative accession of the 30%-id cluster |
| `cluster_size` | `int32` | Number of retained members in the cluster within this split |
| `all_pfam_ids` | `list<string>` | Sorted unique Pfam accessions (`PFxxxxx`) for multi-domain retrieval eval |
| `log_length` | `float32` | $\ln(L)$ |
| `net_charge_per_res` | `float32` | Henderson-Hasselbalch net charge at pH 7.4 divided by $L$ |
| `gravy` | `float32` | Kyte-Doolittle mean hydropathy |
| `isoelectric_point` | `float32` | Exact bisection isoelectric point (pI) |
| `aromaticity` | `float32` | Fraction of `F`, `W`, `Y` |
| `frac_charged` | `float32` | Fraction of `D`, `E`, `K`, `R` |

## CLI Usage

Install the `data` and `eval` extras first:

```bash
uv sync --extra data --extra eval
```

Run the full pipeline (downloads Swiss-Prot TSV, runs MMseqs2, audits leakage, writes Parquet + `metadata.json`):

```bash
uv run python data/prepare_swissprot.py --output-dir data --threads 8
```

Reuse a local Swiss-Prot TSV and/or precomputed MMseqs2 cluster TSV:

```bash
uv run python data/prepare_swissprot.py \
  --input-tsv data/raw/swissprot.tsv \
  --clusters-tsv data/raw/mmseqs_work/clusters_cluster.tsv \
  --output-dir data
```

Select a specific leakage audit backend (`auto`, `mmseqs`, or `pyhmmer`), or disable the post-split leakage audit (not recommended for final splits):

```bash
uv run python data/prepare_swissprot.py --leakage-audit-backend mmseqs
uv run python data/prepare_swissprot.py --no-run-leakage-audit
```
