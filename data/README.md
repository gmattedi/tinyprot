# Data Preparation

Dataset preparation pipelines for `tinyprot`. Both scripts produce homology-separated Parquet splits (`train`, `val`, `test`) and train-only normalization metadata conforming to the shared schema described in [Data & Conditioning](../docs/data.md).

| Script | Source | Length / Buckets | Homology Separation |
| :--- | :--- | :--- | :--- |
| `data/prepare_pfam.py` | EMBL-EBI Pfam 39.0 globular domains | `50–254` aa / `(128, 256)` | Joint cross-family MMseqs2 40% ID (`k`-mer fallback) |
| `data/prepare_swissprot.py` | UniProtKB/Swiss-Prot (reviewed) | `32–510` aa / `(128, 256, 384, 512)` | MMseqs2 30% ID + post-split leakage audit |

Install the data and evaluation extras before running:

```bash
uv sync --extra data --extra eval
```

## Shared Schema

Every split stores canonical 20-amino-acid sequences alongside `accession`, `superkingdom_id`, `fold_family_id`, `cluster_id`, `cluster_size`, `all_pfam_ids`, and six deterministic physicochemical properties (`log_length`, `net_charge_per_res`, `gravy`, `isoelectric_point`, `aromaticity`, `frac_charged`). Z-score normalization statistics and the top-256 Pfam vocabulary are fit strictly on `train`. See [Data & Conditioning](../docs/data.md) for full column types and property definitions.

## Pfam 39.0 Globular Domains (`v0.2.0`)

Streams the pinned EMBL-EBI Pfam 39.0 release directly over HTTP with bounded memory (or from local files via `--hmm-dat-path` and `--fasta-path`):

- **Globular domain screening:** Keeps `Domain`-type families with model length `55–240` aa, excludes membrane, coiled-coil, disordered, repeat, and structural viral/flagellar descriptions, and screens candidates with a 19-residue Kyte-Doolittle hydropathy filter to remove unannotated transmembrane families. Retains the top 256 passing soluble families and removes exact cross-family duplicates.
- **Joint cross-family clustering:** Clusters all retained sequences jointly with MMseqs2 (`40%` identity, `80%` bidirectional coverage) so homologs—even across distinct families in the same Pfam Clan—stay in the same cluster and never cross split boundaries. Falls back to per-family 4-mer Jaccard clustering when `mmseqs` is unavailable.
- **Splits:** Atomically assigns clusters to `train`, `val`, and `test` (`12` sequences per family in `val` and `test`; `superkingdom_id = 0` since Pfam alignments do not carry superkingdom labels). Default build yields `1,069,056` train (`175,187` clusters), `3,072` val, and `3,072` test sequences.

```bash
uv run python data/prepare_pfam.py --output-dir data --threads 8
```

## Swiss-Prot (`v0.1.0`)

Streams reviewed UniProtKB/Swiss-Prot entries, drops sequence fragments, filters to canonical `32–510` aa sequences, deduplicates exact matches, and parses superkingdom and Pfam annotations:

- **Homology clustering & splits:** Clusters sequences at `30%` identity (`80%` target coverage) with MMseqs2 (or reuses a precomputed cluster TSV via `--clusters-tsv`), stratifies clusters by length bucket and superkingdom, retains 1 representative per cluster in `val`/`test`, and keeps all members in `train`.
- **Post-split leakage audit:** Enabled by default (`mmseqs` with `pyhmmer` fallback), removing any `val` or `test` sequence matching `train` at `>= 30%` identity and `>= 80%` coverage. Default build yields `316,766` train, `2,970` val, and `3,021` test sequences.

```bash
uv run python data/prepare_swissprot.py --output-dir data --threads 8
```

Pass `--help` to either script for caching, local-file reuse, and backend options.
