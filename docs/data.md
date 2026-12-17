# Data, Conditioning & Prompt DSL

`tinyprot` trains on homology-separated splits built from **UniProtKB/Swiss-Prot** (`reviewed:true`) via [`data/prepare_swissprot.py`](https://github.com/gmattedi/tinyprot/blob/main/data/prepare_swissprot.py).

## Swiss-Prot Preparation & Homology Splitting

```bash
uv run python data/prepare_swissprot.py --output-dir data --threads 8
```

The preparation pipeline guarantees clean sequence boundaries and homology-free evaluation:

1. **Filtering & Deduplication:**
   - Drops fragment entries so truncated termini do not corrupt `[BOS]`/`[EOS]` anchoring or N-/C-terminal outpainting.
   - Keeps only canonical 20-AA sequences (`ACDEFGHIKLMNPQRSTVWY`) with length $32 \le L \le 510$ (so `[BOS] + seq + [EOS]` fits inside the largest static bucket of `512`).
   - Deduplicates 100%-identical sequences, keeping the entry with the most Pfam annotations (tie-break: lexicographically smallest accession).
2. **MMseqs2 30%-Identity Clustering (`--cov-mode 1`):**
   ```bash
   mmseqs easy-cluster cleaned.fasta clusters tmp \
     --min-seq-id 0.3 -c 0.8 --cov-mode 1 --threads 4
   ```
   Target-coverage mode (`--cov-mode 1`, $\ge 80\%$ target coverage) groups single-domain proteins with multi-domain parents so homologous domains cannot leak across splits.
3. **Stratified 3-Way Split:**
   Clusters are stratified by `(length_bucket, superkingdom_id)` of their cluster representative:
   - `val.parquet`: `4,000` clusters pre-audit default quota (**1 representative per cluster**, `cluster_size = 1`).
   - `test.parquet`: `4,000` clusters pre-audit default quota (**1 representative per cluster**, `cluster_size = 1`).
   - `train.parquet`: all remaining clusters (**all members retained**, with `cluster_id` and `cluster_size` stored for inverse-cluster-size weighting).
   *(On UniProtKB/Swiss-Prot, the default `-s 7.5` post-split leakage audit below yields `316,766` train / `2,970` val / `3,021` test sequences.)*
4. **Post-Split Leakage Audit (`--leakage-audit-backend {auto,mmseqs,pyhmmer}`):**
   Enabled by default (`--run-leakage-audit`), `auto` runs fast `mmseqs easy-search -s 7.5` when `mmseqs` is on `PATH` and falls back to `pyhmmer.hmmer.phmmer` otherwise. It drops any `val` or `test` sequence with an exact match in `train` or a local hit satisfying $\text{identity} \ge 0.30$ and shorter-sequence coverage $\ge 0.80$ ($\max(\text{qcov}, \text{tcov}) \ge 0.80$ for MMseqs2; $\text{aligned\_len} / \min(L_q, L_t) \ge 0.80$ for `pyhmmer`).
5. **Train-Only Metadata (`metadata.json`):**
   Fits both the cluster-ranked Top-256 Pfam family vocabulary (ranked strictly by distinct `train` `cluster_id` count, tie-breaking by Pfam ID ascending) and the z-score `PropertyStats` (`mean`, `std`) strictly on `train` so held-out statistics never leak into normalization. Each sequence's primary `fold_family_id` picks the **rarest (largest-ID, most specific Top-K family)** Top-256 Pfam in `all_pfam_ids` so common ubiquitous domains do not shadow rarer Top-256 families.

## Tokenization & Static Length Buckets

[`tinyprot.data.vocab`](api/data.md#tinyprot.data.vocab) defines a compact 24-token vocabulary:

| Token IDs | Meaning |
| :--- | :--- |
| `0..19` | Canonical 20 amino acids (`ACDEFGHIKLMNPQRSTVWY`) |
| `20` | `[MASK]` (`MASK_ID`) |
| `21` | `[PAD]` (`PAD_ID`) |
| `22` | `[BOS]` (`BOS_ID`) |
| `23` | `[EOS]` (`EOS_ID`) |

Sequences are encoded as `[BOS] + aa_ids + [EOS]` and padded to the smallest static bucket in `(128, 256, 384, 512)` via [`select_bucket`](api/data.md#tinyprot.data.batch.select_bucket) and [`BucketBatchIterator`](api/data.md#tinyprot.data.data_source.BucketBatchIterator). This caps JAX/XLA recompilation to at most 4 static shapes while minimizing padding waste.

During training (`shuffle=True`), `BucketBatchIterator` samples examples indefinitely with smoothed inverse-cluster-size probabilities $w_i \propto (|C_i| + c)^{-\gamma}$ (`DataConfig` defaults forwarded during training: `cluster_balance_gamma = 0.50`, `cluster_balance_pseudocount = 2.0`; calling `BucketBatchIterator` or `compute_cluster_weights` directly defaults `cluster_balance_pseudocount = 0.0`) and yields full batches of `batch_size` as each per-bucket buffer fills. During evaluation (`shuffle=False`), every sequence is visited deterministically once.

## Conditioning Signals

Every `ProteinBatch` carries two complementary conditioning channels:

### Continuous Physicochemical Properties (6 + 6-bit Mask)

Computed deterministically in [`tinyprot.data.properties`](api/data.md#tinyprot.data.properties) and z-scored via `DatasetMetadata.property_stats`:

| Index | Name | Definition |
| :---: | :--- | :--- |
| `0` | `log_length` | $\ln(L)$ |
| `1` | `net_charge_per_res` | Henderson-Hasselbalch net charge at pH 7.4 divided by $L$ |
| `2` | `gravy` | Kyte-Doolittle mean hydropathy |
| `3` | `isoelectric_point` | Exact bisection root of $\text{net\_charge}(\text{seq}, \text{pH}) = 0$ on $[0, 14]$ |
| `4` | `aromaticity` | Fraction of `F`, `W`, `Y` residues |
| `5` | `frac_charged` | Fraction of `D`, `E`, `K`, `R` residues |

Each value is paired with a boolean `cond_cont_mask` bit so unobserved or CFG-dropped properties are explicitly distinguished from a z-score of `0.0`.

### Categorical Taxonomy & Fold Family (`cond_cat`)

- **`superkingdom_id` (`5` IDs):** `0 = NULL`, `1 = Bacteria`, `2 = Archaea`, `3 = Eukaryota`, `4 = Viruses`.
- **`fold_family_id` (`258` IDs):** `0 = NULL`, `1 = OTHER` (annotated Pfam outside Top-256), `2..257` = Top-256 training Pfam families (`PFxxxxx`), ranked by distinct `train` `cluster_id` count and assigned to each sequence's rarest matching Top-256 Pfam. Full multi-domain `all_pfam_ids` lists are also retained in Parquet for `pyhmmer` retrieval evaluation.

## Prompt DSL

[`tinyprot.data.prompts`](api/data.md#tinyprot.data.prompts) provides a unified string DSL (`parse_prompt`) covering every generation task:

- **Canonical uppercase AAs (`ACDEFGHIKLMNPQRSTVWY`):** Clamped (fixed) residues.
- **Single-position wildcards (`_` or `X`):** One `[MASK]` position to generate.
- **Bracketed spans (`[N]` with $N \ge 1$):** $N$ contiguous `[MASK]` positions.

| Task | Example Prompt | Behavior |
| :--- | :--- | :--- |
| De novo | `"[150]"` (or `--length 150`) | Generates 150 residues between clamped `[BOS]` and `[EOS]` |
| Internal inpainting | `"MKTLLV[30]GKLPA"` | Fills a 30-residue loop between fixed N- and C-terminal flanks |
| Bidirectional outpainting | `"[40]MKTLLVAGK[40]"` | Extends 40 residues N-terminally and 40 residues C-terminally |
| Motif scaffolding | `"[25]HE__H[40]E[20]"` | Preserves discontinuous catalytic residues (`H`, `E`, `H`, `E`) with fixed spacing |
