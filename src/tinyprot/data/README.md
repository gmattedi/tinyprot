# `tinyprot.data`

Data schema, canonical 20-AA tokenization, physicochemical property calculators, prompt DSL parsing, and static-bucket batching.

- **`vocab.py`**: 24-token vocabulary (`20` canonical AAs `0..19`, `MASK_ID=20`, `PAD_ID=21`, `BOS_ID=22`, `EOS_ID=23`), `encode_sequence()`, and `decode_tokens()`.
- **`properties.py`**: Deterministic calculators for the 6 continuous properties (`log_length`, `net_charge_per_res`, `gravy`, `isoelectric_point`, `aromaticity`, `frac_charged`), `PropertyStats` z-scoring, and `Superkingdom` enum.
- **`prompts.py`**: Unified prompt DSL (`parse_prompt`, `de_novo_prompt`, `PromptSpec`) supporting de novo generation, internal inpainting (`MKTLLV[30]GKLPA`), N-/C-terminal outpainting (`[40]MKTLLVAGK[40]`), and motif scaffolding (`[25]HE__H[40]E[20]`).
- **`batch.py`**: `ProteinExample`, JAX PyTree `ProteinBatch`, static-bucket selection (`select_bucket`), and padded collation (`collate_examples`).
- **`data_source.py`**: `DatasetMetadata`, in-memory Parquet `ProteinDataset`, and `BucketBatchIterator` with smoothed inverse-cluster-size sampling (`w_i ~ (|C_i| + pseudocount) ** (-gamma)`; `BucketBatchIterator` defaults to `gamma=0.50`, `pseudocount=0.0` directly, while `DataConfig` sets `pseudocount=2.0` during training) for training and deterministic passes for evaluation.
