"""Swiss-Prot download, cleaning, homology clustering, and split preparation.

Builds homology-free train, validation, and test Parquet files alongside a
metadata JSON file conforming to the tinyprot data loader schema.
"""

import collections
from collections.abc import Mapping, Sequence
import dataclasses
import pathlib
from typing import Final

import numpy as np
import pandas as pd
import rich.console
import tyro

from tinyprot import config
from tinyprot.data import (
    batch,
    data_source,
    prepare_common,
    swissprot_audit,
    swissprot_clean,
    swissprot_split,
)

SWISSPROT_STREAM_URL: Final = swissprot_clean.SWISSPROT_STREAM_URL
DEFAULT_MIN_SEQ_ID: Final = swissprot_split.DEFAULT_MIN_SEQ_ID
DEFAULT_COVERAGE: Final = swissprot_split.DEFAULT_COVERAGE
DEFAULT_COV_MODE: Final = swissprot_split.DEFAULT_COV_MODE
DEFAULT_VAL_SIZE: Final = swissprot_split.DEFAULT_VAL_SIZE
DEFAULT_TEST_SIZE: Final = swissprot_split.DEFAULT_TEST_SIZE
DEFAULT_NUM_FOLD_FAMILIES: Final = 256
DEFAULT_LEAKAGE_MIN_IDENTITY: Final = swissprot_audit.DEFAULT_LEAKAGE_MIN_IDENTITY
DEFAULT_LEAKAGE_MIN_COVERAGE: Final = swissprot_audit.DEFAULT_LEAKAGE_MIN_COVERAGE
DEFAULT_THREADS: Final = swissprot_split.DEFAULT_THREADS
DEFAULT_HTTP_TIMEOUT: Final = swissprot_clean.DEFAULT_HTTP_TIMEOUT

LeakageAuditBackend = swissprot_audit.LeakageAuditBackend
SplitTables = swissprot_split.SplitTables
LeakageAuditResult = swissprot_audit.LeakageAuditResult

download_swissprot_tsv = swissprot_clean.download_swissprot_tsv
parse_lineage_superkingdom = swissprot_clean.parse_lineage_superkingdom
parse_pfam_ids = swissprot_clean.parse_pfam_ids
clean_swissprot_table = swissprot_clean.clean_swissprot_table
write_fasta = swissprot_clean.write_fasta

load_clusters_tsv = swissprot_split.load_clusters_tsv
cluster_with_mmseqs = swissprot_split.cluster_with_mmseqs
build_splits = swissprot_split.build_splits

audit_split_leakage = swissprot_audit.audit_split_leakage
fit_property_stats = prepare_common.fit_property_stats


@dataclasses.dataclass(frozen=True, slots=True)
class PrepareConfig:
    """CLI configuration for preparing Swiss-Prot Parquet splits."""

    output_dir: pathlib.Path = pathlib.Path("data")
    raw_tsv_path: pathlib.Path = pathlib.Path("data/raw/swissprot.tsv")
    input_tsv: pathlib.Path | None = None
    clusters_tsv: pathlib.Path | None = None
    work_dir: pathlib.Path = pathlib.Path("data/raw/mmseqs_work")
    min_seq_len: int = config.DEFAULT_DATA_CONFIG.min_seq_len
    max_seq_len: int = config.DEFAULT_DATA_CONFIG.max_seq_len
    buckets: tuple[int, ...] = config.DEFAULT_DATA_CONFIG.buckets
    min_seq_id: float = DEFAULT_MIN_SEQ_ID
    coverage: float = DEFAULT_COVERAGE
    cov_mode: int = DEFAULT_COV_MODE
    val_size: int = DEFAULT_VAL_SIZE
    test_size: int = DEFAULT_TEST_SIZE
    num_fold_families: int = DEFAULT_NUM_FOLD_FAMILIES
    run_leakage_audit: bool = True
    leakage_audit_backend: swissprot_audit.LeakageAuditBackend = (
        swissprot_audit.LeakageAuditBackend.AUTO
    )
    leakage_min_identity: float = DEFAULT_LEAKAGE_MIN_IDENTITY
    leakage_min_coverage: float = DEFAULT_LEAKAGE_MIN_COVERAGE
    threads: int = DEFAULT_THREADS
    seed: int = 0


def fit_fold_families(
    train_pfam_lists: Sequence[Sequence[str]],
    train_cluster_ids: Sequence[str],
    *,
    num_fold_families: int = DEFAULT_NUM_FOLD_FAMILIES,
) -> tuple[str, ...]:
    """Fits the Top-K Pfam vocabulary on train ranked by cluster count.

    Ranks Pfam IDs by the number of distinct training clusters in which they
    appear so large redundant clusters do not dominate, breaking ties
    deterministically by lexicographically smallest Pfam ID.

    Args:
        train_pfam_lists: Per-sequence Pfam accession lists from the training
            split.
        train_cluster_ids: Cluster identifiers aligned one-to-one with
            train_pfam_lists.
        num_fold_families: Maximum number of Pfam families to keep.

    Returns:
        Ordered Pfam accessions from most frequent to rarest across clusters.

    Raises:
        ValueError: If num_fold_families is negative.
    """
    if num_fold_families < 0:
        raise ValueError(f"num_fold_families must be >= 0, got {num_fold_families}.")
    clusters_by_pfam: dict[str, set[str]] = collections.defaultdict(set)
    for pfam_list, cluster_id in zip(train_pfam_lists, train_cluster_ids, strict=True):
        for pfam_id in pfam_list:
            clusters_by_pfam[pfam_id].add(cluster_id)

    ordered = sorted(clusters_by_pfam.items(), key=lambda item: (-len(item[1]), item[0]))
    return tuple(pfam_id for pfam_id, _ in ordered[:num_fold_families])


def assign_fold_family_id(
    pfam_ids: Sequence[str],
    pfam_to_id: Mapping[str, int],
) -> int:
    """Maps a sequence's Pfam annotations to its primary fold family ID.

    Mapping rule:
        1. Among all sequence Pfams present in the fitted vocabulary (ordered
           most common to rarest, IDs 2..K+1), returns the largest ID (most
           specific / rarest Top-K family) so ubiquitous domains do not shadow
           rarer Top-K families.
        2. Otherwise, if the sequence has any Pfam annotations, returns the
           OTHER fold family ID (1).
        3. Otherwise (no Pfam annotations), returns the NULL fold family ID (0).

    Args:
        pfam_ids: Pfam accessions annotated on the sequence.
        pfam_to_id: Mapping from retained Top-K Pfam accessions to integer IDs.

    Returns:
        Assigned fold family ID for the sequence.
    """
    if not pfam_ids:
        return data_source.FOLD_FAMILY_NULL_ID
    mapped_ids = [pfam_to_id[pfam_id] for pfam_id in pfam_ids if pfam_id in pfam_to_id]
    return max(mapped_ids, default=data_source.FOLD_FAMILY_OTHER_ID)


def _with_fold_family_ids(
    frame: pd.DataFrame,
    pfam_to_id: Mapping[str, int],
) -> pd.DataFrame:
    """Returns a copy of a split frame with computed fold_family_id values."""
    if frame.empty:
        return prepare_common.empty_split_frame()
    out = frame.copy()
    out["fold_family_id"] = np.array(
        [
            assign_fold_family_id(data_source.parse_pfam_list(cell), pfam_to_id)
            for cell in frame["all_pfam_ids"].tolist()
        ],
        dtype=np.int32,
    )
    return out


def finalize_and_write_splits(
    splits: swissprot_split.SplitTables,
    output_dir: pathlib.Path,
    *,
    num_fold_families: int = DEFAULT_NUM_FOLD_FAMILIES,
    threads: int = 1,
) -> data_source.DatasetMetadata:
    """Fits train-only metadata, computes properties, and writes split files.

    Args:
        splits: Audited train, val, and test split tables.
        output_dir: Directory where train.parquet, val.parquet, test.parquet,
            and metadata.json are written.
        num_fold_families: Maximum number of Top-K Pfam families to retain.
        threads: Number of worker processes for continuous property computation.

    Returns:
        Saved dataset metadata instance.
    """
    fold_families = fit_fold_families(
        [data_source.parse_pfam_list(cell) for cell in splits.train["all_pfam_ids"].tolist()],
        [str(cid) for cid in splits.train["cluster_id"].tolist()],
        num_fold_families=num_fold_families,
    )
    pfam_to_id = {
        pfam_id: data_source.FOLD_FAMILY_OFFSET + idx for idx, pfam_id in enumerate(fold_families)
    }
    return prepare_common.write_prepared_dataset(
        _with_fold_family_ids(splits.train, pfam_to_id),
        _with_fold_family_ids(splits.val, pfam_to_id),
        _with_fold_family_ids(splits.test, pfam_to_id),
        fold_families=fold_families,
        output_dir=output_dir,
        threads=threads,
    )


def _validate_prepare_config(cfg: PrepareConfig) -> None:
    """Validates preparation bounds and length buckets before running."""
    if cfg.min_seq_len < 1 or cfg.min_seq_len > cfg.max_seq_len:
        raise ValueError(
            f"Invalid length bounds: min_seq_len={cfg.min_seq_len}, max_seq_len={cfg.max_seq_len}."
        )
    batch.select_bucket(cfg.max_seq_len + 2, cfg.buckets)
    if cfg.val_size < 0 or cfg.test_size < 0:
        raise ValueError(f"val_size ({cfg.val_size}) and test_size ({cfg.test_size}) must be >= 0.")
    if cfg.num_fold_families < 0:
        raise ValueError(f"num_fold_families must be >= 0, got {cfg.num_fold_families}.")


def prepare_swissprot(cfg: PrepareConfig) -> data_source.DatasetMetadata:
    """Runs the complete Swiss-Prot data preparation pipeline end-to-end.

    Downloads or loads the raw Swiss-Prot TSV, cleans sequences, clusters by
    homology, constructs train/validation/test splits, optionally audits for
    cross-split leakage, and writes Parquet and metadata outputs.

    Args:
        cfg: Configuration controlling input files, sequence bounds, clustering
            parameters, leakage auditing, and output paths.

    Returns:
        Saved metadata describing the prepared Swiss-Prot splits.
    """
    _validate_prepare_config(cfg)
    console = rich.console.Console()

    if cfg.input_tsv is not None:
        tsv_path = cfg.input_tsv
        console.print(f"[bold]Using local Swiss-Prot TSV:[/bold] {tsv_path}")
    else:
        tsv_path = download_swissprot_tsv(cfg.raw_tsv_path)
        console.print(f"[bold]Downloaded Swiss-Prot TSV:[/bold] {tsv_path}")

    raw_frame = pd.read_csv(tsv_path, sep="\t", dtype=str, keep_default_na=False)
    cleaned = clean_swissprot_table(
        raw_frame, min_seq_len=cfg.min_seq_len, max_seq_len=cfg.max_seq_len
    )
    console.print(
        f"[bold]Cleaned sequences:[/bold] {len(cleaned):,} (from {len(raw_frame):,} raw rows)"
    )

    if cfg.clusters_tsv is not None:
        member_to_rep = load_clusters_tsv(cfg.clusters_tsv)
        console.print(f"[bold]Loaded precomputed clusters:[/bold] {cfg.clusters_tsv}")
    else:
        fasta_path = write_fasta(
            [str(acc) for acc in cleaned["accession"].tolist()],
            [str(seq) for seq in cleaned["sequence"].tolist()],
            cfg.work_dir / "cleaned.fasta",
        )
        member_to_rep = cluster_with_mmseqs(
            fasta_path,
            cfg.work_dir,
            min_seq_id=cfg.min_seq_id,
            coverage=cfg.coverage,
            cov_mode=cfg.cov_mode,
            threads=cfg.threads,
        )

    splits = build_splits(
        cleaned,
        member_to_rep,
        buckets=cfg.buckets,
        val_size=cfg.val_size,
        test_size=cfg.test_size,
        seed=cfg.seed,
    )

    if cfg.run_leakage_audit:
        audit = audit_split_leakage(
            splits,
            min_identity=cfg.leakage_min_identity,
            min_coverage=cfg.leakage_min_coverage,
            threads=cfg.threads,
            backend=cfg.leakage_audit_backend,
            work_dir=cfg.work_dir,
        )
        splits = audit.splits
        console.print(
            f"[bold]Leakage audit dropped:[/bold] "
            f"val={len(audit.dropped_val)}, test={len(audit.dropped_test)}"
        )

    metadata = finalize_and_write_splits(
        splits, cfg.output_dir, num_fold_families=cfg.num_fold_families, threads=cfg.threads
    )
    console.print(
        f"[bold green]Done![/bold green] Wrote train={metadata.num_train:,}, "
        f"val={metadata.num_val:,}, test={metadata.num_test:,}, "
        f"fold_families={len(metadata.fold_families)} to {cfg.output_dir}"
    )
    return metadata


def main() -> None:
    """CLI entry point for Swiss-Prot data preparation."""
    cfg = tyro.cli(PrepareConfig, config=(tyro.conf.EnumChoicesFromValues,))
    prepare_swissprot(cfg)


if __name__ == "__main__":
    main()
