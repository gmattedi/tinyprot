"""UniProt Swiss-Prot download, cleaning, homology clustering, and split preparation.

Builds homology-free ``train.parquet``, ``val.parquet``, ``test.parquet``, and
``metadata.json`` files conforming to ``tinyprot.data.data_source``.
"""

import collections
from collections.abc import Mapping, Sequence
import dataclasses
import pathlib
from typing import Final

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import rich.console
import tyro

from tinyprot import config
from tinyprot.data import (
    _swissprot_audit,
    _swissprot_clean,
    _swissprot_split,
    batch,
    data_source,
    properties,
)

SWISSPROT_STREAM_URL: Final[str] = _swissprot_clean.SWISSPROT_STREAM_URL
DEFAULT_MIN_SEQ_ID: Final[float] = _swissprot_split.DEFAULT_MIN_SEQ_ID
DEFAULT_COVERAGE: Final[float] = _swissprot_split.DEFAULT_COVERAGE
DEFAULT_COV_MODE: Final[int] = _swissprot_split.DEFAULT_COV_MODE
DEFAULT_VAL_SIZE: Final[int] = _swissprot_split.DEFAULT_VAL_SIZE
DEFAULT_TEST_SIZE: Final[int] = _swissprot_split.DEFAULT_TEST_SIZE
DEFAULT_NUM_FOLD_FAMILIES: Final[int] = 256
DEFAULT_LEAKAGE_MIN_IDENTITY: Final[float] = _swissprot_audit.DEFAULT_LEAKAGE_MIN_IDENTITY
DEFAULT_LEAKAGE_MIN_COVERAGE: Final[float] = _swissprot_audit.DEFAULT_LEAKAGE_MIN_COVERAGE
DEFAULT_THREADS: Final[int] = _swissprot_split.DEFAULT_THREADS
DEFAULT_HTTP_TIMEOUT: Final[float] = _swissprot_clean.DEFAULT_HTTP_TIMEOUT

LeakageAuditBackend = _swissprot_audit.LeakageAuditBackend
SplitTables = _swissprot_split.SplitTables
LeakageAuditResult = _swissprot_audit.LeakageAuditResult

download_swissprot_tsv = _swissprot_clean.download_swissprot_tsv
parse_lineage_superkingdom = _swissprot_clean.parse_lineage_superkingdom
parse_pfam_ids = _swissprot_clean.parse_pfam_ids
clean_swissprot_table = _swissprot_clean.clean_swissprot_table
write_fasta = _swissprot_clean.write_fasta

load_clusters_tsv = _swissprot_split.load_clusters_tsv
cluster_with_mmseqs = _swissprot_split.cluster_with_mmseqs
build_splits = _swissprot_split.build_splits

audit_split_leakage = _swissprot_audit.audit_split_leakage

_PARQUET_SCHEMA: Final[pa.Schema] = pa.schema(
    [
        ("accession", pa.string()),
        ("sequence", pa.string()),
        ("superkingdom_id", pa.int32()),
        ("fold_family_id", pa.int32()),
        ("cluster_id", pa.string()),
        ("cluster_size", pa.int32()),
        ("all_pfam_ids", pa.list_(pa.string())),
        *[(name, pa.float32()) for name in properties.CONT_PROPERTY_NAMES],
    ]
)


@dataclasses.dataclass(frozen=True)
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
    leakage_audit_backend: _swissprot_audit.LeakageAuditBackend = (
        _swissprot_audit.LeakageAuditBackend.AUTO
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
    """Fits the Top-K Pfam vocabulary strictly on ``train`` ranked by cluster count.

    Ranks Pfam IDs by the number of distinct ``train`` ``cluster_id`` values in
    which they appear (so large redundant clusters do not dominate), breaking
    ties deterministically by lexicographically smallest Pfam ID.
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
    """Maps a sequence's ``all_pfam_ids`` to its primary ``fold_family_id``.

    Mapping rule:
        1. Among all Pfams in ``pfam_ids`` present in ``pfam_to_id`` (ordered
           most-common to rarest, IDs ``2..K+1``), returns the largest ID
           (most specific / rarest Top-K family) so ubiquitous domains do not
           shadow rarer Top-K families.
        2. Otherwise, if ``pfam_ids`` is non-empty, returns
           ``FOLD_FAMILY_OTHER_ID`` (``1``).
        3. Otherwise (no Pfam annotations), returns ``FOLD_FAMILY_NULL_ID`` (``0``).
    """
    if not pfam_ids:
        return data_source.FOLD_FAMILY_NULL_ID
    mapped_ids = [pfam_to_id[pfam_id] for pfam_id in pfam_ids if pfam_id in pfam_to_id]
    return max(mapped_ids, default=data_source.FOLD_FAMILY_OTHER_ID)


def _compute_split_properties(sequences: Sequence[str]) -> np.ndarray:
    """Computes the 6 continuous properties for every sequence as ``(N, 6)`` float32."""
    if not sequences:
        return np.empty((0, properties.NUM_CONT_PROPERTIES), dtype=np.float32)
    return np.stack([properties.compute_properties(seq) for seq in sequences], axis=0)


def fit_property_stats(train_props: np.ndarray) -> properties.PropertyStats:
    """Fits z-score ``PropertyStats`` strictly on ``train`` property values.

    Any constant property (``std == 0.0``) falls back to ``std = 1.0`` so
    z-scoring maps it cleanly to ``0.0``.
    """
    if train_props.ndim != 2 or train_props.shape[1] != properties.NUM_CONT_PROPERTIES:  # noqa: PLR2004
        raise ValueError(
            f"Expected shape (N, {properties.NUM_CONT_PROPERTIES}), got {train_props.shape}."
        )
    if train_props.shape[0] == 0:
        raise ValueError("Cannot fit PropertyStats on an empty training split.")

    means = train_props.mean(axis=0, dtype=np.float64)
    stds = train_props.std(axis=0, dtype=np.float64)
    return properties.PropertyStats(
        mean=tuple(float(val) for val in means.tolist()),
        std=tuple(float(val) if val > 0.0 else 1.0 for val in stds.tolist()),
    )


def _write_split_parquet(
    frame: pd.DataFrame,
    raw_props: np.ndarray,
    pfam_to_id: Mapping[str, int],
    output_path: pathlib.Path,
) -> None:
    """Writes a finalized split table to Parquet with exact schema and dtypes."""
    pfam_lists = [list(cell) for cell in frame["all_pfam_ids"].tolist()]
    columns: dict[str, object] = {
        "accession": [str(x) for x in frame["accession"].tolist()],
        "sequence": [str(x) for x in frame["sequence"].tolist()],
        "superkingdom_id": [int(x) for x in frame["superkingdom_id"].tolist()],
        "fold_family_id": [assign_fold_family_id(pfams, pfam_to_id) for pfams in pfam_lists],
        "cluster_id": [str(x) for x in frame["cluster_id"].tolist()],
        "cluster_size": [int(x) for x in frame["cluster_size"].tolist()],
        "all_pfam_ids": pfam_lists,
    }
    for col_idx, prop_name in enumerate(properties.CONT_PROPERTY_NAMES):
        columns[prop_name] = raw_props[:, col_idx].astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns, schema=_PARQUET_SCHEMA), output_path)


def finalize_and_write_splits(
    splits: _swissprot_split.SplitTables,
    output_dir: pathlib.Path,
    *,
    num_fold_families: int = DEFAULT_NUM_FOLD_FAMILIES,
) -> data_source.DatasetMetadata:
    """Fits train-only metadata, computes properties, and writes Parquet + JSON outputs.

    Args:
        splits: Audited ``train``, ``val``, and ``test`` split tables.
        output_dir: Directory where ``train.parquet``, ``val.parquet``,
            ``test.parquet``, and ``metadata.json`` will be written.
        num_fold_families: Maximum number of Top-K Pfam families to retain.

    Returns:
        Saved ``DatasetMetadata`` instance.
    """
    fold_families = fit_fold_families(
        [list(cell) for cell in splits.train["all_pfam_ids"].tolist()],
        [str(cid) for cid in splits.train["cluster_id"].tolist()],
        num_fold_families=num_fold_families,
    )
    pfam_to_id = {
        pfam_id: data_source.FOLD_FAMILY_OFFSET + idx for idx, pfam_id in enumerate(fold_families)
    }

    split_frames = (("train", splits.train), ("val", splits.val), ("test", splits.test))
    props_by_split = {
        name: _compute_split_properties([str(seq) for seq in frame["sequence"].tolist()])
        for name, frame in split_frames
    }
    property_stats = fit_property_stats(props_by_split["train"])

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in split_frames:
        _write_split_parquet(
            frame, props_by_split[name], pfam_to_id, output_dir / f"{name}.parquet"
        )

    metadata = data_source.DatasetMetadata(
        property_stats=property_stats,
        fold_families=fold_families,
        num_train=len(splits.train),
        num_val=len(splits.val),
        num_test=len(splits.test),
    )
    metadata.save_json(output_dir / "metadata.json")
    return metadata


def _validate_prepare_config(cfg: PrepareConfig) -> None:
    """Validates ``PrepareConfig`` bounds and buckets before starting expensive work."""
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
    """Runs the complete Swiss-Prot data preparation pipeline end-to-end."""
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
        splits, cfg.output_dir, num_fold_families=cfg.num_fold_families
    )
    console.print(
        f"[bold green]Done![/bold green] Wrote train={metadata.num_train:,}, "
        f"val={metadata.num_val:,}, test={metadata.num_test:,}, "
        f"fold_families={len(metadata.fold_families)} to {cfg.output_dir}"
    )
    return metadata


def main() -> None:
    """CLI entry point for ``data/prepare_swissprot.py``."""
    cfg = tyro.cli(PrepareConfig, config=(tyro.conf.EnumChoicesFromValues,))
    prepare_swissprot(cfg)


if __name__ == "__main__":
    main()
