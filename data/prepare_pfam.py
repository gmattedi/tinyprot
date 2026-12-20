"""Streaming Pfam-A globular domain dataset preparation for tinyprot.

Streams pinned EMBL-EBI Pfam 39.0 HMM metadata and domain-trimmed sequences,
filters out non-globular annotations and transmembrane-helix families via a
Kyte-Doolittle hydropathy screen, selects top soluble families via bounded
min-hash reservoirs, clusters sequences jointly across families with MMseqs2
(with a per-family k-mer Jaccard fallback), and writes Parquet splits alongside
metadata.json.
"""

from collections.abc import Sequence
import dataclasses
import logging
import math
import pathlib
from typing import Final

import pandas as pd
import rich.console
import tyro

from tinyprot.data import batch, data_source, pfam_cluster, pfam_stream, prepare_common

PFAM_RELEASE: Final = pfam_stream.PFAM_RELEASE
PFAM_HMM_DAT_URL: Final = pfam_stream.PFAM_HMM_DAT_URL
PFAM_FASTA_URL: Final = pfam_stream.PFAM_FASTA_URL
EXCLUDED_FAMILY_TERMS: Final = pfam_stream.EXCLUDED_FAMILY_TERMS

PfamFamilyInfo = pfam_stream.PfamFamilyInfo
SelectedFamily = pfam_stream.SelectedFamily
ClusterBackend = pfam_cluster.ClusterBackend

iter_decompressed_lines = pfam_stream.iter_decompressed_lines
parse_pfam_hmm_dat = pfam_stream.parse_pfam_hmm_dat
parse_pfam_fasta_header = pfam_stream.parse_pfam_fasta_header
iter_pfam_fasta_records = pfam_stream.iter_pfam_fasta_records
select_top_pfam_families = pfam_stream.select_top_pfam_families
max_kd19_window = pfam_stream.max_kd19_window
filter_tm_families = pfam_stream.filter_tm_families
cluster_sequences_kmer = pfam_cluster.cluster_sequences_kmer

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True)
class PreparePfamConfig:
    """CLI configuration for preparing Pfam-A globular domain Parquet splits."""

    output_dir: pathlib.Path = pathlib.Path("data_v04")
    hmm_dat_path: pathlib.Path | None = None
    hmm_dat_url: str = PFAM_HMM_DAT_URL
    fasta_path: pathlib.Path | None = None
    fasta_url: str = PFAM_FASTA_URL
    num_families: int = 256
    max_per_family: int = 4_200
    val_per_family: int = 12
    test_per_family: int = 12
    min_seq_len: int = 50
    max_seq_len: int = 254
    min_model_len: int = 55
    max_model_len: int = 240
    tm_window: int = 19
    tm_kd_threshold: float = 1.6
    max_tm_family_frac: float = 0.25
    tm_candidate_buffer: int = 64
    cluster_backend: ClusterBackend = ClusterBackend.AUTO
    mmseqs_min_seq_id: float = 0.40
    mmseqs_cov: float = 0.80
    work_dir: pathlib.Path = pathlib.Path("data_v04/cluster_work")
    kmer_size: int = 4
    cluster_jaccard_threshold: float = 0.15
    buckets: tuple[int, ...] = (128, 256)
    threads: int = 4
    http_timeout_s: float = 600.0
    seed: int = 0


def _validate_tm_and_cluster_config(cfg: PreparePfamConfig) -> None:
    """Validates transmembrane screening and clustering parameters.

    Args:
        cfg: Pfam dataset preparation configuration to validate.

    Raises:
        ValueError: If transmembrane hydropathy, candidate buffer, MMseqs2,
            or k-mer clustering parameters are out of range or non-finite.
    """
    if cfg.tm_window < 1 or not math.isfinite(cfg.tm_kd_threshold):
        raise ValueError(
            f"Invalid tm_window={cfg.tm_window} or tm_kd_threshold={cfg.tm_kd_threshold}."
        )
    if not math.isfinite(cfg.max_tm_family_frac) or not (0.0 <= cfg.max_tm_family_frac <= 1.0):
        raise ValueError(f"max_tm_family_frac must be in [0, 1], got {cfg.max_tm_family_frac}.")
    if cfg.tm_candidate_buffer < 0:
        raise ValueError(f"tm_candidate_buffer must be >= 0, got {cfg.tm_candidate_buffer}.")
    if not math.isfinite(cfg.mmseqs_min_seq_id) or not (0.0 < cfg.mmseqs_min_seq_id <= 1.0):
        raise ValueError(f"mmseqs_min_seq_id must be in (0, 1], got {cfg.mmseqs_min_seq_id}.")
    if not math.isfinite(cfg.mmseqs_cov) or not (0.0 < cfg.mmseqs_cov <= 1.0):
        raise ValueError(f"mmseqs_cov must be in (0, 1], got {cfg.mmseqs_cov}.")
    if cfg.kmer_size < 1 or cfg.kmer_size > cfg.min_seq_len:
        raise ValueError(f"Invalid kmer_size={cfg.kmer_size} for min_seq_len={cfg.min_seq_len}.")
    if not math.isfinite(cfg.cluster_jaccard_threshold) or not (
        0.0 < cfg.cluster_jaccard_threshold <= 1.0
    ):
        raise ValueError(
            f"cluster_jaccard_threshold must be in (0, 1], got {cfg.cluster_jaccard_threshold}."
        )


def _validate_config(cfg: PreparePfamConfig) -> None:
    """Validates sequence, model, split, runtime, and clustering settings.

    Args:
        cfg: Pfam dataset preparation configuration to validate.

    Raises:
        ValueError: If length bounds, family counts, split sizes, thread count,
            timeout, or clustering parameters are invalid.
    """
    if cfg.min_seq_len < 1 or cfg.min_seq_len > cfg.max_seq_len:
        raise ValueError(f"Invalid sequence length bounds: {cfg.min_seq_len}..{cfg.max_seq_len}.")
    if cfg.min_model_len < 1 or cfg.min_model_len > cfg.max_model_len:
        raise ValueError(f"Invalid model length bounds: {cfg.min_model_len}..{cfg.max_model_len}.")
    batch.select_bucket(cfg.max_seq_len + 2, cfg.buckets)
    if cfg.num_families < 1 or cfg.max_per_family < 1:
        raise ValueError("num_families and max_per_family must be >= 1.")
    if cfg.val_per_family < 0 or cfg.test_per_family < 0:
        raise ValueError("val_per_family and test_per_family must be >= 0.")
    if cfg.threads < 1 or not math.isfinite(cfg.http_timeout_s) or cfg.http_timeout_s <= 0.0:
        raise ValueError(f"Invalid threads={cfg.threads} or http_timeout_s={cfg.http_timeout_s}.")
    _validate_tm_and_cluster_config(cfg)


def _print_summary(
    console: rich.console.Console,
    split_frames: Sequence[tuple[str, pd.DataFrame]],
    selected: Sequence[SelectedFamily],
    *,
    rejected_tm_count: int,
    backend: ClusterBackend,
    output_dir: pathlib.Path,
) -> None:
    """Prints split statistics and top selected soluble families to console.

    Args:
        console: Console used for formatted summary output.
        split_frames: Named split DataFrames in display order.
        selected: Final selected soluble Pfam families.
        rejected_tm_count: Number of candidate families rejected by the
            transmembrane-helix screen.
        backend: Clustering backend used for cross-family deduplication.
        output_dir: Directory where the prepared dataset files were written.
    """
    prepare_common.print_split_summary(
        console, f"Pfam {PFAM_RELEASE} Domain Dataset Summary ({output_dir})", split_frames
    )
    top_preview = ", ".join(f"{fam.pfam_acc} ({fam.total_valid_count:,})" for fam in selected[:5])
    console.print(
        f"Selected {len(selected)} soluble globular Domain families "
        f"(rejected {rejected_tm_count} TM-helix candidates; backend={backend.value}). "
        f"Top: {top_preview}"
    )


def prepare_pfam_dataset(cfg: PreparePfamConfig) -> data_source.DatasetMetadata:
    """Runs the streaming Pfam-A globular domain preparation pipeline.

    Streams HMM metadata and domain-trimmed sequences, screens out
    transmembrane-helix families, clusters remaining sequences, builds
    leakage-free splits, and writes Parquet and metadata outputs.

    Args:
        cfg: Configuration controlling input sources, filtering thresholds,
            clustering backend, split sizes, and output directory.

    Returns:
        Saved metadata describing the prepared dataset splits and families.

    Raises:
        ValueError: If configuration validation fails, no eligible globular
            Pfam-A Domain families match the HMM filters, or no canonical
            sequences remain after filtering.
    """
    _validate_config(cfg)
    console = rich.console.Console()
    backend = pfam_cluster.resolve_cluster_backend(cfg.cluster_backend, console)
    hmm_lines = pfam_stream.iter_text_source(
        cfg.hmm_dat_path, cfg.hmm_dat_url, timeout_s=cfg.http_timeout_s
    )
    eligible = parse_pfam_hmm_dat(
        hmm_lines, min_model_len=cfg.min_model_len, max_model_len=cfg.max_model_len
    )
    if not eligible:
        raise ValueError("No eligible globular Pfam-A Domain families matched the HMM filters.")

    fasta_lines = pfam_stream.iter_text_source(
        cfg.fasta_path, cfg.fasta_url, timeout_s=cfg.http_timeout_s
    )
    candidates = select_top_pfam_families(
        iter_pfam_fasta_records(fasta_lines, eligible_families=eligible),
        num_families=cfg.num_families + cfg.tm_candidate_buffer,
        max_per_family=cfg.max_per_family,
        min_seq_len=cfg.min_seq_len,
        max_seq_len=cfg.max_seq_len,
        seed=cfg.seed,
    )
    passing, rejected_tm = filter_tm_families(
        candidates,
        num_families=cfg.num_families,
        tm_window=cfg.tm_window,
        tm_kd_threshold=cfg.tm_kd_threshold,
        max_tm_family_frac=cfg.max_tm_family_frac,
    )
    if len(passing) < cfg.num_families and rejected_tm:
        logger.warning(
            "TM-helix screen exhausted candidate buffer: rejected %d candidates, "
            "only %d/%d soluble families remained.",
            len(rejected_tm),
            len(passing),
            cfg.num_families,
        )
    else:
        logger.info(
            "TM-helix screen rejected %d candidate families (kept %d/%d).",
            len(rejected_tm),
            len(passing),
            cfg.num_families,
        )
    selected = pfam_stream.dedupe_families_globally(passing)
    if not selected:
        raise ValueError("No canonical Pfam-A sequences matched the configured filters.")

    clusters = (
        pfam_cluster.cluster_families_mmseqs(
            selected,
            work_dir=cfg.work_dir,
            min_seq_id=cfg.mmseqs_min_seq_id,
            coverage=cfg.mmseqs_cov,
            threads=cfg.threads,
        )
        if backend is ClusterBackend.MMSEQS
        else pfam_cluster.cluster_families_kmer(
            selected,
            kmer_size=cfg.kmer_size,
            jaccard_threshold=cfg.cluster_jaccard_threshold,
            threads=cfg.threads,
        )
    )
    train_rows, val_rows, test_rows = pfam_cluster.split_clusters(
        clusters,
        num_families=len(selected),
        val_per_family=cfg.val_per_family,
        test_per_family=cfg.test_per_family,
        seed=cfg.seed,
    )
    train_df = pd.DataFrame(train_rows) if train_rows else prepare_common.empty_split_frame()
    val_df = pd.DataFrame(val_rows) if val_rows else prepare_common.empty_split_frame()
    test_df = pd.DataFrame(test_rows) if test_rows else prepare_common.empty_split_frame()
    metadata = prepare_common.write_prepared_dataset(
        train_df,
        val_df,
        test_df,
        fold_families=tuple(fam.pfam_acc for fam in selected),
        output_dir=cfg.output_dir,
        threads=cfg.threads,
    )
    _print_summary(
        console,
        (("train", train_df), ("val", val_df), ("test", test_df)),
        selected,
        rejected_tm_count=len(rejected_tm),
        backend=backend,
        output_dir=cfg.output_dir,
    )
    return metadata


def main() -> None:
    """CLI entry point for Pfam-A globular domain dataset preparation."""
    cfg = tyro.cli(PreparePfamConfig, config=(tyro.conf.EnumChoicesFromValues,))
    prepare_pfam_dataset(cfg)


if __name__ == "__main__":
    main()
