"""MMseqs2 homology clustering and stratified split construction."""

import collections
from collections.abc import Mapping, Sequence
import dataclasses
import math
import pathlib
import shutil
import subprocess
from typing import Final

import immutabledict
import numpy as np
import pandas as pd

from tinyprot import config
from tinyprot.data import batch

DEFAULT_MIN_SEQ_ID: Final = 0.30
DEFAULT_COVERAGE: Final = 0.80
DEFAULT_COV_MODE: Final = 1
DEFAULT_VAL_SIZE: Final = 4_000
DEFAULT_TEST_SIZE: Final = 4_000
DEFAULT_THREADS: Final = 4

_MIN_CLUSTER_TSV_COLS: Final = 2
_SPLIT_COLUMNS: Final = (
    "accession",
    "sequence",
    "superkingdom_id",
    "all_pfam_ids",
    "cluster_id",
    "cluster_size",
)
_MMSEQS_CLUSTER_MISSING_MSG: Final = (
    "MMseqs2 ('mmseqs') was not found on PATH. Install it via:\n"
    "  - conda/mamba: conda install -c bioconda mmseqs2\n"
    "  - Homebrew:    brew install mmseqs2\n"
    "  - Linux x86:   https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz\n"
    "Alternatively, pass a precomputed 2-column TSV via --clusters-tsv."
)


@dataclasses.dataclass(frozen=True, slots=True)
class SplitTables:
    """Unfinalized train, validation, and test split tables."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


@dataclasses.dataclass(frozen=True, slots=True)
class _CleanedRow:
    """Typed cleaned Swiss-Prot row used during split construction."""

    accession: str
    sequence: str
    superkingdom_id: int
    all_pfam_ids: tuple[str, ...]


def require_mmseqs_bin(error_message: str) -> str:
    """Returns the mmseqs executable path or raises RuntimeError.

    Args:
        error_message: Error message raised when mmseqs is missing from PATH.

    Returns:
        Resolved path to the mmseqs executable.

    Raises:
        RuntimeError: If the mmseqs binary is not found on PATH.
    """
    mmseqs_bin = shutil.which("mmseqs")
    if mmseqs_bin is None:
        raise RuntimeError(error_message)
    return mmseqs_bin


def run_mmseqs(
    cmd: Sequence[str],
    *,
    subcommand: str,
    expected_output: pathlib.Path,
    output_label: str,
) -> None:
    """Runs an MMseqs2 subcommand and checks that its output file exists.

    Args:
        cmd: Full command-line argument sequence to invoke.
        subcommand: MMseqs2 subcommand name included in failure diagnostics.
        expected_output: File path expected to exist after successful execution.
        output_label: Short description of the expected output file for error
            messages.

    Raises:
        RuntimeError: If the subprocess exits with a non-zero status or the
            expected output file is missing.
    """
    try:
        # Arguments are constructed strictly from validated local paths and numeric flags.
        subprocess.run(cmd, check=True)  # noqa: S603
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"MMseqs2 {subcommand} failed with exit code {exc.returncode}.") from exc
    if not expected_output.exists():
        raise RuntimeError(
            f"Expected MMseqs2 {output_label} output at {expected_output}, but none found."
        )


def load_clusters_tsv(clusters_tsv: pathlib.Path) -> immutabledict.immutabledict[str, str]:
    """Loads a two-column representative-to-member cluster TSV.

    Args:
        clusters_tsv: Path to an MMseqs2 cluster TSV file (or compatible
            two-column file with representative and member accessions).

    Returns:
        Immutable mapping from each member accession to its representative
        accession.

    Raises:
        ValueError: If a non-empty line is malformed or assigns conflicting
            representatives to the same member accession.
    """
    member_to_rep: dict[str, str] = {}
    with clusters_tsv.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split("\t")
            if len(parts) < _MIN_CLUSTER_TSV_COLS:
                raise ValueError(
                    f"Malformed cluster TSV line {line_num} in {clusters_tsv}: "
                    f"expected at least 2 tab-separated fields, got {len(parts)}."
                )
            rep_acc = parts[0].strip()
            member_acc = parts[1].strip()
            if not rep_acc or not member_acc:
                raise ValueError(
                    f"Empty accession on line {line_num} in {clusters_tsv}: {raw_line!r}."
                )
            prev_rep = member_to_rep.get(member_acc)
            if prev_rep is not None and prev_rep != rep_acc:
                raise ValueError(
                    f"Conflicting clusters for member {member_acc!r}: {prev_rep!r} vs {rep_acc!r}."
                )
            member_to_rep[member_acc] = rep_acc
    return immutabledict.immutabledict(member_to_rep)


def cluster_with_mmseqs(
    fasta_path: pathlib.Path,
    work_dir: pathlib.Path,
    *,
    min_seq_id: float = DEFAULT_MIN_SEQ_ID,
    coverage: float = DEFAULT_COVERAGE,
    cov_mode: int = DEFAULT_COV_MODE,
    threads: int = DEFAULT_THREADS,
) -> immutabledict.immutabledict[str, str]:
    """Clusters protein sequences with MMseqs2 easy-cluster.

    Args:
        fasta_path: Input FASTA path containing cleaned protein sequences.
        work_dir: Working directory for MMseqs2 outputs and temporary files.
        min_seq_id: Minimum sequence identity threshold (--min-seq-id).
        coverage: Minimum alignment coverage fraction (-c).
        cov_mode: MMseqs2 coverage mode (--cov-mode, default 1 for target
            coverage so single-domain entries merge with multi-domain parents).
        threads: Number of CPU threads.

    Returns:
        Immutable mapping from each member accession to its cluster
        representative.

    Raises:
        RuntimeError: If the mmseqs binary is not on PATH or fails.
    """
    mmseqs_bin = require_mmseqs_bin(_MMSEQS_CLUSTER_MISSING_MSG)
    tmp_dir = work_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cluster_prefix = work_dir / "clusters"
    clusters_tsv = work_dir / "clusters_cluster.tsv"

    cmd = [
        mmseqs_bin,
        "easy-cluster",
        str(fasta_path),
        str(cluster_prefix),
        str(tmp_dir),
        "--min-seq-id",
        str(min_seq_id),
        "-c",
        str(coverage),
        "--cov-mode",
        str(cov_mode),
        "--threads",
        str(threads),
    ]
    run_mmseqs(
        cmd,
        subcommand="easy-cluster",
        expected_output=clusters_tsv,
        output_label="cluster",
    )
    return load_clusters_tsv(clusters_tsv)


def _compute_stratum_allocations(
    strata_to_clusters: Mapping[tuple[int, int], Sequence[str]],
    sorted_keys: Sequence[tuple[int, int]],
    target_count: int,
    total_available: int,
) -> immutabledict.immutabledict[tuple[int, int], int]:
    """Computes largest-remainder proportional integer quotas across strata.

    Args:
        strata_to_clusters: Mapping from (length bucket, superkingdom) strata to
            available cluster IDs.
        sorted_keys: Deterministically ordered stratum keys.
        target_count: Total number of clusters to allocate across strata.
        total_available: Total number of available clusters across all strata.

    Returns:
        Immutable mapping from each stratum key to its allocated cluster count.
    """
    allocations: dict[tuple[int, int], int] = {}
    remainders: list[tuple[float, tuple[int, int]]] = []
    for key in sorted_keys:
        size = len(strata_to_clusters[key])
        exact_quota = target_count * size / total_available if size > 0 else 0.0
        base_alloc = min(size, math.floor(exact_quota))
        allocations[key] = base_alloc
        if size > base_alloc:
            remainders.append((exact_quota - base_alloc, key))

    leftover = target_count - sum(allocations.values())
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for _, key in remainders[:leftover]:
        allocations[key] += 1
    return immutabledict.immutabledict(allocations)


def _stratified_sample_clusters(
    strata_to_clusters: Mapping[tuple[int, int], Sequence[str]],
    target_count: int,
    rng: np.random.Generator,
) -> tuple[frozenset[str], immutabledict.immutabledict[tuple[int, int], tuple[str, ...]]]:
    """Draws a target number of clusters proportionally across strata.

    Args:
        strata_to_clusters: Mapping from (length bucket, superkingdom) strata to
            available cluster IDs.
        target_count: Number of clusters to sample without replacement.
        rng: Random generator used to permute clusters within each stratum.

    Returns:
        Two-tuple of selected cluster IDs and a mapping of remaining unsampled
        cluster IDs per stratum.

    Raises:
        ValueError: If target_count is negative or exceeds total available
            clusters.
    """
    total_available = sum(len(members) for members in strata_to_clusters.values())
    if target_count < 0 or target_count > total_available:
        raise ValueError(f"target_count ({target_count}) must be in [0, {total_available}].")

    sorted_keys = sorted(strata_to_clusters)
    if target_count == 0:
        return (
            frozenset(),
            immutabledict.immutabledict(
                {key: tuple(sorted(strata_to_clusters[key])) for key in sorted_keys}
            ),
        )

    allocations = _compute_stratum_allocations(
        strata_to_clusters, sorted_keys, target_count, total_available
    )
    selected: set[str] = set()
    remaining: dict[tuple[int, int], tuple[str, ...]] = {}
    for key in sorted_keys:
        ordered = sorted(strata_to_clusters[key])
        if not ordered:
            continue
        alloc = allocations[key]
        perm = rng.permutation(len(ordered)).tolist()
        selected.update(ordered[int(idx)] for idx in perm[:alloc])
        left = tuple(ordered[int(idx)] for idx in perm[alloc:])
        if left:
            remaining[key] = left
    return frozenset(selected), immutabledict.immutabledict(remaining)


def _group_rows_by_cluster(
    cleaned: pd.DataFrame,
    member_to_rep: Mapping[str, str],
) -> immutabledict.immutabledict[str, tuple[_CleanedRow, ...]]:
    """Groups cleaned sequence rows by their cluster representative ID.

    Args:
        cleaned: Cleaned Swiss-Prot table containing accession, sequence,
            superkingdom, and Pfam columns.
        member_to_rep: Mapping from each member accession to its cluster
            representative accession.

    Returns:
        Immutable mapping from cluster representative ID to its member rows.

    Raises:
        ValueError: If any cleaned accession is missing from the cluster
            mapping.
    """
    clusters: dict[str, list[_CleanedRow]] = collections.defaultdict(list)
    missing_accessions: list[str] = []
    for acc, seq, sk_id, pfams in zip(
        cleaned["accession"].tolist(),
        cleaned["sequence"].tolist(),
        cleaned["superkingdom_id"].tolist(),
        cleaned["all_pfam_ids"].tolist(),
        strict=True,
    ):
        accession = str(acc)
        rep_id = member_to_rep.get(accession)
        if rep_id is None:
            missing_accessions.append(accession)
            continue
        clusters[rep_id].append(
            _CleanedRow(
                accession=accession,
                sequence=str(seq),
                superkingdom_id=int(sk_id),
                all_pfam_ids=tuple(str(p) for p in pfams),
            )
        )

    if missing_accessions:
        preview = ", ".join(missing_accessions[:5])
        raise ValueError(
            f"{len(missing_accessions)} cleaned accession(s) missing from cluster mapping "
            f"(first few: {preview})."
        )
    return immutabledict.immutabledict({cid: tuple(rows) for cid, rows in clusters.items()})


def _select_cluster_rep(cluster_id: str, members: Sequence[_CleanedRow]) -> _CleanedRow:
    """Returns the representative row for a cluster."""
    for member in members:
        if member.accession == cluster_id:
            return member
    return min(members, key=lambda m: (-len(m.all_pfam_ids), m.accession))


def _rows_to_split_frame(items: Sequence[tuple[_CleanedRow, str, int]]) -> pd.DataFrame:
    """Builds an accession-sorted split DataFrame from grouped cluster rows."""
    if not items:
        return pd.DataFrame(columns=list(_SPLIT_COLUMNS))
    ordered = sorted(items, key=lambda item: item[0].accession)
    return pd.DataFrame(
        [
            {
                "accession": row.accession,
                "sequence": row.sequence,
                "superkingdom_id": row.superkingdom_id,
                "all_pfam_ids": list(row.all_pfam_ids),
                "cluster_id": cluster_id,
                "cluster_size": cluster_size,
            }
            for row, cluster_id, cluster_size in ordered
        ]
    )


def build_splits(
    cleaned: pd.DataFrame,
    member_to_rep: Mapping[str, str],
    *,
    buckets: Sequence[int] = config.DEFAULT_DATA_CONFIG.buckets,
    val_size: int = DEFAULT_VAL_SIZE,
    test_size: int = DEFAULT_TEST_SIZE,
    seed: int = 0,
) -> SplitTables:
    """Constructs homology-free stratified train, val, and test splits.

    Each cluster is stratified by the length bucket and superkingdom of its
    representative sequence. The validation and test splits receive one
    representative per selected cluster, while the training split retains all
    members of all remaining clusters with accurate cluster_id and cluster_size
    columns.

    Args:
        cleaned: Cleaned Swiss-Prot table with accession, sequence,
            superkingdom, and Pfam columns.
        member_to_rep: Mapping from member accession to representative
            accession.
        buckets: Strictly ascending static token-length buckets.
        val_size: Number of clusters to assign to the validation split.
        test_size: Number of clusters to assign to the test split.
        seed: Random seed for stratified cluster sampling.

    Returns:
        Split tables holding train, val, and test DataFrames.

    Raises:
        ValueError: If split sizes are negative, leave no clusters for train, or
            if any cleaned accession is missing from the cluster mapping.
    """
    if val_size < 0 or test_size < 0:
        raise ValueError(f"val_size ({val_size}) and test_size ({test_size}) must be >= 0.")

    clusters = _group_rows_by_cluster(cleaned, member_to_rep)
    if val_size + test_size >= len(clusters):
        raise ValueError(
            f"Requested val_size ({val_size}) + test_size ({test_size}) must be strictly less "
            f"than total clusters ({len(clusters)}) so train is non-empty."
        )

    cluster_reps: dict[str, _CleanedRow] = {}
    strata_to_clusters: dict[tuple[int, int], list[str]] = collections.defaultdict(list)
    for cluster_id in sorted(clusters):
        rep_row = _select_cluster_rep(cluster_id, clusters[cluster_id])
        cluster_reps[cluster_id] = rep_row
        length_bucket = batch.select_bucket(len(rep_row.sequence) + 2, buckets)
        strata_to_clusters[(length_bucket, rep_row.superkingdom_id)].append(cluster_id)

    rng = np.random.default_rng(seed)
    val_clusters, after_val = _stratified_sample_clusters(strata_to_clusters, val_size, rng)
    test_clusters, after_test = _stratified_sample_clusters(after_val, test_size, rng)
    train_clusters = {cid for members in after_test.values() for cid in members}

    train_items = [
        (member, cid, len(clusters[cid]))
        for cid in sorted(train_clusters)
        for member in clusters[cid]
    ]
    return SplitTables(
        train=_rows_to_split_frame(train_items),
        val=_rows_to_split_frame([(cluster_reps[cid], cid, 1) for cid in val_clusters]),
        test=_rows_to_split_frame([(cluster_reps[cid], cid, 1) for cid in test_clusters]),
    )
