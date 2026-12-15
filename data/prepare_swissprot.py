"""UniProt Swiss-Prot download, cleaning, homology clustering, and split preparation.

Builds homology-free ``train.parquet``, ``val.parquet``, ``test.parquet``, and
``metadata.json`` files conforming to ``tinyprot.data.data_source``.
"""

import collections
from collections.abc import Generator, Mapping, Sequence
import contextlib
import dataclasses
import enum
import itertools
import math
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
from typing import Final, Protocol

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyhmmer
import rich.console
import rich.progress
import tyro

from tinyprot import config
from tinyprot.data import batch, data_source, properties, vocab

SWISSPROT_STREAM_URL: Final[str] = (
    "https://rest.uniprot.org/uniprotkb/stream"
    "?query=reviewed:true&format=tsv&fields=accession,sequence,fragment,lineage,xref_pfam"
)

DEFAULT_MIN_SEQ_ID: Final[float] = 0.30
DEFAULT_COVERAGE: Final[float] = 0.80
DEFAULT_COV_MODE: Final[int] = 1
DEFAULT_VAL_SIZE: Final[int] = 4_000
DEFAULT_TEST_SIZE: Final[int] = 4_000
DEFAULT_NUM_FOLD_FAMILIES: Final[int] = 256
DEFAULT_LEAKAGE_MIN_IDENTITY: Final[float] = 0.30
DEFAULT_LEAKAGE_MIN_COVERAGE: Final[float] = 0.80
DEFAULT_THREADS: Final[int] = 4
DEFAULT_HTTP_TIMEOUT: Final[float] = 60.0
_DOWNLOAD_CHUNK_BYTES: Final[int] = 65_536
_PHMMER_EVALUE: Final[float] = 10.0
_MMSEQS_AUDIT_SENSITIVITY: Final[float] = 7.5
_MMSEQS_AUDIT_EVALUE: Final[str] = "1e-3"
_MMSEQS_AUDIT_FORMAT_OUTPUT: Final[str] = "query,target,fident,alnlen,qlen,tlen,qcov,tcov,evalue"
_MIN_MMSEQS_HITS_COLS: Final[int] = 9
_MIN_CLUSTER_TSV_COLS: Final[int] = 2

_COLUMN_ALIASES: Final[dict[str, str]] = {
    "entry": "accession",
    "accession": "accession",
    "sequence": "sequence",
    "fragment": "fragment",
    "taxonomic lineage": "lineage",
    "lineage": "lineage",
    "pfam": "xref_pfam",
    "xref_pfam": "xref_pfam",
}
_REQUIRED_CLEAN_COLUMNS: Final[tuple[str, ...]] = ("accession", "sequence")
_FALSY_FRAGMENT_VALUES: Final[frozenset[str]] = frozenset({"", "false", "0", "no", "none", "nan"})
_PFAM_PATTERN: Final[re.Pattern[str]] = re.compile(r"^PF\d+$")
_LINEAGE_RANK_SUFFIX: Final[re.Pattern[str]] = re.compile(r"\s*\([^)]*\)\s*$")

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


class LeakageAuditBackend(enum.StrEnum):
    """Search backend used for post-split train-vs-eval leakage auditing."""

    AUTO = "auto"
    MMSEQS = "mmseqs"
    PYHMMER = "pyhmmer"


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
    leakage_audit_backend: LeakageAuditBackend = LeakageAuditBackend.AUTO
    leakage_min_identity: float = DEFAULT_LEAKAGE_MIN_IDENTITY
    leakage_min_coverage: float = DEFAULT_LEAKAGE_MIN_COVERAGE
    threads: int = DEFAULT_THREADS
    seed: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class _CleanedRow:
    """Typed cleaned Swiss-Prot row used during split construction."""

    accession: str
    sequence: str
    superkingdom_id: int
    all_pfam_ids: tuple[str, ...]


class _AlignmentLike(Protocol):
    """Minimal alignment interface shared by ``pyhmmer.plan7.Alignment`` and test doubles."""

    @property
    def hmm_length(self) -> int: ...

    @property
    def target_length(self) -> int: ...

    @property
    def hmm_sequence(self) -> str: ...

    @property
    def target_sequence(self) -> str: ...


@dataclasses.dataclass(frozen=True, slots=True)
class SplitTables:
    """Unfinalized ``train``, ``val``, and ``test`` split tables."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


@dataclasses.dataclass(frozen=True, slots=True)
class LeakageAuditResult:
    """Filtered split tables and dropped held-out accessions from leakage auditing."""

    splits: SplitTables
    dropped_val: tuple[str, ...]
    dropped_test: tuple[str, ...]


def download_swissprot_tsv(
    output_path: pathlib.Path,
    *,
    url: str = SWISSPROT_STREAM_URL,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> pathlib.Path:
    """Streams the UniProt Swiss-Prot TSV atomically to ``output_path``.

    Args:
        output_path: Destination path for the downloaded TSV file.
        url: UniProt REST stream URL.
        timeout: HTTP request timeout in seconds.

    Returns:
        Path to the written TSV file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = pathlib.Path(tmp_file.name)
            with (
                httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as response,
                rich.progress.Progress(
                    rich.progress.TextColumn("[bold blue]{task.description}"),
                    rich.progress.BarColumn(),
                    rich.progress.DownloadColumn(),
                    rich.progress.TransferSpeedColumn(),
                    rich.progress.TimeElapsedColumn(),
                ) as progress,
            ):
                response.raise_for_status()
                content_length = response.headers.get("content-length")
                total_bytes = int(content_length) if content_length is not None else None
                task_id = progress.add_task("Downloading Swiss-Prot TSV", total=total_bytes)
                for chunk in response.iter_bytes(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                    tmp_file.write(chunk)
                    progress.update(task_id, advance=len(chunk))
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        tmp_path.replace(output_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
        raise
    return output_path


def _is_missing(value: object) -> bool:
    """Returns whether a tabular cell represents a missing value (None, pd.NA, or NaN)."""
    if value is None or value is pd.NA:
        return True
    return isinstance(value, (float, np.floating)) and math.isnan(float(value))


def _is_fragment(value: object) -> bool:
    """Returns whether a UniProt ``fragment`` cell marks a fragment entry."""
    if _is_missing(value):
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    return str(value).strip().lower() not in _FALSY_FRAGMENT_VALUES


def parse_lineage_superkingdom(lineage: object) -> int:
    """Extracts the ``Superkingdom`` ID from a UniProt taxonomic lineage string."""
    if _is_missing(lineage):
        return int(properties.Superkingdom.NULL)
    text = str(lineage).strip()
    if not text:
        return int(properties.Superkingdom.NULL)

    for raw_token in re.split(r"[,;]", text):
        cleaned = _LINEAGE_RANK_SUFFIX.sub("", raw_token).strip()
        superkingdom_id = properties.parse_superkingdom(cleaned)
        if superkingdom_id != int(properties.Superkingdom.NULL):
            return superkingdom_id
    return int(properties.Superkingdom.NULL)


def parse_pfam_ids(raw_pfam: object) -> list[str]:
    """Parses semicolon-delimited Pfam accessions into a sorted unique list."""
    if _is_missing(raw_pfam):
        return []
    if isinstance(raw_pfam, (list, tuple, np.ndarray)):
        raw_tokens = [str(item) for item in raw_pfam if not _is_missing(item)]
    else:
        raw_tokens = str(raw_pfam).split(";")

    pfams: set[str] = set()
    for token in raw_tokens:
        cleaned = token.strip().upper()
        if cleaned and _PFAM_PATTERN.match(cleaned):
            pfams.add(cleaned)
    return sorted(pfams)


def _normalize_input_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalizes UniProt TSV headers or API field names to canonical column names."""
    sources_by_canonical: dict[str, list[str]] = collections.defaultdict(list)
    rename_map: dict[str, str] = {}
    for col in frame.columns:
        col_name = str(col)
        canonical = _COLUMN_ALIASES.get(col_name.strip().lower())
        if canonical is not None:
            sources_by_canonical[canonical].append(col_name)
            rename_map[col_name] = canonical

    duplicates = {key: cols for key, cols in sources_by_canonical.items() if len(cols) > 1}
    if duplicates:
        raise ValueError(
            f"Input Swiss-Prot table has duplicate columns for canonical fields: {duplicates}."
        )

    normalized = frame.rename(columns=rename_map)
    missing = [col for col in _REQUIRED_CLEAN_COLUMNS if col not in normalized.columns]
    if missing:
        raise ValueError(
            f"Input Swiss-Prot table is missing required columns {missing}; "
            f"found columns {list(frame.columns)}."
        )
    return normalized


def _parse_clean_row(
    raw_acc: object,
    raw_seq: object,
    raw_frag: object,
    raw_lin: object,
    raw_pfam: object,
    *,
    min_seq_len: int,
    max_seq_len: int,
) -> tuple[str, str, int, list[str]] | None:
    """Validates and parses one raw Swiss-Prot row, returning ``None`` if filtered out."""
    if _is_fragment(raw_frag) or _is_missing(raw_acc) or _is_missing(raw_seq):
        return None

    accession = str(raw_acc).strip()
    seq = str(raw_seq).strip().upper()
    if not accession or not (min_seq_len <= len(seq) <= max_seq_len):
        return None
    if not vocab.is_canonical_sequence(seq):
        return None

    return (
        accession,
        seq,
        parse_lineage_superkingdom(raw_lin),
        parse_pfam_ids(raw_pfam),
    )


def clean_swissprot_table(
    frame: pd.DataFrame,
    *,
    min_seq_len: int = config.DEFAULT_DATA_CONFIG.min_seq_len,
    max_seq_len: int = config.DEFAULT_DATA_CONFIG.max_seq_len,
) -> pd.DataFrame:
    """Filters fragments, non-canonical or out-of-range sequences, and exact duplicates.

    When multiple accessions share an identical sequence, keeps the entry with
    the largest number of Pfam annotations, breaking ties by lexicographically
    smallest accession.

    Args:
        frame: Raw Swiss-Prot table (either UniProt TSV headers or field names).
        min_seq_len: Inclusive minimum residue length.
        max_seq_len: Inclusive maximum residue length.

    Returns:
        Cleaned DataFrame with columns ``accession``, ``sequence``,
        ``superkingdom_id``, and ``all_pfam_ids``, sorted by ``accession``.
    """
    if min_seq_len < 1 or min_seq_len > max_seq_len:
        raise ValueError(
            f"Invalid length bounds: min_seq_len={min_seq_len}, max_seq_len={max_seq_len}."
        )

    normalized = _normalize_input_columns(frame)
    num_rows = len(normalized)
    fragments = normalized["fragment"].tolist() if "fragment" in normalized else [None] * num_rows
    lineages = normalized["lineage"].tolist() if "lineage" in normalized else [None] * num_rows
    pfam_cells = (
        normalized["xref_pfam"].tolist() if "xref_pfam" in normalized else [None] * num_rows
    )

    best_by_seq: dict[str, tuple[str, int, list[str]]] = {}
    for raw_acc, raw_seq, raw_frag, raw_lin, raw_pfam in zip(
        normalized["accession"].tolist(),
        normalized["sequence"].tolist(),
        fragments,
        lineages,
        pfam_cells,
        strict=True,
    ):
        parsed = _parse_clean_row(
            raw_acc,
            raw_seq,
            raw_frag,
            raw_lin,
            raw_pfam,
            min_seq_len=min_seq_len,
            max_seq_len=max_seq_len,
        )
        if parsed is None:
            continue
        accession, seq, superkingdom_id, pfam_ids = parsed
        existing = best_by_seq.get(seq)
        if existing is None or (-len(pfam_ids), accession) < (-len(existing[2]), existing[0]):
            best_by_seq[seq] = (accession, superkingdom_id, pfam_ids)

    rows = [
        {
            "accession": acc,
            "sequence": seq,
            "superkingdom_id": sk_id,
            "all_pfam_ids": pfams,
        }
        for seq, (acc, sk_id, pfams) in best_by_seq.items()
    ]
    rows.sort(key=lambda row: str(row["accession"]))
    if not rows:
        return pd.DataFrame(columns=["accession", "sequence", "superkingdom_id", "all_pfam_ids"])
    return pd.DataFrame(rows)


def write_fasta(
    accessions: Sequence[str],
    sequences: Sequence[str],
    output_path: pathlib.Path,
) -> pathlib.Path:
    """Writes protein sequences to a FASTA file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for accession, seq in zip(accessions, sequences, strict=True):
            handle.write(f">{accession}\n{seq}\n")
    return output_path


def load_clusters_tsv(clusters_tsv: pathlib.Path) -> dict[str, str]:
    """Loads a 2-column ``(rep_accession, member_accession)`` cluster TSV.

    Args:
        clusters_tsv: Path to an MMseqs2 ``*_cluster.tsv`` (or compatible) file.

    Returns:
        Dictionary mapping each ``member_accession`` to its ``rep_accession``.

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
    return member_to_rep


def cluster_with_mmseqs(
    fasta_path: pathlib.Path,
    work_dir: pathlib.Path,
    *,
    min_seq_id: float = DEFAULT_MIN_SEQ_ID,
    coverage: float = DEFAULT_COVERAGE,
    cov_mode: int = DEFAULT_COV_MODE,
    threads: int = DEFAULT_THREADS,
) -> dict[str, str]:
    """Clusters protein sequences with ``mmseqs easy-cluster``.

    Args:
        fasta_path: Input FASTA path containing cleaned protein sequences.
        work_dir: Working directory for MMseqs2 outputs and temporary files.
        min_seq_id: Minimum sequence identity threshold (``--min-seq-id``).
        coverage: Minimum alignment coverage fraction (``-c``).
        cov_mode: MMseqs2 coverage mode (``--cov-mode``, default ``1`` for
            target coverage so single-domain entries merge with multi-domain parents).
        threads: Number of CPU threads.

    Returns:
        Dictionary mapping each ``member_accession`` to its cluster representative.

    Raises:
        RuntimeError: If the ``mmseqs`` binary is not on ``PATH`` or fails.
    """
    mmseqs_bin = shutil.which("mmseqs")
    if mmseqs_bin is None:
        raise RuntimeError(
            "MMseqs2 ('mmseqs') was not found on PATH. Install it via:\n"
            "  - conda/mamba: conda install -c bioconda mmseqs2\n"
            "  - Homebrew:    brew install mmseqs2\n"
            "  - Linux x86:   https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz\n"
            "Alternatively, pass a precomputed 2-column TSV via --clusters-tsv."
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = work_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cluster_prefix = work_dir / "clusters"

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
    try:
        # Arguments are constructed strictly from validated local paths and numeric flags.
        subprocess.run(cmd, check=True)  # noqa: S603
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"MMseqs2 easy-cluster failed with exit code {exc.returncode}.") from exc

    clusters_tsv = work_dir / "clusters_cluster.tsv"
    if not clusters_tsv.exists():
        raise RuntimeError(f"Expected MMseqs2 cluster output at {clusters_tsv}, but none found.")
    return load_clusters_tsv(clusters_tsv)


def _compute_stratum_allocations(
    strata_to_clusters: Mapping[tuple[int, int], Sequence[str]],
    sorted_keys: Sequence[tuple[int, int]],
    target_count: int,
    total_available: int,
) -> dict[tuple[int, int], int]:
    """Computes largest-remainder proportional integer quotas across strata."""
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
    return allocations


def _stratified_sample_clusters(
    strata_to_clusters: Mapping[tuple[int, int], Sequence[str]],
    target_count: int,
    rng: np.random.Generator,
) -> tuple[set[str], dict[tuple[int, int], list[str]]]:
    """Draws ``target_count`` clusters proportionally across strata without replacement."""
    total_available = sum(len(members) for members in strata_to_clusters.values())
    if target_count < 0 or target_count > total_available:
        raise ValueError(f"target_count ({target_count}) must be in [0, {total_available}].")

    sorted_keys = sorted(strata_to_clusters)
    if target_count == 0:
        return set(), {key: sorted(strata_to_clusters[key]) for key in sorted_keys}

    allocations = _compute_stratum_allocations(
        strata_to_clusters, sorted_keys, target_count, total_available
    )
    selected: set[str] = set()
    remaining: dict[tuple[int, int], list[str]] = {}
    for key in sorted_keys:
        ordered = sorted(strata_to_clusters[key])
        if not ordered:
            continue
        alloc = allocations[key]
        perm = rng.permutation(len(ordered)).tolist()
        selected.update(ordered[int(idx)] for idx in perm[:alloc])
        left = [ordered[int(idx)] for idx in perm[alloc:]]
        if left:
            remaining[key] = left
    return selected, remaining


def _group_rows_by_cluster(
    cleaned: pd.DataFrame,
    member_to_rep: Mapping[str, str],
) -> dict[str, list[_CleanedRow]]:
    """Groups cleaned sequence rows by their cluster representative ID."""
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
    return clusters


def _select_cluster_rep(cluster_id: str, members: Sequence[_CleanedRow]) -> _CleanedRow:
    """Returns the representative row for ``cluster_id``, falling back deterministically."""
    for member in members:
        if member.accession == cluster_id:
            return member
    return min(members, key=lambda m: (-len(m.all_pfam_ids), m.accession))


def _row_to_split_dict(
    row: _CleanedRow,
    *,
    cluster_id: str,
    cluster_size: int,
) -> dict[str, object]:
    """Converts a typed ``_CleanedRow`` to a split DataFrame record."""
    return {
        "accession": row.accession,
        "sequence": row.sequence,
        "superkingdom_id": row.superkingdom_id,
        "all_pfam_ids": list(row.all_pfam_ids),
        "cluster_id": cluster_id,
        "cluster_size": cluster_size,
    }


def _build_rep_split_frame(
    selected_ids: set[str],
    cluster_reps: Mapping[str, _CleanedRow],
) -> pd.DataFrame:
    """Constructs a 1-representative-per-cluster split DataFrame."""
    selected_pairs = sorted(
        ((cluster_reps[cid], cid) for cid in selected_ids),
        key=lambda pair: pair[0].accession,
    )
    if not selected_pairs:
        return pd.DataFrame(
            columns=[
                "accession",
                "sequence",
                "superkingdom_id",
                "all_pfam_ids",
                "cluster_id",
                "cluster_size",
            ]
        )
    return pd.DataFrame(
        [_row_to_split_dict(rep, cluster_id=cid, cluster_size=1) for rep, cid in selected_pairs]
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
    """Constructs homology-free stratified ``train``, ``val``, and ``test`` splits.

    Each cluster is stratified by ``(length_bucket, superkingdom_id)`` of its
    representative sequence. ``val`` and ``test`` receive 1 representative per
    selected cluster; ``train`` retains all members of all remaining clusters
    along with accurate ``cluster_id`` and ``cluster_size`` columns.

    Args:
        cleaned: Output of ``clean_swissprot_table``.
        member_to_rep: Mapping from member accession to representative accession.
        buckets: Strictly ascending static token-length buckets.
        val_size: Number of clusters to assign to ``val``.
        test_size: Number of clusters to assign to ``test``.
        seed: Random seed for stratified cluster sampling.

    Returns:
        ``SplitTables`` holding ``train``, ``val``, and ``test`` DataFrames.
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

    train_items: list[tuple[_CleanedRow, str, int]] = []
    for cid in sorted(train_clusters):
        members = clusters[cid]
        c_size = len(members)
        train_items.extend((member, cid, c_size) for member in members)
    train_items.sort(key=lambda item: item[0].accession)

    return SplitTables(
        train=pd.DataFrame(
            [
                _row_to_split_dict(member, cluster_id=cid, cluster_size=c_size)
                for member, cid, c_size in train_items
            ]
        ),
        val=_build_rep_split_frame(val_clusters, cluster_reps),
        test=_build_rep_split_frame(test_clusters, cluster_reps),
    )


def _alignment_identity_and_coverage(alignment: _AlignmentLike) -> tuple[float, float]:
    """Computes alignment column identity and shorter-sequence coverage in ``[0, 1]``.

    Uses ``len(alignment.hmm_sequence)`` (total alignment columns including gaps)
    rather than ``len(alignment)`` because ``pyhmmer``'s ``Alignment.__len__``
    returns ``hmm_to - hmm_from`` (off by one and excluding target insertions).
    """
    q_aln = alignment.hmm_sequence
    t_aln = alignment.target_sequence
    if len(q_aln) != len(t_aln):
        raise ValueError(f"Mismatched alignment sequence lengths: {len(q_aln)} vs {len(t_aln)}.")
    aln_cols = len(q_aln)
    min_seq_len = min(alignment.hmm_length, alignment.target_length)
    if aln_cols == 0 or min_seq_len == 0:
        return 0.0, 0.0

    aligned_pairs = 0
    identical_pairs = 0
    for q_ch, t_ch in zip(q_aln, t_aln, strict=True):
        if q_ch.isalpha() and t_ch.isalpha():
            aligned_pairs += 1
            if q_ch.upper() == t_ch.upper():
                identical_pairs += 1

    identity = identical_pairs / aln_cols
    coverage = aligned_pairs / min_seq_len
    return identity, coverage


def _alignment_exceeds_leakage(
    alignment: _AlignmentLike,
    *,
    min_identity: float,
    min_coverage: float,
) -> bool:
    """Returns whether a local ``phmmer`` alignment crosses identity and coverage cutoffs."""
    identity, coverage = _alignment_identity_and_coverage(alignment)
    return identity >= min_identity and coverage >= min_coverage


def _find_leaking_accessions(
    held_out: pd.DataFrame,
    train_block: pyhmmer.easel.DigitalSequenceBlock,
    train_seq_set: frozenset[str],
    alphabet: pyhmmer.easel.Alphabet,
    *,
    min_identity: float,
    min_coverage: float,
    threads: int,
) -> set[str]:
    """Identifies held-out accessions with a leaking local hit in ``train_block``."""
    if held_out.empty or len(train_block) == 0:
        return set()

    leaking: set[str] = set()
    queries: list[pyhmmer.easel.DigitalSequence] = []
    for acc, seq in zip(held_out["accession"].tolist(), held_out["sequence"].tolist(), strict=True):
        acc_str = str(acc)
        seq_str = str(seq)
        if seq_str in train_seq_set:
            leaking.add(acc_str)
            continue
        text_seq = pyhmmer.easel.TextSequence(name=acc_str, sequence=seq_str)
        queries.append(text_seq.digitize(alphabet))

    if not queries:
        return leaking

    for top_hits in pyhmmer.hmmer.phmmer(
        queries,
        train_block,
        cpus=max(1, threads),
        E=_PHMMER_EVALUE,
    ):
        query_name = top_hits.query.name
        if query_name in leaking:
            continue
        for hit in top_hits:
            if any(
                _alignment_exceeds_leakage(
                    domain.alignment,
                    min_identity=min_identity,
                    min_coverage=min_coverage,
                )
                for domain in hit.domains
            ):
                leaking.add(query_name)
                break
    return leaking


def _resolve_leakage_backend(backend: LeakageAuditBackend) -> LeakageAuditBackend:
    """Resolves ``AUTO`` to ``MMSEQS`` when ``mmseqs`` is on PATH, else ``PYHMMER``."""
    if backend is LeakageAuditBackend.AUTO:
        return (
            LeakageAuditBackend.MMSEQS
            if shutil.which("mmseqs") is not None
            else LeakageAuditBackend.PYHMMER
        )
    return backend


@contextlib.contextmanager
def _leakage_audit_dir(work_dir: pathlib.Path | None) -> Generator[pathlib.Path]:
    """Yields a working directory for MMseqs2 leakage auditing."""
    if work_dir is not None:
        audit_dir = work_dir / "leakage_audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        yield audit_dir
        return
    with tempfile.TemporaryDirectory(prefix="tinyprot_leakage_audit_") as tmp_root:
        yield pathlib.Path(tmp_root)


def _parse_mmseqs_leakage_hits(
    hits_tsv: pathlib.Path,
    *,
    min_identity: float,
    min_coverage: float,
) -> set[str]:
    """Parses MMseqs2 ``easy-search`` TSV hits exceeding leakage cutoffs."""
    leaking: set[str] = set()
    with hits_tsv.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split("\t")
            if len(parts) < _MIN_MMSEQS_HITS_COLS:
                raise ValueError(
                    f"Malformed MMseqs2 search line {line_num} in {hits_tsv}: "
                    f"expected at least {_MIN_MMSEQS_HITS_COLS} tab-separated fields, "
                    f"got {len(parts)}."
                )
            query_acc = parts[0].strip()
            fident = float(parts[2])
            qcov = float(parts[6])
            tcov = float(parts[7])
            if fident >= min_identity and max(qcov, tcov) >= min_coverage:
                leaking.add(query_acc)
    return leaking


def _run_mmseqs_leakage_search(
    mmseqs_bin: str,
    audit_dir: pathlib.Path,
    *,
    query_accs: Sequence[str],
    query_seqs: Sequence[str],
    train_accessions: Sequence[str],
    train_sequences: Sequence[str],
    min_identity: float,
    min_coverage: float,
    threads: int,
) -> set[str]:
    """Runs ``mmseqs easy-search`` on held-out queries against ``train`` and parses leaks."""
    train_fasta = write_fasta(train_accessions, train_sequences, audit_dir / "train.fasta")
    held_out_fasta = write_fasta(query_accs, query_seqs, audit_dir / "held_out.fasta")
    hits_tsv = audit_dir / "hits.tsv"
    if hits_tsv.exists():
        hits_tsv.unlink()
    tmp_dir = audit_dir / "tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        mmseqs_bin,
        "easy-search",
        str(held_out_fasta),
        str(train_fasta),
        str(hits_tsv),
        str(tmp_dir),
        "-s",
        str(_MMSEQS_AUDIT_SENSITIVITY),
        "-e",
        _MMSEQS_AUDIT_EVALUE,
        "--min-seq-id",
        str(min_identity),
        "--threads",
        str(max(1, threads)),
        "--format-output",
        _MMSEQS_AUDIT_FORMAT_OUTPUT,
    ]
    try:
        # Arguments are constructed strictly from validated local paths and numeric flags.
        subprocess.run(cmd, check=True)  # noqa: S603
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"MMseqs2 easy-search failed with exit code {exc.returncode}.") from exc
    if not hits_tsv.exists():
        raise RuntimeError(f"Expected MMseqs2 search output at {hits_tsv}, but none found.")
    return _parse_mmseqs_leakage_hits(
        hits_tsv,
        min_identity=min_identity,
        min_coverage=min_coverage,
    )


def _find_leaking_accessions_mmseqs(
    splits: SplitTables,
    train_accessions: Sequence[str],
    train_sequences: Sequence[str],
    train_seq_set: frozenset[str],
    *,
    min_identity: float,
    min_coverage: float,
    threads: int,
    work_dir: pathlib.Path | None,
) -> tuple[set[str], set[str]]:
    """Identifies leaking ``val`` and ``test`` accessions via ``mmseqs easy-search``."""
    mmseqs_bin = shutil.which("mmseqs")
    if mmseqs_bin is None:
        raise RuntimeError(
            "MMseqs2 ('mmseqs') was not found on PATH for leakage auditing. Install MMseqs2 "
            "or pass --leakage-audit-backend pyhmmer."
        )

    val_accs = [str(acc) for acc in splits.val["accession"].tolist()]
    val_seqs = [str(seq) for seq in splits.val["sequence"].tolist()]
    test_accs = [str(acc) for acc in splits.test["accession"].tolist()]
    test_seqs = [str(seq) for seq in splits.test["sequence"].tolist()]

    leaking: set[str] = set()
    query_accs: list[str] = []
    query_seqs: list[str] = []
    for acc, seq in itertools.chain(
        zip(val_accs, val_seqs, strict=True),
        zip(test_accs, test_seqs, strict=True),
    ):
        if seq in train_seq_set:
            leaking.add(acc)
        else:
            query_accs.append(acc)
            query_seqs.append(seq)

    if query_accs:
        with _leakage_audit_dir(work_dir) as audit_dir:
            leaking.update(
                _run_mmseqs_leakage_search(
                    mmseqs_bin,
                    audit_dir,
                    query_accs=query_accs,
                    query_seqs=query_seqs,
                    train_accessions=train_accessions,
                    train_sequences=train_sequences,
                    min_identity=min_identity,
                    min_coverage=min_coverage,
                    threads=threads,
                )
            )

    return leaking & set(val_accs), leaking & set(test_accs)


def _find_leaking_accessions_pyhmmer(
    splits: SplitTables,
    train_accessions: Sequence[str],
    train_sequences: Sequence[str],
    train_seq_set: frozenset[str],
    *,
    min_identity: float,
    min_coverage: float,
    threads: int,
) -> tuple[set[str], set[str]]:
    """Identifies leaking ``val`` and ``test`` accessions via ``pyhmmer.hmmer.phmmer``."""
    alphabet: pyhmmer.easel.Alphabet = pyhmmer.easel.Alphabet.amino()
    train_block: pyhmmer.easel.DigitalSequenceBlock = pyhmmer.easel.DigitalSequenceBlock(
        alphabet,
        [
            pyhmmer.easel.TextSequence(name=acc, sequence=seq).digitize(alphabet)
            for acc, seq in zip(train_accessions, train_sequences, strict=True)
        ],
    )
    dropped_val = _find_leaking_accessions(
        splits.val,
        train_block,
        train_seq_set,
        alphabet,
        min_identity=min_identity,
        min_coverage=min_coverage,
        threads=threads,
    )
    dropped_test = _find_leaking_accessions(
        splits.test,
        train_block,
        train_seq_set,
        alphabet,
        min_identity=min_identity,
        min_coverage=min_coverage,
        threads=threads,
    )
    return dropped_val, dropped_test


def audit_split_leakage(
    splits: SplitTables,
    *,
    min_identity: float = DEFAULT_LEAKAGE_MIN_IDENTITY,
    min_coverage: float = DEFAULT_LEAKAGE_MIN_COVERAGE,
    threads: int = DEFAULT_THREADS,
    backend: LeakageAuditBackend = LeakageAuditBackend.AUTO,
    work_dir: pathlib.Path | None = None,
) -> LeakageAuditResult:
    """Audits ``val`` and ``test`` against ``train`` for sequence leakage.

    Drops any held-out sequence with an exact match in ``train`` or a local hit
    exceeding ``min_identity`` and ``min_coverage`` (using ``mmseqs easy-search``
    with sensitivity ``7.5`` when available, or ``pyhmmer.hmmer.phmmer``).

    Args:
        splits: Split tables to audit.
        min_identity: Identity threshold for flagging a leak.
        min_coverage: Shorter-sequence alignment coverage threshold.
        threads: Number of CPU threads for the search backend.
        backend: Search backend (``AUTO`` prefers ``MMSEQS`` if on PATH, else
            ``PYHMMER``).
        work_dir: Optional working directory for MMseqs2 temporary search files
            (uses ``work_dir / "leakage_audit"`` when provided, else a temp dir).

    Returns:
        ``LeakageAuditResult`` with filtered splits and dropped accession tuples.
    """
    if splits.train.empty:
        return LeakageAuditResult(splits=splits, dropped_val=(), dropped_test=())

    train_accessions = [str(acc) for acc in splits.train["accession"].tolist()]
    train_sequences = [str(seq) for seq in splits.train["sequence"].tolist()]
    train_seq_set = frozenset(train_sequences)

    resolved_backend = _resolve_leakage_backend(backend)
    if resolved_backend is LeakageAuditBackend.MMSEQS:
        dropped_val, dropped_test = _find_leaking_accessions_mmseqs(
            splits,
            train_accessions,
            train_sequences,
            train_seq_set,
            min_identity=min_identity,
            min_coverage=min_coverage,
            threads=threads,
            work_dir=work_dir,
        )
    elif resolved_backend is LeakageAuditBackend.PYHMMER:
        dropped_val, dropped_test = _find_leaking_accessions_pyhmmer(
            splits,
            train_accessions,
            train_sequences,
            train_seq_set,
            min_identity=min_identity,
            min_coverage=min_coverage,
            threads=threads,
        )
    else:
        raise ValueError(f"Unsupported leakage audit backend: {resolved_backend!r}.")

    filtered_val = (
        splits.val.loc[~splits.val["accession"].isin(dropped_val)].reset_index(drop=True)
        if dropped_val
        else splits.val.reset_index(drop=True)
    )
    filtered_test = (
        splits.test.loc[~splits.test["accession"].isin(dropped_test)].reset_index(drop=True)
        if dropped_test
        else splits.test.reset_index(drop=True)
    )

    return LeakageAuditResult(
        splits=SplitTables(
            train=splits.train.reset_index(drop=True),
            val=filtered_val,
            test=filtered_test,
        ),
        dropped_val=tuple(sorted(dropped_val)),
        dropped_test=tuple(sorted(dropped_test)),
    )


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
    best_id: int | None = None
    for pfam_id in pfam_ids:
        mapped = pfam_to_id.get(pfam_id)
        if mapped is not None and (best_id is None or mapped > best_id):
            best_id = mapped
    if best_id is not None:
        return best_id
    return data_source.FOLD_FAMILY_OTHER_ID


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
    safe_stds = tuple(float(val) if val > 0.0 else 1.0 for val in stds.tolist())
    return properties.PropertyStats(
        mean=tuple(float(val) for val in means.tolist()),
        std=safe_stds,
    )


def _write_split_parquet(
    frame: pd.DataFrame,
    raw_props: np.ndarray,
    pfam_to_id: Mapping[str, int],
    output_path: pathlib.Path,
) -> None:
    """Writes a finalized split table to Parquet with exact schema and dtypes."""
    pfam_lists = [list(cell) for cell in frame["all_pfam_ids"].tolist()]
    fold_family_ids = [assign_fold_family_id(pfams, pfam_to_id) for pfams in pfam_lists]

    columns: dict[str, object] = {
        "accession": [str(x) for x in frame["accession"].tolist()],
        "sequence": [str(x) for x in frame["sequence"].tolist()],
        "superkingdom_id": [int(x) for x in frame["superkingdom_id"].tolist()],
        "fold_family_id": fold_family_ids,
        "cluster_id": [str(x) for x in frame["cluster_id"].tolist()],
        "cluster_size": [int(x) for x in frame["cluster_size"].tolist()],
        "all_pfam_ids": pfam_lists,
    }
    for col_idx, prop_name in enumerate(properties.CONT_PROPERTY_NAMES):
        columns[prop_name] = raw_props[:, col_idx].astype(np.float32)

    table = pa.table(columns, schema=_PARQUET_SCHEMA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path)


def finalize_and_write_splits(
    splits: SplitTables,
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
    train_pfam_lists = [list(cell) for cell in splits.train["all_pfam_ids"].tolist()]
    train_cluster_ids = [str(cid) for cid in splits.train["cluster_id"].tolist()]
    fold_families = fit_fold_families(
        train_pfam_lists,
        train_cluster_ids,
        num_fold_families=num_fold_families,
    )
    pfam_to_id = {
        pfam_id: data_source.FOLD_FAMILY_OFFSET + idx for idx, pfam_id in enumerate(fold_families)
    }

    train_props = _compute_split_properties([str(s) for s in splits.train["sequence"].tolist()])
    val_props = _compute_split_properties([str(s) for s in splits.val["sequence"].tolist()])
    test_props = _compute_split_properties([str(s) for s in splits.test["sequence"].tolist()])
    property_stats = fit_property_stats(train_props)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_split_parquet(splits.train, train_props, pfam_to_id, output_dir / "train.parquet")
    _write_split_parquet(splits.val, val_props, pfam_to_id, output_dir / "val.parquet")
    _write_split_parquet(splits.test, test_props, pfam_to_id, output_dir / "test.parquet")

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
        raw_frame,
        min_seq_len=cfg.min_seq_len,
        max_seq_len=cfg.max_seq_len,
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
        splits,
        cfg.output_dir,
        num_fold_families=cfg.num_fold_families,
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
