"""Shared Parquet I/O, property computation, and min-hash helpers for dataset prep."""

from collections.abc import Mapping, Sequence
import concurrent.futures
import hashlib
import heapq
import multiprocessing
import pathlib
from typing import Final

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import rich.console
import rich.table

from tinyprot.data import data_source, properties

PARALLEL_PROP_MIN_ROWS: Final = 2_000
PROP_CHUNK_SIZE: Final = 4_096

PARQUET_SCHEMA: Final = pa.schema(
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


def hash_key(seed: int, text: str) -> int:
    """Computes a deterministic unsigned 64-bit blake2b key.

    Args:
        seed: Integer salt prepended to the hashed text.
        text: Input string to hash.

    Returns:
        Unsigned 64-bit integer digest.
    """
    digest = hashlib.blake2b(f"{seed}:{text}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def update_minhash_reservoir(
    heap: list[tuple[int, str]],
    in_heap_acc: dict[str, str],
    *,
    neg_key: int,
    acc: str,
    seq: str,
    capacity: int,
) -> None:
    """Updates a bounded sequence-keyed min-hash reservoir in place.

    Retains up to the configured capacity of unique sequences with the smallest
    hash keys (stored negated in a min-heap) and keeps the lexicographically
    smallest accession for duplicate sequences.

    Args:
        heap: Min-heap of negated hash key and sequence pairs updated in place.
        in_heap_acc: Mapping from retained sequence to its best accession,
            updated in place.
        neg_key: Negated hash key of the candidate sequence.
        acc: Candidate sequence accession.
        seq: Candidate amino acid sequence.
        capacity: Maximum number of unique sequences to keep in the reservoir.
    """
    if capacity <= 0:
        return
    if len(heap) == capacity and neg_key < heap[0][0]:
        return
    if seq in in_heap_acc:
        in_heap_acc[seq] = min(in_heap_acc[seq], acc)
    elif len(heap) < capacity:
        heapq.heappush(heap, (neg_key, seq))
        in_heap_acc[seq] = acc
    elif neg_key > heap[0][0]:
        _, evicted = heapq.heapreplace(heap, (neg_key, seq))
        del in_heap_acc[evicted]
        in_heap_acc[seq] = acc


def sorted_minhash_records(
    heap: Sequence[tuple[int, str]],
    in_heap_acc: Mapping[str, str],
) -> tuple[tuple[str, str], ...]:
    """Returns reservoir accession-sequence pairs sorted by ascending hash key.

    Args:
        heap: Collection of negated hash key and sequence pairs from a min-hash
            reservoir.
        in_heap_acc: Mapping from each retained sequence to its chosen
            accession.

    Returns:
        Tuple of accession and sequence pairs sorted by ascending hash key and
        accession.
    """
    return tuple(
        (in_heap_acc[seq], seq)
        for _, seq in sorted(heap, key=lambda entry: (-entry[0], in_heap_acc[entry[1]]))
    )


def empty_split_frame() -> pd.DataFrame:
    """Returns an empty DataFrame with the required Parquet split columns."""
    return pd.DataFrame(columns=list(data_source.REQUIRED_PARQUET_COLUMNS))


def compute_properties_parallel(
    sequences: Sequence[str],
    *,
    threads: int = 1,
    parallel_min_rows: int = PARALLEL_PROP_MIN_ROWS,
    chunk_size: int = PROP_CHUNK_SIZE,
) -> np.ndarray:
    """Computes the six continuous properties for sequences as float32.

    Uses a spawn process pool when threads exceeds 1 and the sequence count
    meets the parallel threshold, avoiding fork issues with multithreaded
    runtimes.

    Args:
        sequences: Canonical uppercase amino acid sequences.
        threads: Maximum worker processes for parallel computation.
        parallel_min_rows: Minimum sequence count required to spawn workers.
        chunk_size: Number of sequences per worker task chunk.

    Returns:
        2D float32 array of shape (len(sequences), 6) containing raw continuous
        properties.
    """
    if not sequences:
        return np.empty((0, properties.NUM_CONT_PROPERTIES), dtype=np.float32)
    if threads <= 1 or len(sequences) < parallel_min_rows:
        return properties.compute_properties_chunk(sequences)
    chunks = [tuple(sequences[i : i + chunk_size]) for i in range(0, len(sequences), chunk_size)]
    mp_ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=threads, mp_context=mp_ctx) as pool:
        return np.concatenate(list(pool.map(properties.compute_properties_chunk, chunks)), axis=0)


def ensure_split_properties(
    frame: pd.DataFrame,
    *,
    threads: int = 1,
    parallel_min_rows: int = PARALLEL_PROP_MIN_ROWS,
    chunk_size: int = PROP_CHUNK_SIZE,
) -> np.ndarray:
    """Returns float32 properties for a split, reusing finite precomputed rows.

    Args:
        frame: Split table containing a sequence column and optional precomputed
            property columns.
        threads: Maximum worker processes for computing missing property rows.
        parallel_min_rows: Minimum rows to compute before spawning worker
            processes.
        chunk_size: Number of sequences per parallel worker chunk.

    Returns:
        2D float32 array of raw continuous properties aligned with frame rows.
    """
    if frame.empty:
        return np.empty((0, properties.NUM_CONT_PROPERTIES), dtype=np.float32)
    seqs = frame["sequence"].astype(str).tolist()
    if not all(col in frame.columns for col in properties.CONT_PROPERTY_NAMES):
        return compute_properties_parallel(
            seqs,
            threads=threads,
            parallel_min_rows=parallel_min_rows,
            chunk_size=chunk_size,
        )
    props = frame[list(properties.CONT_PROPERTY_NAMES)].to_numpy(dtype=np.float32, copy=True)
    missing = np.flatnonzero(~np.all(np.isfinite(props), axis=1))
    if missing.size > 0:
        target = [seqs[int(i)] for i in missing.tolist()]
        props[missing] = compute_properties_parallel(
            target,
            threads=threads,
            parallel_min_rows=parallel_min_rows,
            chunk_size=chunk_size,
        )
    return props


def fit_property_stats(train_props: np.ndarray) -> properties.PropertyStats:
    """Fits z-score normalization statistics strictly on training properties.

    Any constant property (zero standard deviation) falls back to a standard
    deviation of 1.0 so z-scoring maps it cleanly to 0.0.

    Args:
        train_props: 2D array of raw training properties with six columns.

    Returns:
        Per-property mean and positive standard deviation statistics.

    Raises:
        ValueError: If the array shape does not have six columns or has zero
            rows.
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


def write_split_parquet(
    frame: pd.DataFrame,
    raw_props: np.ndarray,
    output_path: pathlib.Path,
) -> None:
    """Writes a finalized split table and property matrix to Parquet.

    Args:
        frame: Split table containing required sequence and metadata columns.
        raw_props: 2D float32 matrix of continuous properties aligned with the
            split rows.
        output_path: Destination Parquet file path.
    """
    arrays: list[object] = [
        frame["accession"].astype(str).tolist(),
        frame["sequence"].astype(str).tolist(),
        frame["superkingdom_id"].to_numpy(dtype=np.int32),
        frame["fold_family_id"].to_numpy(dtype=np.int32),
        frame["cluster_id"].astype(str).tolist(),
        frame["cluster_size"].to_numpy(dtype=np.int32),
        [list(data_source.parse_pfam_list(cell)) for cell in frame["all_pfam_ids"].tolist()],
        *[raw_props[:, i].astype(np.float32) for i in range(properties.NUM_CONT_PROPERTIES)],
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_arrays(arrays, schema=PARQUET_SCHEMA), output_path)


def write_prepared_dataset(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    *,
    fold_families: Sequence[str],
    output_dir: pathlib.Path,
    threads: int = 1,
) -> data_source.DatasetMetadata:
    """Computes split properties, fits train stats, and writes dataset files.

    Args:
        train_frame: Finalized training split table.
        val_frame: Finalized validation split table.
        test_frame: Finalized test split table.
        fold_families: Ordered Pfam accessions forming the fold-family
            vocabulary.
        output_dir: Directory where split Parquet files and metadata JSON are
            written.
        threads: Maximum worker processes for continuous property computation.

    Returns:
        Saved dataset metadata fitted on the training split.
    """
    split_frames = (("train", train_frame), ("val", val_frame), ("test", test_frame))
    props = {name: ensure_split_properties(frame, threads=threads) for name, frame in split_frames}
    metadata = data_source.DatasetMetadata(
        property_stats=fit_property_stats(props["train"]),
        fold_families=tuple(fold_families),
        num_train=len(train_frame),
        num_val=len(val_frame),
        num_test=len(test_frame),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in split_frames:
        write_split_parquet(frame, props[name], output_dir / f"{name}.parquet")
    metadata.save_json(output_dir / "metadata.json")
    return metadata


def print_split_summary(
    console: rich.console.Console,
    title: str,
    split_frames: Sequence[tuple[str, pd.DataFrame]],
) -> None:
    """Prints a summary table of split counts, families, clusters, and lengths.

    Args:
        console: Console used to render the formatted table.
        title: Title displayed above the summary table.
        split_frames: Sequence of split name and table pairs to summarize.
    """
    table = rich.table.Table(title=title)
    table.add_column("Split", style="bold")
    table.add_column("Sequences", justify="right")
    table.add_column("Families", justify="right")
    table.add_column("Clusters", justify="right")
    table.add_column("Length Range", justify="right")
    for name, frame in split_frames:
        if frame.empty:
            table.add_row(name, "0", "0", "0", "-")
        else:
            seqs = frame["sequence"].astype(str).tolist()
            table.add_row(
                name,
                f"{len(frame):,}",
                f"{frame['fold_family_id'].nunique():,}",
                f"{frame['cluster_id'].nunique():,}",
                f"{min(map(len, seqs))}..{max(map(len, seqs))}",
            )
    console.print(table)
