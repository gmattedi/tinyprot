"""Streaming globular protein dataset preparation for tinyprot.

Samples canonical sequences uniformly from the ESM Atlas highquality_clust30
FASTA stream, optionally mixes Pfam-annotated Swiss-Prot rows, deduplicates
across splits, and writes Parquet files alongside metadata.json.
"""

from collections.abc import Iterable, Iterator, Sequence
import concurrent.futures
import dataclasses
import hashlib
import heapq
import math
import multiprocessing
import pathlib
from typing import Final

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import rich.console
import tyro

from tinyprot.data import _swissprot_audit, _swissprot_split, batch, data_source, properties, vocab

ESMATLAS_CLUST30_URL: Final = (
    "https://dl.fbaipublicfiles.com/esmatlas/v0/highquality_clust30/highquality_clust30.fasta"
)
DEFAULT_MIN_SEQ_LEN: Final = 50
DEFAULT_MAX_SEQ_LEN: Final = 254
DEFAULT_BUCKETS: Final = (128, 256)
DEFAULT_TRAIN_GLOBULAR: Final = 1_500_000
DEFAULT_VAL_GLOBULAR: Final = 2_500
DEFAULT_TEST_GLOBULAR: Final = 2_500
DEFAULT_MAX_SWISSPROT_TRAIN: Final = 75_000
DEFAULT_MAX_SWISSPROT_VAL: Final = 500
DEFAULT_MAX_SWISSPROT_TEST: Final = 500

_PARALLEL_PROP_MIN_ROWS: Final = 2_000
_PROP_CHUNK_SIZE: Final = 4_096
_PARQUET_SCHEMA: Final = pa.schema(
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


@dataclasses.dataclass(frozen=True, slots=True)
class PrepareGlobularConfig:
    """CLI configuration for preparing globular protein Parquet splits."""

    output_dir: pathlib.Path = pathlib.Path("data_v02")
    input_fasta: pathlib.Path | None = None
    fasta_url: str = ESMATLAS_CLUST30_URL
    swissprot_dir: pathlib.Path | None = pathlib.Path("data")
    min_seq_len: int = DEFAULT_MIN_SEQ_LEN
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN
    buckets: tuple[int, ...] = DEFAULT_BUCKETS
    train_globular_size: int = DEFAULT_TRAIN_GLOBULAR
    val_globular_size: int = DEFAULT_VAL_GLOBULAR
    test_globular_size: int = DEFAULT_TEST_GLOBULAR
    max_swissprot_train: int = DEFAULT_MAX_SWISSPROT_TRAIN
    max_swissprot_val: int = DEFAULT_MAX_SWISSPROT_VAL
    max_swissprot_test: int = DEFAULT_MAX_SWISSPROT_TEST
    run_leakage_audit: bool = False
    leakage_audit_backend: _swissprot_audit.LeakageAuditBackend = (
        _swissprot_audit.LeakageAuditBackend.AUTO
    )
    work_dir: pathlib.Path = pathlib.Path("data_v02/audit_work")
    threads: int = 4
    http_timeout_s: float = 600.0
    seed: int = 0


def _hash_key(seed: int, text: str) -> int:
    digest = hashlib.blake2b(f"{seed}:{text}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def iter_fasta_records(lines: Iterable[str]) -> Iterator[tuple[str, str]]:
    """Streams accession and uppercase sequence pairs from FASTA lines."""
    current_acc: str | None = None
    seq_parts: list[str] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_acc is not None and seq_parts:
                yield current_acc, "".join(seq_parts).upper()
            current_acc = next(iter(line[1:].strip().split()), None)
            seq_parts = []
        elif current_acc is not None:
            seq_parts.append(line)
    if current_acc is not None and seq_parts:
        yield current_acc, "".join(seq_parts).upper()


def _iter_fasta_source(cfg: PrepareGlobularConfig) -> Iterator[tuple[str, str]]:
    if cfg.input_fasta is not None:
        with cfg.input_fasta.open("r", encoding="utf-8") as handle:
            yield from iter_fasta_records(handle)
        return
    # Lazy import keeps the module importable without the optional data extra.
    import httpx  # noqa: PLC0415

    timeout = httpx.Timeout(connect=30.0, read=cfg.http_timeout_s, write=30.0, pool=30.0)
    with httpx.stream("GET", cfg.fasta_url, follow_redirects=True, timeout=timeout) as resp:
        resp.raise_for_status()
        yield from iter_fasta_records(resp.iter_lines())


def _update_reservoir(
    heap: list[tuple[int, str]],
    in_heap_acc: dict[str, str],
    candidate: tuple[int, str, str],
    total_target: int,
) -> None:
    neg_key, acc, seq = candidate
    if seq in in_heap_acc:
        in_heap_acc[seq] = min(in_heap_acc[seq], acc)
    elif len(heap) < total_target:
        heapq.heappush(heap, (neg_key, seq))
        in_heap_acc[seq] = acc
    elif neg_key > heap[0][0]:
        _, evicted = heapq.heapreplace(heap, (neg_key, seq))
        del in_heap_acc[evicted]
        in_heap_acc[seq] = acc


def sample_globular_fasta(
    records: Iterable[tuple[str, str]],
    *,
    total_target: int,
    min_seq_len: int,
    max_seq_len: int,
    seed: int,
) -> tuple[tuple[str, str], ...]:
    """Uniformly samples unique canonical sequences without replacement via min-hash."""
    if total_target < 0 or min_seq_len < 1 or min_seq_len > max_seq_len:
        raise ValueError(f"Invalid target={total_target} or bounds {min_seq_len}..{max_seq_len}.")
    if total_target == 0:
        return ()
    heap: list[tuple[int, str]] = []
    in_heap_acc: dict[str, str] = {}
    for raw_acc, raw_seq in records:
        acc, seq = raw_acc.strip(), raw_seq.strip().upper()
        if not acc or not (min_seq_len <= len(seq) <= max_seq_len):
            continue
        neg_key = -_hash_key(seed, seq)
        if len(heap) == total_target and neg_key < heap[0][0]:
            continue
        if vocab.is_canonical_sequence(seq):
            _update_reservoir(heap, in_heap_acc, (neg_key, acc, seq), total_target)
    return tuple(
        (in_heap_acc[seq], seq)
        for _, seq in sorted(heap, key=lambda entry: (-entry[0], in_heap_acc[entry[1]]))
    )


def _normalize_pfam_list(raw: object) -> tuple[str, ...]:
    if isinstance(raw, str):
        return tuple(p.strip() for p in raw.split(";") if p.strip())
    items = raw.tolist() if isinstance(raw, np.ndarray) else raw
    if isinstance(items, (list, tuple)):
        return tuple(s for item in items if item is not None and (s := str(item).strip()))
    return ()


def _empty_split_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=list(data_source.REQUIRED_PARQUET_COLUMNS))


def _require_dataframe(obj: object) -> pd.DataFrame:
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"Expected DataFrame, got {type(obj).__name__}.")
    return obj


def load_swissprot_pfam_split(
    parquet_path: pathlib.Path,
    *,
    max_rows: int,
    min_seq_len: int,
    max_seq_len: int,
    seed: int,
) -> pd.DataFrame:
    """Loads Pfam-annotated Swiss-Prot rows prioritizing Top-K fold families."""
    if max_rows < 0:
        raise ValueError(f"max_rows must be >= 0, got {max_rows}.")
    if max_rows == 0:
        return _empty_split_frame()
    frame = pd.read_parquet(parquet_path)
    missing = [col for col in data_source.REQUIRED_PARQUET_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Parquet file {parquet_path} is missing required columns: {missing}.")

    keep_cols = list(data_source.REQUIRED_PARQUET_COLUMNS)
    if all(col in frame.columns for col in properties.CONT_PROPERTY_NAMES):
        keep_cols.extend(properties.CONT_PROPERTY_NAMES)
    seqs = [str(s).strip().upper() for s in frame["sequence"].tolist()]
    pfams = [list(_normalize_pfam_list(x)) for x in frame["all_pfam_ids"].tolist()]
    valid = [
        bool(pf) and min_seq_len <= len(s) <= max_seq_len and vocab.is_canonical_sequence(s)
        for s, pf in zip(seqs, pfams, strict=True)
    ]
    frame["sequence"] = seqs
    frame["all_pfam_ids"] = pfams
    filtered = frame.loc[valid, keep_cols]
    if filtered.empty:
        return _empty_split_frame()
    accs = filtered["accession"].astype(str).tolist()
    fids = filtered["fold_family_id"].astype(int).tolist()
    order = sorted(
        range(len(filtered)),
        key=lambda i: (
            0 if fids[i] >= data_source.FOLD_FAMILY_OFFSET else 1,
            _hash_key(seed, accs[i]),
            accs[i],
        ),
    )
    return _require_dataframe(filtered.iloc[order[:max_rows]].reset_index(drop=True))


def _globular_rows_to_frame(records: Sequence[tuple[str, str]]) -> pd.DataFrame:
    if not records:
        return _empty_split_frame()
    accs, count = [acc for acc, _ in records], len(records)
    return pd.DataFrame(
        {
            "accession": accs,
            "sequence": [seq for _, seq in records],
            "superkingdom_id": np.full(count, int(properties.Superkingdom.NULL), dtype=np.int32),
            "fold_family_id": np.full(count, data_source.FOLD_FAMILY_NULL_ID, dtype=np.int32),
            "cluster_id": accs,
            "cluster_size": np.ones(count, dtype=np.int32),
            "all_pfam_ids": [[] for _ in range(count)],
        }
    )


def _combine_and_dedupe(
    swissprot_frame: pd.DataFrame, globular_frame: pd.DataFrame, excluded: frozenset[str]
) -> pd.DataFrame:
    frames = [f for f in (swissprot_frame, globular_frame) if not f.empty]
    if not frames:
        return _empty_split_frame()
    combined = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
    if excluded:
        combined = combined.loc[~combined["sequence"].isin(excluded)]
    return _require_dataframe(
        combined.drop_duplicates(subset=["sequence"], keep="first").reset_index(drop=True)
    )


def _ensure_properties(
    frame: pd.DataFrame,
    *,
    threads: int,
    parallel_min_rows: int = _PARALLEL_PROP_MIN_ROWS,
    chunk_size: int = _PROP_CHUNK_SIZE,
) -> np.ndarray:
    if frame.empty:
        return np.empty((0, properties.NUM_CONT_PROPERTIES), dtype=np.float32)
    seqs = frame["sequence"].astype(str).tolist()
    props = (
        frame[list(properties.CONT_PROPERTY_NAMES)].to_numpy(dtype=np.float32, copy=True)
        if all(col in frame.columns for col in properties.CONT_PROPERTY_NAMES)
        else np.full((len(seqs), properties.NUM_CONT_PROPERTIES), np.nan, dtype=np.float32)
    )
    missing = np.flatnonzero(~np.all(np.isfinite(props), axis=1))
    if missing.size == 0:
        return props
    target = [seqs[int(i)] for i in missing.tolist()]
    if threads <= 1 or len(target) < parallel_min_rows:
        props[missing] = properties.compute_properties_chunk(target)
    else:
        chunks = [tuple(target[i : i + chunk_size]) for i in range(0, len(target), chunk_size)]
        mp_ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=threads, mp_context=mp_ctx) as pool:
            props[missing] = np.concatenate(
                list(pool.map(properties.compute_properties_chunk, chunks)), axis=0
            )
    return props


def _fit_property_stats(train_props: np.ndarray) -> properties.PropertyStats:
    if train_props.shape[0] == 0:
        raise ValueError("Cannot fit PropertyStats on an empty training split.")
    return properties.PropertyStats(
        mean=tuple(float(v) for v in train_props.mean(axis=0, dtype=np.float64).tolist()),
        std=tuple(
            float(v) if v > 0.0 else 1.0 for v in train_props.std(axis=0, dtype=np.float64).tolist()
        ),
    )


def _write_split_parquet(frame: pd.DataFrame, raw_props: np.ndarray, path: pathlib.Path) -> None:
    arrays: list[object] = [
        frame["accession"].astype(str).tolist(),
        frame["sequence"].astype(str).tolist(),
        frame["superkingdom_id"].to_numpy(dtype=np.int32),
        frame["fold_family_id"].to_numpy(dtype=np.int32),
        frame["cluster_id"].astype(str).tolist(),
        frame["cluster_size"].to_numpy(dtype=np.int32),
        [list(_normalize_pfam_list(x)) for x in frame["all_pfam_ids"].tolist()],
        *[raw_props[:, i].astype(np.float32) for i in range(properties.NUM_CONT_PROPERTIES)],
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_arrays(arrays, schema=_PARQUET_SCHEMA), path)


def _validate_config(cfg: PrepareGlobularConfig) -> None:
    if cfg.min_seq_len < 1 or cfg.min_seq_len > cfg.max_seq_len:
        raise ValueError(f"Invalid length bounds: {cfg.min_seq_len}..{cfg.max_seq_len}.")
    batch.select_bucket(cfg.max_seq_len + 2, cfg.buckets)
    glob_q = (cfg.train_globular_size, cfg.val_globular_size, cfg.test_globular_size)
    sp_q = (cfg.max_swissprot_train, cfg.max_swissprot_val, cfg.max_swissprot_test)
    if min(*glob_q, *sp_q) < 0:
        raise ValueError("All split size quotas must be >= 0.")
    if cfg.threads < 1 or not math.isfinite(cfg.http_timeout_s) or cfg.http_timeout_s <= 0.0:
        raise ValueError(f"Invalid threads={cfg.threads} or http_timeout_s={cfg.http_timeout_s}.")


def _load_swissprot_mix(
    cfg: PrepareGlobularConfig,
) -> tuple[tuple[str, ...], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    if cfg.swissprot_dir is None:
        return (), (_empty_split_frame(), _empty_split_frame(), _empty_split_frame())
    sp = cfg.swissprot_dir
    fams = data_source.DatasetMetadata.load_json(sp / "metadata.json").fold_families
    kw = {"min_seq_len": cfg.min_seq_len, "max_seq_len": cfg.max_seq_len, "seed": cfg.seed}
    return fams, (
        load_swissprot_pfam_split(sp / "train.parquet", max_rows=cfg.max_swissprot_train, **kw),
        load_swissprot_pfam_split(sp / "val.parquet", max_rows=cfg.max_swissprot_val, **kw),
        load_swissprot_pfam_split(sp / "test.parquet", max_rows=cfg.max_swissprot_test, **kw),
    )


def prepare_globular_dataset(cfg: PrepareGlobularConfig) -> data_source.DatasetMetadata:
    """Runs the streaming globular dataset preparation pipeline end-to-end."""
    _validate_config(cfg)
    console = rich.console.Console()
    total = cfg.val_globular_size + cfg.test_globular_size + cfg.train_globular_size
    records = sample_globular_fasta(
        _iter_fasta_source(cfg),
        total_target=total,
        min_seq_len=cfg.min_seq_len,
        max_seq_len=cfg.max_seq_len,
        seed=cfg.seed,
    )
    v_end, t_end = cfg.val_globular_size, cfg.val_globular_size + cfg.test_globular_size
    fold_families, (sp_train, sp_val, sp_test) = _load_swissprot_mix(cfg)

    train_df = _combine_and_dedupe(sp_train, _globular_rows_to_frame(records[t_end:]), frozenset())
    train_seqs = frozenset(train_df["sequence"].astype(str).tolist())
    val_df = _combine_and_dedupe(sp_val, _globular_rows_to_frame(records[:v_end]), train_seqs)
    eval_seen = train_seqs | frozenset(val_df["sequence"].astype(str).tolist())
    test_df = _combine_and_dedupe(sp_test, _globular_rows_to_frame(records[v_end:t_end]), eval_seen)

    splits = _swissprot_split.SplitTables(train=train_df, val=val_df, test=test_df)
    del records, sp_train, sp_val, sp_test, train_df, val_df, test_df, train_seqs, eval_seen
    if cfg.run_leakage_audit:
        audit = _swissprot_audit.audit_split_leakage(
            splits, threads=cfg.threads, backend=cfg.leakage_audit_backend, work_dir=cfg.work_dir
        )
        splits = audit.splits
        console.print(
            f"Audit dropped: val={len(audit.dropped_val)}, test={len(audit.dropped_test)}"
        )

    split_frames = (("train", splits.train), ("val", splits.val), ("test", splits.test))
    props = {name: _ensure_properties(frame, threads=cfg.threads) for name, frame in split_frames}
    metadata = data_source.DatasetMetadata(
        property_stats=_fit_property_stats(props["train"]),
        fold_families=fold_families,
        num_train=len(splits.train),
        num_val=len(splits.val),
        num_test=len(splits.test),
    )
    for name, frame in split_frames:
        _write_split_parquet(frame, props[name], cfg.output_dir / f"{name}.parquet")
    metadata.save_json(cfg.output_dir / "metadata.json")
    console.print(
        f"[bold green]Done![/bold green] train={metadata.num_train:,}, val={metadata.num_val:,}, "
        f"test={metadata.num_test:,}, pfams={len(metadata.fold_families)} -> {cfg.output_dir}"
    )
    return metadata


def main() -> None:
    """CLI entry point for globular protein dataset preparation."""
    cfg = tyro.cli(PrepareGlobularConfig, config=(tyro.conf.EnumChoicesFromValues,))
    prepare_globular_dataset(cfg)


if __name__ == "__main__":
    main()
