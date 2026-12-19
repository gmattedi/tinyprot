"""Streaming Pfam-A globular domain dataset preparation for tinyprot.

Streams EMBL-EBI Pfam-A HMM metadata and domain-trimmed sequences, filters for
globular Domain families, selects top families via bounded min-hash reservoirs,
clusters sequences within each family by k-mer Jaccard similarity for leak-free
splits, and writes Parquet splits alongside metadata.json.
"""

import collections
from collections.abc import Mapping, Sequence
import concurrent.futures
import dataclasses
import math
import multiprocessing
import pathlib
from typing import Final

import pandas as pd
import rich.console
import tyro

from tinyprot.data import _pfam_stream, _prepare_common, batch, data_source, properties

PFAM_HMM_DAT_URL: Final = _pfam_stream.PFAM_HMM_DAT_URL
PFAM_FASTA_URL: Final = _pfam_stream.PFAM_FASTA_URL
EXCLUDED_FAMILY_TERMS: Final = _pfam_stream.EXCLUDED_FAMILY_TERMS

PfamFamilyInfo = _pfam_stream.PfamFamilyInfo
SelectedFamily = _pfam_stream.SelectedFamily
iter_decompressed_lines = _pfam_stream.iter_decompressed_lines
parse_pfam_hmm_dat = _pfam_stream.parse_pfam_hmm_dat
parse_pfam_fasta_header = _pfam_stream.parse_pfam_fasta_header
iter_pfam_fasta_records = _pfam_stream.iter_pfam_fasta_records
select_top_pfam_families = _pfam_stream.select_top_pfam_families

_PARALLEL_FAMILY_MIN_COUNT: Final = 8


@dataclasses.dataclass(frozen=True, slots=True)
class PreparePfamConfig:
    """CLI configuration for preparing Pfam-A globular domain Parquet splits."""

    output_dir: pathlib.Path = pathlib.Path("data_v03")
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
    kmer_size: int = 4
    cluster_jaccard_threshold: float = 0.15
    buckets: tuple[int, ...] = (128, 256)
    threads: int = 4
    http_timeout_s: float = 600.0
    seed: int = 0


def _extract_kmers(seq: str, k: int) -> frozenset[str]:
    if len(seq) < k:
        return frozenset((seq,))
    return frozenset(seq[i : i + k] for i in range(len(seq) - k + 1))


def _best_matching_cluster(
    kmers: frozenset[str],
    inverted: Mapping[str, list[int]],
    rep_sizes: Sequence[int],
    threshold: float,
) -> int:
    overlaps: collections.Counter[int] = collections.Counter()
    for kmer in kmers:
        if (postings := inverted.get(kmer)) is not None:
            overlaps.update(postings)
    len_s = len(kmers)
    min_inter = int(threshold * len_s)
    best_cid = -1
    best_jacc = -1.0
    for cid, inter in overlaps.items():
        if inter < min_inter:
            continue
        jacc = inter / (len_s + rep_sizes[cid] - inter)
        if jacc >= threshold and (jacc > best_jacc or (jacc == best_jacc and cid < best_cid)):
            best_cid = cid
            best_jacc = jacc
    return best_cid


def cluster_sequences_kmer(
    sequences: Sequence[str],
    *,
    k: int = 4,
    jaccard_threshold: float = 0.15,
) -> tuple[int, ...]:
    """Clusters sequences deterministically via greedy leader k-mer Jaccard.

    Sequences are visited in descending length order (tie-breaking
    lexicographically) and assigned to the highest-Jaccard existing cluster
    representative meeting the threshold, or open a new cluster otherwise.

    Args:
        sequences: Protein sequences to cluster.
        k: Substring length for k-mer set extraction.
        jaccard_threshold: Minimum k-mer Jaccard similarity to join a cluster.

    Returns:
        Tuple of 0-based integer cluster IDs aligned with the input sequences.

    Raises:
        ValueError: If k is below 1 or jaccard_threshold is outside (0, 1].
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    if not math.isfinite(jaccard_threshold) or not (0.0 < jaccard_threshold <= 1.0):
        raise ValueError(f"jaccard_threshold must be in (0, 1], got {jaccard_threshold}.")
    if not sequences:
        return ()

    order = sorted(range(len(sequences)), key=lambda i: (-len(sequences[i]), sequences[i], i))
    labels = [0] * len(sequences)
    inverted: dict[str, list[int]] = {}
    rep_sizes: list[int] = []
    for idx in order:
        kmers = _extract_kmers(sequences[idx], k)
        best_cid = _best_matching_cluster(kmers, inverted, rep_sizes, jaccard_threshold)
        if best_cid >= 0:
            labels[idx] = best_cid
        else:
            new_cid = len(rep_sizes)
            rep_sizes.append(len(kmers))
            labels[idx] = new_cid
            for kmer in kmers:
                inverted.setdefault(kmer, []).append(new_cid)
    return tuple(labels)


def _split_family_clusters(
    family: SelectedFamily,
    *,
    fold_family_id: int,
    cfg: PreparePfamConfig,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    labels = cluster_sequences_kmer(
        [seq for _, seq in family.records],
        k=cfg.kmer_size,
        jaccard_threshold=cfg.cluster_jaccard_threshold,
    )
    clusters: dict[int, list[tuple[str, str]]] = {}
    for rec, cid in zip(family.records, labels, strict=True):
        clusters.setdefault(cid, []).append(rec)

    ordered = sorted(
        clusters,
        key=lambda cid: (
            -len(clusters[cid]),
            _prepare_common.hash_key(cfg.seed, f"{family.pfam_acc}:{cid}"),
            cid,
        ),
    )
    train_cids: list[int] = [ordered[0]]
    val_cids: list[int] = []
    test_cids: list[int] = []
    val_count = 0
    test_count = 0
    rem_train = sum(len(clusters[cid]) for cid in ordered)
    candidates = sorted(
        ordered[1:],
        key=lambda cid: (
            len(clusters[cid]),
            _prepare_common.hash_key(cfg.seed, f"{family.pfam_acc}:{cid}"),
            cid,
        ),
    )
    for cid in candidates:
        c_size = len(clusters[cid])
        val_rem = cfg.val_per_family - val_count
        test_rem = cfg.test_per_family - test_count
        split_order = ("val", "test") if val_rem >= test_rem else ("test", "val")
        assigned = False
        for split_name in split_order:
            cur, target = (
                (val_count, cfg.val_per_family)
                if split_name == "val"
                else (test_count, cfg.test_per_family)
            )
            if cur >= target:
                continue
            fits = cur + c_size <= target or (
                cur == 0 and c_size <= 2 * target and rem_train >= 2 * c_size
            )
            if fits:
                rem_train -= c_size
                if split_name == "val":
                    val_cids.append(cid)
                    val_count += c_size
                else:
                    test_cids.append(cid)
                    test_count += c_size
                assigned = True
                break
        if not assigned:
            train_cids.append(cid)

    def _to_rows(cids: Sequence[int]) -> list[dict[str, object]]:
        return [
            {
                "accession": acc,
                "sequence": seq,
                "superkingdom_id": int(properties.Superkingdom.NULL),
                "fold_family_id": fold_family_id,
                "cluster_id": f"{family.pfam_acc}_c{cid}",
                "cluster_size": len(clusters[cid]),
                "all_pfam_ids": [family.pfam_acc],
            }
            for cid in cids
            for acc, seq in clusters[cid]
        ]

    return _to_rows(train_cids), _to_rows(val_cids), _to_rows(test_cids)


def _split_family_worker(
    task: tuple[SelectedFamily, int, PreparePfamConfig],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    family, fold_family_id, cfg = task
    return _split_family_clusters(family, fold_family_id=fold_family_id, cfg=cfg)


def _validate_config(cfg: PreparePfamConfig) -> None:
    if cfg.min_seq_len < 1 or cfg.min_seq_len > cfg.max_seq_len:
        raise ValueError(f"Invalid sequence length bounds: {cfg.min_seq_len}..{cfg.max_seq_len}.")
    if cfg.min_model_len < 1 or cfg.min_model_len > cfg.max_model_len:
        raise ValueError(f"Invalid model length bounds: {cfg.min_model_len}..{cfg.max_model_len}.")
    batch.select_bucket(cfg.max_seq_len + 2, cfg.buckets)
    if cfg.num_families < 1 or cfg.max_per_family < 1:
        raise ValueError("num_families and max_per_family must be >= 1.")
    if cfg.val_per_family < 0 or cfg.test_per_family < 0:
        raise ValueError("val_per_family and test_per_family must be >= 0.")
    if cfg.kmer_size < 1 or cfg.kmer_size > cfg.min_seq_len:
        raise ValueError(f"Invalid kmer_size={cfg.kmer_size} for min_seq_len={cfg.min_seq_len}.")
    if not math.isfinite(cfg.cluster_jaccard_threshold) or not (
        0.0 < cfg.cluster_jaccard_threshold <= 1.0
    ):
        raise ValueError(
            f"cluster_jaccard_threshold must be in (0, 1], got {cfg.cluster_jaccard_threshold}."
        )
    if cfg.threads < 1 or not math.isfinite(cfg.http_timeout_s) or cfg.http_timeout_s <= 0.0:
        raise ValueError(f"Invalid threads={cfg.threads} or http_timeout_s={cfg.http_timeout_s}.")


def _print_summary(
    console: rich.console.Console,
    split_frames: Sequence[tuple[str, pd.DataFrame]],
    selected: Sequence[SelectedFamily],
    output_dir: pathlib.Path,
) -> None:
    _prepare_common.print_split_summary(
        console, f"Pfam-A Domain Dataset Summary ({output_dir})", split_frames
    )
    top_preview = ", ".join(f"{fam.pfam_acc} ({fam.total_valid_count:,})" for fam in selected[:5])
    console.print(f"Selected {len(selected)} globular Domain families. Top: {top_preview}")


def prepare_pfam_dataset(cfg: PreparePfamConfig) -> data_source.DatasetMetadata:
    """Runs the streaming Pfam-A globular domain preparation pipeline end-to-end."""
    _validate_config(cfg)
    console = rich.console.Console()
    hmm_lines = _pfam_stream.iter_text_source(
        cfg.hmm_dat_path, cfg.hmm_dat_url, timeout_s=cfg.http_timeout_s
    )
    eligible = parse_pfam_hmm_dat(
        hmm_lines, min_model_len=cfg.min_model_len, max_model_len=cfg.max_model_len
    )
    if not eligible:
        raise ValueError("No eligible globular Pfam-A Domain families matched the HMM filters.")

    fasta_lines = _pfam_stream.iter_text_source(
        cfg.fasta_path, cfg.fasta_url, timeout_s=cfg.http_timeout_s
    )
    selected = _pfam_stream.dedupe_families_globally(
        select_top_pfam_families(
            iter_pfam_fasta_records(fasta_lines, eligible_families=eligible),
            num_families=cfg.num_families,
            max_per_family=cfg.max_per_family,
            min_seq_len=cfg.min_seq_len,
            max_seq_len=cfg.max_seq_len,
            seed=cfg.seed,
        )
    )
    if not selected:
        raise ValueError("No canonical Pfam-A sequences matched the configured filters.")

    tasks = [
        (family, data_source.FOLD_FAMILY_OFFSET + idx, cfg) for idx, family in enumerate(selected)
    ]
    if cfg.threads <= 1 or len(tasks) < _PARALLEL_FAMILY_MIN_COUNT:
        per_family = [_split_family_worker(task) for task in tasks]
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=cfg.threads, mp_context=mp_ctx
        ) as pool:
            per_family = list(pool.map(_split_family_worker, tasks))

    train_rows: list[dict[str, object]] = []
    val_rows: list[dict[str, object]] = []
    test_rows: list[dict[str, object]] = []
    for t_rows, v_rows, e_rows in per_family:
        train_rows.extend(t_rows)
        val_rows.extend(v_rows)
        test_rows.extend(e_rows)

    train_df = pd.DataFrame(train_rows) if train_rows else _prepare_common.empty_split_frame()
    val_df = pd.DataFrame(val_rows) if val_rows else _prepare_common.empty_split_frame()
    test_df = pd.DataFrame(test_rows) if test_rows else _prepare_common.empty_split_frame()
    metadata = _prepare_common.write_prepared_dataset(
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
        cfg.output_dir,
    )
    return metadata


def main() -> None:
    """CLI entry point for Pfam-A globular domain dataset preparation."""
    prepare_pfam_dataset(tyro.cli(PreparePfamConfig))


if __name__ == "__main__":
    main()
