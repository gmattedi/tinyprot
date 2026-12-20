"""Cross-family MMseqs2 and fallback k-mer clustering and splitting for Pfam."""

import collections
from collections.abc import Mapping, Sequence
import concurrent.futures
import dataclasses
import enum
import logging
import math
import multiprocessing
import pathlib
import shutil
from typing import Final

import rich.console

from tinyprot.data import (
    data_source,
    pfam_stream,
    prepare_common,
    properties,
    swissprot_clean,
    swissprot_split,
)

_PARALLEL_FAMILY_MIN_COUNT: Final = 8
_MMSEQS_COV_MODE: Final = 0
_PFAM_MMSEQS_MISSING_MSG: Final = (
    "MMseqs2 ('mmseqs') was not found on PATH for Pfam clustering. "
    "Install MMseqs2 or pass --cluster-backend kmer."
)

logger = logging.getLogger(__name__)


class ClusterBackend(enum.StrEnum):
    """Sequence clustering backend for Pfam train, val, and test splitting."""

    AUTO = enum.auto()
    MMSEQS = enum.auto()
    KMER = enum.auto()


@dataclasses.dataclass(frozen=True, slots=True)
class FamilyRecord:
    """One domain sequence record tagged with its selected Pfam family."""

    fam_idx: int
    pfam_acc: str
    fold_family_id: int
    accession: str
    sequence: str


@dataclasses.dataclass(frozen=True, slots=True)
class ClusterGroup:
    """Atomic sequence cluster assigned wholly to a single split."""

    cluster_id: str
    members: tuple[FamilyRecord, ...]


def resolve_cluster_backend(
    backend: ClusterBackend,
    console: rich.console.Console,
) -> ClusterBackend:
    """Resolves AUTO clustering backend and fails fast if MMSEQS is missing.

    Args:
        backend: Requested clustering backend preference.
        console: Console used to display fallback warnings.

    Returns:
        Concrete clustering backend (MMSEQS or KMER).

    Raises:
        RuntimeError: If MMSEQS is explicitly requested and the mmseqs binary is
            not available on PATH.
    """
    if backend is ClusterBackend.MMSEQS:
        swissprot_split.require_mmseqs_bin(_PFAM_MMSEQS_MISSING_MSG)
        return ClusterBackend.MMSEQS
    if backend is ClusterBackend.AUTO and shutil.which("mmseqs") is not None:
        return ClusterBackend.MMSEQS
    reason = (
        "k-mer clustering explicitly selected"
        if backend is ClusterBackend.KMER
        else "MMseqs2 ('mmseqs') not found on PATH"
    )
    logger.warning(
        "%s; using per-family k-mer fallback, which is coarser than joint MMseqs2 40%%-ID.",
        reason,
    )
    console.print(
        f"[yellow]Warning:[/yellow] {reason}; using k-mer fallback "
        "(coarser than joint cross-family MMseqs2 40%-ID clustering)."
    )
    return ClusterBackend.KMER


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
    """Finds the highest-Jaccard existing cluster meeting the threshold.

    Args:
        kmers: Unique k-mers extracted from the candidate sequence.
        inverted: Inverted index mapping each k-mer to representative cluster
            IDs containing it.
        rep_sizes: Number of unique k-mers in each existing cluster
            representative.
        threshold: Minimum Jaccard similarity required to join a cluster.

    Returns:
        ID of the best matching cluster (tie-broken by smallest ID), or -1 if no
        cluster meets the threshold.
    """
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
        k: Length of overlapping k-mers.
        jaccard_threshold: Minimum Jaccard similarity in (0, 1] required to join
            an existing cluster.

    Returns:
        Tuple of integer cluster IDs aligned with the input sequences.

    Raises:
        ValueError: If k is less than 1 or the Jaccard threshold is outside
            (0, 1].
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


def _kmer_family_worker(
    task: tuple[int, pfam_stream.SelectedFamily, int, float],
) -> tuple[ClusterGroup, ...]:
    """Clusters one selected Pfam family via k-mer Jaccard in a worker task.

    Args:
        task: Four-tuple of family index, selected family data, k-mer length,
            and Jaccard similarity threshold.

    Returns:
        Sorted tuple of cluster groups for the family.
    """
    fam_idx, family, kmer_size, threshold = task
    fold_family_id = data_source.FOLD_FAMILY_OFFSET + fam_idx
    labels = cluster_sequences_kmer(
        [seq for _, seq in family.records], k=kmer_size, jaccard_threshold=threshold
    )
    grouped: dict[int, list[FamilyRecord]] = collections.defaultdict(list)
    for (acc, seq), cid in zip(family.records, labels, strict=True):
        grouped[cid].append(
            FamilyRecord(
                fam_idx=fam_idx,
                pfam_acc=family.pfam_acc,
                fold_family_id=fold_family_id,
                accession=acc,
                sequence=seq,
            )
        )
    return tuple(
        ClusterGroup(cluster_id=f"{family.pfam_acc}_c{cid}", members=tuple(grouped[cid]))
        for cid in sorted(grouped)
    )


def cluster_families_kmer(
    selected: Sequence[pfam_stream.SelectedFamily],
    *,
    kmer_size: int,
    jaccard_threshold: float,
    threads: int,
) -> tuple[ClusterGroup, ...]:
    """Clusters each selected Pfam family independently via k-mer Jaccard.

    Args:
        selected: Selected Pfam families and their sampled sequences.
        kmer_size: Length of overlapping k-mers for clustering.
        jaccard_threshold: Minimum Jaccard similarity required to join a
            cluster.
        threads: Maximum worker processes used when enough families are present.

    Returns:
        Flattened tuple of per-family cluster groups across all families.
    """
    tasks = [
        (fam_idx, family, kmer_size, jaccard_threshold) for fam_idx, family in enumerate(selected)
    ]
    if threads <= 1 or len(tasks) < _PARALLEL_FAMILY_MIN_COUNT:
        per_family = [_kmer_family_worker(task) for task in tasks]
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=threads, mp_context=mp_ctx) as pool:
            per_family = list(pool.map(_kmer_family_worker, tasks))
    return tuple(group for groups in per_family for group in groups)


def build_joint_clusters(
    records_by_id: Mapping[str, FamilyRecord],
    member_to_rep: Mapping[str, str],
) -> tuple[ClusterGroup, ...]:
    """Groups family records into deterministic global clusters from MMseqs2.

    Args:
        records_by_id: Mapping from synthetic FASTA IDs to family records.
        member_to_rep: Mapping from member FASTA IDs to MMseqs2 representative
            IDs.

    Returns:
        Deterministically ordered tuple of global cluster groups.

    Raises:
        ValueError: If any input FASTA ID is missing from the cluster mapping.
    """
    grouped: dict[str, list[FamilyRecord]] = collections.defaultdict(list)
    missing: list[str] = []
    for fasta_id, rec in records_by_id.items():
        rep_id = member_to_rep.get(fasta_id)
        if rep_id is None:
            missing.append(fasta_id)
            continue
        grouped[rep_id].append(rec)
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            f"{len(missing)} sequence(s) missing from MMseqs2 cluster output "
            f"(first few: {preview})."
        )
    ordered = sorted(
        grouped.items(),
        key=lambda item: (-len(item[1]), min(rec.sequence for rec in item[1]), item[0]),
    )
    return tuple(
        ClusterGroup(
            cluster_id=f"mmseqs_c{cid}",
            members=tuple(
                sorted(members, key=lambda r: (r.fold_family_id, r.accession, r.sequence))
            ),
        )
        for cid, (_, members) in enumerate(ordered)
    )


def cluster_families_mmseqs(
    selected: Sequence[pfam_stream.SelectedFamily],
    *,
    work_dir: pathlib.Path,
    min_seq_id: float,
    coverage: float,
    threads: int,
) -> tuple[ClusterGroup, ...]:
    """Clusters all selected families jointly via MMseqs2 easy-cluster.

    Args:
        selected: Selected Pfam families and their sampled sequences.
        work_dir: Working directory for intermediate FASTA and MMseqs2 files.
        min_seq_id: Minimum sequence identity threshold for clustering.
        coverage: Minimum alignment coverage fraction for clustering.
        threads: Number of CPU threads passed to MMseqs2.

    Returns:
        Deterministically ordered tuple of cross-family cluster groups.
    """
    records_by_id: dict[str, FamilyRecord] = {}
    fasta_ids: list[str] = []
    fasta_seqs: list[str] = []
    for fam_idx, family in enumerate(selected):
        fold_family_id = data_source.FOLD_FAMILY_OFFSET + fam_idx
        for rec_idx, (acc, seq) in enumerate(family.records):
            fasta_id = f"f{fam_idx}_r{rec_idx}"
            records_by_id[fasta_id] = FamilyRecord(
                fam_idx=fam_idx,
                pfam_acc=family.pfam_acc,
                fold_family_id=fold_family_id,
                accession=acc,
                sequence=seq,
            )
            fasta_ids.append(fasta_id)
            fasta_seqs.append(seq)

    tmp_dir = work_dir / "tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    stale_tsv = work_dir / "clusters_cluster.tsv"
    if stale_tsv.exists():
        stale_tsv.unlink()

    fasta_path = swissprot_clean.write_fasta(fasta_ids, fasta_seqs, work_dir / "pfam_joint.fasta")
    member_to_rep = swissprot_split.cluster_with_mmseqs(
        fasta_path,
        work_dir,
        min_seq_id=min_seq_id,
        coverage=coverage,
        cov_mode=_MMSEQS_COV_MODE,
        threads=threads,
    )
    return build_joint_clusters(records_by_id, member_to_rep)


def _can_assign_cluster(
    fam_counts: Mapping[int, int],
    train_counts: Sequence[int],
    split_counts: Sequence[int],
    target: int,
) -> bool:
    """Checks whether moving a cluster to a held-out split respects quotas."""
    if target <= 0:
        return False
    for fam_idx, cnt in fam_counts.items():
        cur = split_counts[fam_idx]
        if cur >= target or train_counts[fam_idx] - cnt < 1:
            return False
        fits = cur + cnt <= target or (
            cur == 0 and cnt <= 2 * target and train_counts[fam_idx] >= 2 * cnt
        )
        if not fits:
            return False
    return True


def _clusters_to_rows(groups: Sequence[ClusterGroup]) -> list[dict[str, object]]:
    """Converts cluster groups into sorted split table row dictionaries."""
    entries = sorted(
        ((rec, group.cluster_id, len(group.members)) for group in groups for rec in group.members),
        key=lambda item: (item[0].fold_family_id, item[1], item[0].accession, item[0].sequence),
    )
    return [
        {
            "accession": rec.accession,
            "sequence": rec.sequence,
            "superkingdom_id": int(properties.Superkingdom.NULL),
            "fold_family_id": rec.fold_family_id,
            "cluster_id": cluster_id,
            "cluster_size": cluster_size,
            "all_pfam_ids": [rec.pfam_acc],
        }
        for rec, cluster_id, cluster_size in entries
    ]


def split_clusters(
    clusters: Sequence[ClusterGroup],
    *,
    num_families: int,
    val_per_family: int,
    test_per_family: int,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Assigns atomic clusters to train, val, and test with zero global overlap.

    Args:
        clusters: Atomic sequence clusters to partition across splits.
        num_families: Total number of selected Pfam families.
        val_per_family: Target validation sequence count per family.
        test_per_family: Target test sequence count per family.
        seed: Random seed for deterministic tie-breaking across equal-sized
            clusters.

    Returns:
        Three-tuple of sorted row lists for the train, validation, and test
        splits.
    """
    fam_counts_list = [
        collections.Counter(rec.fam_idx for rec in group.members) for group in clusters
    ]
    train_counts = [0] * num_families
    for fam_counts in fam_counts_list:
        for fam_idx, cnt in fam_counts.items():
            train_counts[fam_idx] += cnt
    val_counts = [0] * num_families
    test_counts = [0] * num_families

    order = sorted(
        range(len(clusters)),
        key=lambda idx: (
            len(clusters[idx].members),
            prepare_common.hash_key(seed, clusters[idx].cluster_id),
            clusters[idx].cluster_id,
        ),
    )
    split_groups: dict[str, list[ClusterGroup]] = {"train": [], "val": [], "test": []}
    for idx in order:
        group = clusters[idx]
        fam_counts = fam_counts_list[idx]
        val_need = sum(max(0, val_per_family - val_counts[f]) for f in fam_counts)
        test_need = sum(max(0, test_per_family - test_counts[f]) for f in fam_counts)
        if val_need == 0 and test_need == 0:
            split_groups["train"].append(group)
            continue

        split_order = ("val", "test") if val_need >= test_need else ("test", "val")
        chosen = "train"
        for split_name in split_order:
            counts, target = (
                (val_counts, val_per_family)
                if split_name == "val"
                else (test_counts, test_per_family)
            )
            if _can_assign_cluster(fam_counts, train_counts, counts, target):
                for fam_idx, cnt in fam_counts.items():
                    train_counts[fam_idx] -= cnt
                    counts[fam_idx] += cnt
                chosen = split_name
                break
        split_groups[chosen].append(group)

    return (
        _clusters_to_rows(split_groups["train"]),
        _clusters_to_rows(split_groups["val"]),
        _clusters_to_rows(split_groups["test"]),
    )
