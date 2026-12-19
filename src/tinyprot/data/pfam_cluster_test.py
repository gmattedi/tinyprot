"""Unit tests for tinyprot.data.pfam_cluster."""

import numpy as np
import pytest

from tinyprot.data import data_source, pfam_cluster, vocab

_AA_ALPHABET = tuple(vocab.AMINO_ACIDS)


def _random_seq(rng: np.random.Generator, length: int) -> str:
    indices = rng.integers(0, len(_AA_ALPHABET), size=length)
    return "".join(_AA_ALPHABET[int(i)] for i in indices)


def _mutate_seq(seq: str, positions: tuple[int, ...]) -> str:
    chars = list(seq)
    for pos in positions:
        cur_idx = _AA_ALPHABET.index(chars[pos])
        chars[pos] = _AA_ALPHABET[(cur_idx + 1) % len(_AA_ALPHABET)]
    return "".join(chars)


def _record(fam_idx: int, acc: str, seq: str) -> pfam_cluster.FamilyRecord:
    return pfam_cluster.FamilyRecord(
        fam_idx=fam_idx,
        pfam_acc=f"PF{10000 + fam_idx:05d}",
        fold_family_id=data_source.FOLD_FAMILY_OFFSET + fam_idx,
        accession=acc,
        sequence=seq,
    )


def test_cluster_sequences_kmer_groups_homologs_deterministically() -> None:
    rng = np.random.default_rng(29)
    anchor_a = _random_seq(rng, 80)
    anchor_b = _random_seq(rng, 80)
    seqs = [
        anchor_a,
        _mutate_seq(anchor_a, (5, 25)),
        _mutate_seq(anchor_a, (10, 40)),
        anchor_b,
        _mutate_seq(anchor_b, (15,)),
        _random_seq(rng, 80),
    ]
    labels = pfam_cluster.cluster_sequences_kmer(seqs, k=4, jaccard_threshold=0.15)
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == labels[4]
    assert len({labels[0], labels[3], labels[5]}) == 3

    # Permutation invariance: reversed input induces the exact same partition.
    rev_labels = pfam_cluster.cluster_sequences_kmer(
        list(reversed(seqs)), k=4, jaccard_threshold=0.15
    )
    rev_groups = {
        frozenset(seqs[len(seqs) - 1 - i] for i, cid in enumerate(rev_labels) if cid == target)
        for target in set(rev_labels)
    }
    orig_groups = {
        frozenset(seqs[i] for i, cid in enumerate(labels) if cid == target)
        for target in set(labels)
    }
    assert rev_groups == orig_groups

    # IEEE-754 boundary: 0.14 * 100 == 14.000000000000002 must not falsely reject inter=14.
    kmers_100 = frozenset(f"k{i:03d}" for i in range(100))
    inverted_14 = {f"k{i:03d}": [0] for i in range(14)}
    assert pfam_cluster._best_matching_cluster(kmers_100, inverted_14, [14], 0.14) == 0


def test_split_clusters_keeps_cross_family_clan_clusters_atomic() -> None:
    # Two families sharing two 2-member clan clusters and one 3-member train cluster each.
    clusters = (
        pfam_cluster.ClusterGroup(
            cluster_id="mmseqs_c0",
            members=(
                _record(0, "A_BIG_0", "A" * 60),
                _record(0, "A_BIG_1", "C" * 60),
                _record(0, "A_BIG_2", "K" * 60),
            ),
        ),
        pfam_cluster.ClusterGroup(
            cluster_id="mmseqs_c1",
            members=(
                _record(1, "B_BIG_0", "D" * 60),
                _record(1, "B_BIG_1", "E" * 60),
                _record(1, "B_BIG_2", "L" * 60),
            ),
        ),
        pfam_cluster.ClusterGroup(
            cluster_id="mmseqs_c2",
            members=(_record(0, "A_CLAN_1", "F" * 60), _record(1, "B_CLAN_1", "G" * 60)),
        ),
        pfam_cluster.ClusterGroup(
            cluster_id="mmseqs_c3",
            members=(_record(0, "A_CLAN_2", "H" * 60), _record(1, "B_CLAN_2", "I" * 60)),
        ),
    )
    train_rows, val_rows, test_rows = pfam_cluster.split_clusters(
        clusters, num_families=2, val_per_family=1, test_per_family=1, seed=0
    )
    assert len(train_rows) == 6
    assert len(val_rows) == 2
    assert len(test_rows) == 2

    val_cids = {row["cluster_id"] for row in val_rows}
    test_cids = {row["cluster_id"] for row in test_rows}
    train_cids = {row["cluster_id"] for row in train_rows}
    assert val_cids | test_cids == {"mmseqs_c2", "mmseqs_c3"}
    assert train_cids == {"mmseqs_c0", "mmseqs_c1"}
    assert all(row["cluster_size"] == 3 for row in train_rows)
    assert all(row["cluster_size"] == 2 for row in (*val_rows, *test_rows))


def test_build_joint_clusters_rejects_missing_sequences() -> None:
    records = {"PF10000|0|A0": _record(0, "A0", "A" * 60)}
    with pytest.raises(ValueError, match="missing from MMseqs2 cluster output"):
        pfam_cluster.build_joint_clusters(records, {})
