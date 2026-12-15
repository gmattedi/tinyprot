"""Unit tests for pyhmmer homology retrieval and pyopal pairwise diversity."""

import math

import numpy as np
import pytest

from tinyprot.data import vocab
from tinyprot.diffusion import retrieval

# Synthetic 100-AA family prototypes with distinct compositions & non-repetitive patterns.
_FAM_A = (
    "MKTLLVAGKLPADEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
    "MKTLLVAGKLPADEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
)
_FAM_B = (
    "MWYFWYFWYRRKKDDEEGGHHNNQQSSTTVVLLIIPPMMWYFWYFWYRRK"
    "KDDEEGGHHNNQQSSTTVVLLIIPPMMWYFWYFWYRRKKDDEEGGHHNNQ"
)
_FAM_C = (
    "MQNSHCGTVYRLAKDFIPWEQNSHCGTVYRLAKDFIPWEQNSHCGTVYRL"
    "AKDFIPWEQNSHCGTVYRLAKDFIPWEQNSHCGTVYRLAKDFIPWEQNSH"
)


def _mutate_every_nth(seq: str, mutate_every: int, seed: int) -> str:
    """Mutates every ``mutate_every``-th residue to a distinct canonical amino acid."""
    rng = np.random.default_rng(seed)
    chars = list(seq)
    for idx, ch in enumerate(chars):
        if idx % mutate_every != 0:
            continue
        candidates = [aa for aa in vocab.AMINO_ACIDS if aa != ch]
        chars[idx] = candidates[int(rng.integers(0, len(candidates)))]
    return "".join(chars)


def _make_ref_db() -> retrieval.ReferenceDatabase:
    return retrieval.ReferenceDatabase(
        accessions=("P00001", "P00002", "P00003"),
        sequences=(_FAM_A, _FAM_B, _FAM_C),
        fold_family_ids=(1, 2, 3),
        all_pfam_ids=(
            frozenset({"PF00001", "PF99999"}),
            frozenset({"PF00002"}),
            frozenset({"PF00003"}),
        ),
        superkingdom_ids=(1, 2, 3),
    )


def test_reference_database_validation():
    db = _make_ref_db()
    assert len(db) == 3

    with pytest.raises(ValueError, match="equal length"):
        retrieval.ReferenceDatabase(
            accessions=("P1", "P2"),
            sequences=(_FAM_A,),
            fold_family_ids=(1,),
            all_pfam_ids=(frozenset({"PF00001"}),),
            superkingdom_ids=(1,),
        )


def test_phmmer_exact_match_and_family_retrieval():
    ref_db = _make_ref_db()
    # Query 0: exact copy of FAM_A (multi-domain PF99999); Query 1: exact copy of FAM_B.
    res = retrieval.phmmer_novelty_and_retrieval(
        [_FAM_A, _FAM_B],
        ref_db,
        target_pfams=["PF99999", "PF00002"],
        target_superkingdoms=[1, 2],
        evalue_threshold=1e-3,
        cpus=1,
    )

    assert math.isclose(res["exact_match_rate"], 1.0)
    assert math.isclose(res["median_nn_id"], 1.0, abs_tol=1e-6)
    assert math.isclose(res["max_nn_id"], 1.0, abs_tol=1e-6)
    assert math.isclose(res["frac_nn_id_gt_50"], 1.0)
    assert math.isclose(res["frac_nn_id_gt_80"], 1.0)
    assert math.isclose(res["hit_rate_e1e3"], 1.0)
    assert math.isclose(res["family_top1_acc"], 1.0)
    assert math.isclose(res["family_top5_acc"], 1.0)
    # Exact matches have nn_id == 1.0 >= 0.50 so novel accuracy must be 0.0.
    assert math.isclose(res["novel_family_top1_acc"], 0.0)
    assert math.isclose(res["novel_family_top1_acc_40"], 0.0)
    assert math.isclose(res["superkingdom_top1_acc"], 1.0)


def test_phmmer_novel_homolog_and_unrelated_query():
    # Construct a remote homolog of _FAM_A with ~38% identity across 100 residues:
    # keeping ~38% positions identical while mutating the rest gives strong E-value
    # (< 1e-3) with nn_id strictly in (0.30, 0.48).
    ref_db = _make_ref_db()
    chars = list(_FAM_A)
    # Keep 38 residues identical (positions where idx % 5 in {0, 1}), mutate the other 62.
    rng = np.random.default_rng(7)
    for idx, ch in enumerate(chars):
        if idx % 5 in (0, 1):
            continue
        candidates = [aa for aa in vocab.AMINO_ACIDS if aa != ch]
        chars[idx] = candidates[int(rng.integers(0, len(candidates)))]
    remote_homolog = "".join(chars)
    unrelated = "W" * 60

    res = retrieval.phmmer_novelty_and_retrieval(
        [remote_homolog, unrelated],
        ref_db,
        target_pfams=["PF00001", None],
        target_superkingdoms=[1, None],
        evalue_threshold=1e-3,
        cpus=1,
    )

    assert math.isclose(res["exact_match_rate"], 0.0)
    assert 0.25 < res["max_nn_id"] < 0.50
    assert math.isclose(res["frac_nn_id_gt_50"], 0.0)
    assert math.isclose(res["hit_rate_e1e3"], 0.5)
    assert math.isclose(res["family_top1_acc"], 1.0)
    assert math.isclose(res["novel_family_top1_acc"], 1.0)
    assert math.isclose(res["superkingdom_top1_acc"], 1.0)


def test_phmmer_empty_and_validation():
    ref_db = _make_ref_db()
    empty_res = retrieval.phmmer_novelty_and_retrieval(
        [],
        ref_db,
        target_pfams=[],
        target_superkingdoms=[],
    )
    assert empty_res["exact_match_rate"] == 0.0
    assert empty_res["family_top1_acc"] == 0.0
    assert empty_res["superkingdom_top1_acc"] == 0.0

    empty_db = retrieval.ReferenceDatabase(
        accessions=(),
        sequences=(),
        fold_family_ids=(),
        all_pfam_ids=(),
        superkingdom_ids=(),
    )
    no_ref = retrieval.phmmer_novelty_and_retrieval([_FAM_A], empty_db)
    assert no_ref["hit_rate_e1e3"] == 0.0
    assert no_ref["max_nn_id"] == 0.0

    with pytest.raises(ValueError, match="target_pfams length"):
        retrieval.phmmer_novelty_and_retrieval(
            [_FAM_A], ref_db, target_pfams=["PF00001", "PF00002"]
        )
    with pytest.raises(ValueError, match="target_superkingdoms length"):
        retrieval.phmmer_novelty_and_retrieval([_FAM_A], ref_db, target_superkingdoms=[1, 2])
    with pytest.raises(ValueError, match="evalue_threshold"):
        retrieval.phmmer_novelty_and_retrieval([_FAM_A], ref_db, evalue_threshold=0.0)
    with pytest.raises(ValueError, match="cpus"):
        retrieval.phmmer_novelty_and_retrieval([_FAM_A], ref_db, cpus=0)


def test_phmmer_handles_empty_query_strings_without_crashing():
    ref_db = _make_ref_db()

    only_empty = retrieval.phmmer_novelty_and_retrieval(
        [""],
        ref_db,
        target_pfams=["PF00001"],
        target_superkingdoms=[1],
        evalue_threshold=1e-3,
        cpus=1,
    )
    assert only_empty["exact_match_rate"] == 0.0
    assert only_empty["max_nn_id"] == 0.0
    assert only_empty["hit_rate_e1e3"] == 0.0
    assert only_empty["family_top1_acc"] == 0.0
    assert only_empty["superkingdom_top1_acc"] == 0.0

    mixed = retrieval.phmmer_novelty_and_retrieval(
        ["", _FAM_A],
        ref_db,
        target_pfams=["PF00001", "PF00001"],
        target_superkingdoms=[1, 1],
        evalue_threshold=1e-3,
        cpus=1,
    )
    assert math.isclose(mixed["exact_match_rate"], 0.5)
    assert math.isclose(mixed["max_nn_id"], 1.0, abs_tol=1e-6)
    assert math.isclose(mixed["hit_rate_e1e3"], 0.5)
    assert math.isclose(mixed["family_top1_acc"], 0.5)
    assert math.isclose(mixed["superkingdom_top1_acc"], 0.5)


def test_pairwise_identity_diversity_identical_diverse_and_clustered():
    # Identical sequences => pw_id == 1.0, 1 cluster out of 4.
    ident = retrieval.pairwise_identity_diversity([_FAM_A] * 4)
    assert math.isclose(ident["pw_id_mean"], 1.0, abs_tol=1e-6)
    assert math.isclose(ident["pw_id_p95"], 1.0, abs_tol=1e-6)
    assert math.isclose(ident["effective_50id_cluster_ratio"], 0.25, abs_tol=1e-6)

    # Distinct unrelated sequences => low pw_id, 100% effective cluster ratio.
    diverse_seqs = [
        "A" * 50,
        "C" * 50,
        "D" * 50,
        "W" * 50,
    ]
    div = retrieval.pairwise_identity_diversity(diverse_seqs)
    assert div["pw_id_mean"] < 0.05
    assert div["pw_id_p95"] < 0.05
    assert math.isclose(div["effective_50id_cluster_ratio"], 1.0, abs_tol=1e-6)

    # Two tight clusters of 3 sequences each (~90% intra-cluster id, low inter-cluster id),
    # interleaved so pairwise indexing is verified across non-contiguous offsets.
    mutated_a = _mutate_every_nth(_FAM_A, mutate_every=10, seed=1)
    assert mutated_a != _FAM_A
    cluster_a = [_FAM_A, mutated_a, _FAM_A[:90] + "A" * 10]
    cluster_b = [_FAM_B, _FAM_B[:92] + "G" * 8, _FAM_B[:88] + "L" * 12]
    interleaved = [
        cluster_a[0],
        cluster_b[0],
        cluster_a[1],
        cluster_b[1],
        cluster_a[2],
        cluster_b[2],
    ]
    clustered = retrieval.pairwise_identity_diversity(interleaved, cluster_threshold=0.50)
    assert math.isclose(clustered["effective_50id_cluster_ratio"], 2.0 / 6.0, abs_tol=1e-6)
    assert clustered["pw_id_p95"] > 0.80

    # max_seqs subsampling and edge cases.
    sub = retrieval.pairwise_identity_diversity([_FAM_A] * 10, max_seqs=4)
    assert math.isclose(sub["effective_50id_cluster_ratio"], 0.25, abs_tol=1e-6)
    single = retrieval.pairwise_identity_diversity([_FAM_A])
    assert single["effective_50id_cluster_ratio"] == 1.0
    assert single["pw_id_mean"] == 0.0
    empty = retrieval.pairwise_identity_diversity([])
    assert empty["effective_50id_cluster_ratio"] == 0.0

    with pytest.raises(ValueError, match="max_seqs"):
        retrieval.pairwise_identity_diversity([_FAM_A], max_seqs=0)
    with pytest.raises(ValueError, match="cluster_threshold"):
        retrieval.pairwise_identity_diversity([_FAM_A], cluster_threshold=0.0)


def test_optional_import_guards(monkeypatch: pytest.MonkeyPatch):
    ref_db = _make_ref_db()
    monkeypatch.setattr(retrieval, "pyhmmer", None)
    with pytest.raises(ImportError, match="uv sync --extra eval"):
        retrieval.phmmer_novelty_and_retrieval([_FAM_A], ref_db)

    monkeypatch.setattr(retrieval, "pyopal", None)
    with pytest.raises(ImportError, match="uv sync --extra eval"):
        retrieval.pairwise_identity_diversity([_FAM_A, _FAM_B])
