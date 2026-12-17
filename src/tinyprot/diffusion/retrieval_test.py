"""Unit tests for pyhmmer homology retrieval and pyopal pairwise diversity."""

from collections.abc import Callable, Sequence
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from tinyprot.data import vocab
from tinyprot.diffusion import retrieval

if TYPE_CHECKING:
    from pyhmmer import easel as pyhmmer_easel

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


def _mutate_positions(seq: str, keep_pred: Callable[[int], bool], seed: int) -> str:
    """Mutates residues where ``not keep_pred(idx)`` to a distinct canonical AA."""
    rng = np.random.default_rng(seed)
    chars = list(seq)
    for idx, ch in enumerate(chars):
        if keep_pred(idx):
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
    assert len(_make_ref_db()) == 3
    with pytest.raises(ValueError, match="equal length"):
        retrieval.ReferenceDatabase(
            accessions=("P1", "P2"),
            sequences=(_FAM_A,),
            fold_family_ids=(1,),
            all_pfam_ids=(frozenset({"PF00001"}),),
            superkingdom_ids=(1,),
        )


def test_phmmer_exact_match_and_family_retrieval():
    res = retrieval.phmmer_novelty_and_retrieval(
        [_FAM_A, _FAM_B],
        _make_ref_db(),
        target_pfams=["PF99999", "PF00002"],
        target_superkingdoms=[1, 2],
        evalue_threshold=1e-3,
        cpus=1,
    )
    for key in (
        "exact_match_rate",
        "median_nn_id",
        "max_nn_id",
        "frac_nn_id_gt_50",
        "frac_nn_id_gt_80",
        "hit_rate_e1e3",
        "family_top1_acc",
        "family_top5_acc",
        "superkingdom_top1_acc",
    ):
        assert math.isclose(res[key], 1.0, abs_tol=1e-6)
    # Exact matches have nn_id == 1.0 >= 0.50 so novel accuracy must be 0.0.
    assert math.isclose(res["novel_family_top1_acc"], 0.0)
    assert math.isclose(res["novel_family_top1_acc_40"], 0.0)


def test_phmmer_novel_homolog_and_unrelated_query():
    # Keep 40% positions identical (idx % 5 in {0, 1}) -> strong E-value with nn_id in (0.25, 0.50).
    remote_homolog = _mutate_positions(_FAM_A, lambda idx: idx % 5 in (0, 1), seed=7)
    res = retrieval.phmmer_novelty_and_retrieval(
        [remote_homolog, "W" * 60],
        _make_ref_db(),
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


def test_phmmer_empty_inputs_and_empty_db():
    ref_db = _make_ref_db()
    empty_res = retrieval.phmmer_novelty_and_retrieval(
        [], ref_db, target_pfams=[], target_superkingdoms=[]
    )
    assert (
        empty_res["exact_match_rate"],
        empty_res["family_top1_acc"],
        empty_res["superkingdom_top1_acc"],
    ) == (0.0, 0.0, 0.0)

    empty_db = retrieval.ReferenceDatabase(
        accessions=(), sequences=(), fold_family_ids=(), all_pfam_ids=(), superkingdom_ids=()
    )
    no_ref = retrieval.phmmer_novelty_and_retrieval([_FAM_A], empty_db)
    assert (no_ref["hit_rate_e1e3"], no_ref["max_nn_id"]) == (0.0, 0.0)


def test_phmmer_novelty_by_group_runs_single_search_and_matches_splits(
    monkeypatch: pytest.MonkeyPatch,
):
    ref_db = _make_ref_db()
    uncond = [_FAM_A, "W" * 60]
    cond = [_FAM_B]
    expected_uncond = retrieval.phmmer_novelty_and_retrieval(uncond, ref_db)
    expected_cond = retrieval.phmmer_novelty_and_retrieval(cond, ref_db)
    expected_all = retrieval.phmmer_novelty_and_retrieval([*uncond, *cond], ref_db)

    real_search = retrieval._run_phmmer_search
    calls = 0

    def _counting_search(
        seqs: Sequence[str],
        db: retrieval.ReferenceDatabase,
        exact: np.ndarray,
        evalue: float,
        cpus: int,
    ) -> tuple[np.ndarray, np.ndarray, tuple[tuple[int, ...], ...]]:
        nonlocal calls
        calls += 1
        return real_search(seqs, db, exact, evalue, cpus)

    monkeypatch.setattr(retrieval, "_run_phmmer_search", _counting_search)
    grouped = retrieval.phmmer_novelty_by_group(
        {"novelty_uncond": uncond, "novelty_cond": cond},
        ref_db,
        combined_key="novelty",
    )
    assert calls == 1
    assert grouped["novelty_uncond"] == expected_uncond
    assert grouped["novelty_cond"] == expected_cond
    assert grouped["novelty"] == expected_all
    assert retrieval.phmmer_novelty_by_group({"a": [], "b": []}, ref_db, combined_key="all") == {}


def test_digitize_reference_database_reuses_targets_with_identical_metrics(
    monkeypatch: pytest.MonkeyPatch,
):
    ref_db = _make_ref_db()
    queries = [_FAM_A, _mutate_positions(_FAM_B, lambda idx: idx % 5 in (0, 1), seed=3), "W" * 60]
    pfams = ["PF00001", "PF00002", None]
    sks = [1, 2, None]
    expected = retrieval.phmmer_novelty_and_retrieval(
        queries, ref_db, target_pfams=pfams, target_superkingdoms=sks, cpus=1
    )

    real_digitize = retrieval._digitize_sequences
    prefixes_seen: list[str] = []

    def _recording_digitize(
        sequences: Sequence[str], alphabet: "pyhmmer_easel.Alphabet", *, prefix: str
    ) -> tuple[Any, ...]:
        prefixes_seen.append(prefix)
        return real_digitize(sequences, alphabet, prefix=prefix)

    monkeypatch.setattr(retrieval, "_digitize_sequences", _recording_digitize)
    digitized_db = retrieval.digitize_reference_database(ref_db)
    assert digitized_db.digital_targets is not None
    assert digitized_db == ref_db
    # Idempotent: calling again does not re-digitize.
    assert retrieval.digitize_reference_database(digitized_db) is digitized_db
    assert prefixes_seen == ["ref"]

    prefixes_seen.clear()
    res_first = retrieval.phmmer_novelty_and_retrieval(
        queries, digitized_db, target_pfams=pfams, target_superkingdoms=sks, cpus=1
    )
    res_second = retrieval.phmmer_novelty_by_group(
        {"a": queries[:2], "b": queries[2:]}, digitized_db
    )
    assert prefixes_seen == ["q", "q"]
    assert res_first == expected
    assert res_second["a"] == retrieval.phmmer_novelty_and_retrieval(queries[:2], ref_db, cpus=1)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    (
        ({"target_pfams": ["PF00001", "PF00002"]}, "target_pfams length"),
        ({"target_superkingdoms": [1, 2]}, "target_superkingdoms length"),
        ({"evalue_threshold": 0.0}, "evalue_threshold"),
        ({"cpus": 0}, "cpus"),
    ),
)
def test_phmmer_validation_errors(kwargs: dict[str, Any], match: str):
    with pytest.raises(ValueError, match=match):
        retrieval.phmmer_novelty_and_retrieval([_FAM_A], _make_ref_db(), **kwargs)


@pytest.mark.parametrize(
    ("seqs", "pfams", "sks", "expected_rate", "expected_max_id"),
    (
        ([""], ["PF00001"], [1], 0.0, 0.0),
        (["", _FAM_A], ["PF00001", "PF00001"], [1, 1], 0.5, 1.0),
    ),
)
def test_phmmer_handles_empty_query_strings(
    seqs: list[str], pfams: list[str], sks: list[int], expected_rate: float, expected_max_id: float
):
    res = retrieval.phmmer_novelty_and_retrieval(
        seqs, _make_ref_db(), target_pfams=pfams, target_superkingdoms=sks, cpus=1
    )
    for key in ("exact_match_rate", "hit_rate_e1e3", "family_top1_acc", "superkingdom_top1_acc"):
        assert math.isclose(res[key], expected_rate)
    assert math.isclose(res["max_nn_id"], expected_max_id, abs_tol=1e-6)


def test_pairwise_identity_diversity_identical_diverse_and_clustered():
    ident = retrieval.pairwise_identity_diversity([_FAM_A] * 4)
    assert math.isclose(ident["pw_id_mean"], 1.0, abs_tol=1e-6)
    assert math.isclose(ident["pw_id_p95"], 1.0, abs_tol=1e-6)
    assert math.isclose(ident["effective_50id_cluster_ratio"], 0.25, abs_tol=1e-6)

    div = retrieval.pairwise_identity_diversity(["A" * 50, "C" * 50, "D" * 50, "W" * 50])
    assert div["pw_id_mean"] < 0.05
    assert div["pw_id_p95"] < 0.05
    assert math.isclose(div["effective_50id_cluster_ratio"], 1.0, abs_tol=1e-6)

    mutated_a = _mutate_positions(_FAM_A, lambda idx: idx % 10 != 0, seed=1)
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

    sub = retrieval.pairwise_identity_diversity([_FAM_A] * 10, max_seqs=4)
    assert math.isclose(sub["effective_50id_cluster_ratio"], 0.25, abs_tol=1e-6)
    assert retrieval.pairwise_identity_diversity([_FAM_A])["effective_50id_cluster_ratio"] == 1.0
    assert retrieval.pairwise_identity_diversity([_FAM_A])["pw_id_mean"] == 0.0
    assert retrieval.pairwise_identity_diversity([])["effective_50id_cluster_ratio"] == 0.0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    (({"max_seqs": 0}, "max_seqs"), ({"cluster_threshold": 0.0}, "cluster_threshold")),
)
def test_pairwise_identity_validation_errors(kwargs: dict[str, Any], match: str):
    with pytest.raises(ValueError, match=match):
        retrieval.pairwise_identity_diversity([_FAM_A], **kwargs)


@pytest.mark.parametrize(
    ("dep_name", "call"),
    (
        ("pyhmmer", lambda: retrieval.phmmer_novelty_and_retrieval([_FAM_A], _make_ref_db())),
        ("pyhmmer", lambda: retrieval.digitize_reference_database(_make_ref_db())),
        ("pyopal", lambda: retrieval.pairwise_identity_diversity([_FAM_A, _FAM_B])),
    ),
)
def test_optional_import_guards(
    monkeypatch: pytest.MonkeyPatch, dep_name: str, call: Callable[[], object]
):
    monkeypatch.setattr(retrieval, dep_name, None)
    with pytest.raises(ImportError, match="uv sync --extra eval"):
        call()
