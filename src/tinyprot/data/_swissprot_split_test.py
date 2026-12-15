"""Unit tests for MMseqs2 clustering and stratified train/val/test split construction."""

import itertools
import pathlib
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from tinyprot.data import _swissprot_split, vocab

_AA_ALPHABET = tuple(vocab.AMINO_ACIDS)


def _random_seq(rng: np.random.Generator, length: int) -> str:
    indices = rng.integers(0, len(_AA_ALPHABET), size=length)
    return "".join(_AA_ALPHABET[int(i)] for i in indices)


def test_load_clusters_tsv_and_missing_mmseqs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clusters_path = tmp_path / "clusters.tsv"
    clusters_path.write_text("C1\tC1\nC1\tM1\n\nC2\tC2\n", encoding="utf-8")
    assert _swissprot_split.load_clusters_tsv(clusters_path) == {
        "C1": "C1",
        "M1": "C1",
        "C2": "C2",
    }

    bad_path = tmp_path / "bad.tsv"
    bad_path.write_text("C1\tM1\nC2\tM1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting clusters"):
        _swissprot_split.load_clusters_tsv(bad_path)

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="MMseqs2"):
        _swissprot_split.cluster_with_mmseqs(tmp_path / "dummy.fasta", tmp_path / "work")


def test_cluster_with_mmseqs_wraps_called_process_error_as_runtime_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/mmseqs")

    def _fail_run(*_args: object, **_kwargs: object) -> None:
        raise subprocess.CalledProcessError(returncode=2, cmd=["/usr/bin/mmseqs", "easy-cluster"])

    monkeypatch.setattr(subprocess, "run", _fail_run)
    with pytest.raises(RuntimeError, match="exit code 2") as exc_info:
        _swissprot_split.cluster_with_mmseqs(tmp_path / "cleaned.fasta", tmp_path / "work")
    assert isinstance(exc_info.value.__cause__, subprocess.CalledProcessError)


def test_build_splits_stratification_cluster_sizes_and_zero_overlap() -> None:
    rng = np.random.default_rng(123)
    buckets = (128, 256)
    rows: list[dict[str, object]] = []
    member_to_rep: dict[str, str] = {}

    # 40 clusters across 4 strata: 2 buckets (128, 256) x 2 superkingdoms (1, 3),
    # 10 clusters per stratum, with 1..3 members per cluster.
    for stratum_idx, (seq_len, sk_id) in enumerate([(60, 1), (60, 3), (180, 1), (180, 3)]):
        for local_idx in range(10):
            rep_acc = f"C{stratum_idx}_{local_idx:02d}"
            cluster_size = (local_idx % 3) + 1
            for member_idx in range(cluster_size):
                acc = rep_acc if member_idx == 0 else f"{rep_acc}_M{member_idx}"
                rows.append(
                    {
                        "accession": acc,
                        "sequence": _random_seq(rng, seq_len),
                        "superkingdom_id": sk_id,
                        "all_pfam_ids": [f"PF{stratum_idx:05d}"],
                    }
                )
                member_to_rep[acc] = rep_acc

    cleaned = pd.DataFrame(rows)
    splits = _swissprot_split.build_splits(
        cleaned, member_to_rep, buckets=buckets, val_size=8, test_size=8, seed=7
    )

    assert len(splits.val) == 8
    assert len(splits.test) == 8
    assert splits.val["cluster_id"].nunique() == 8
    assert splits.test["cluster_id"].nunique() == 8
    assert set(splits.val["cluster_size"].tolist()) == {1}
    assert set(splits.test["cluster_size"].tolist()) == {1}

    # Remaining 24 clusters go to train with ALL members retained and accurate cluster_size.
    assert splits.train["cluster_id"].nunique() == 24
    expected_train_sizes = splits.train.groupby("cluster_id").size().to_dict()
    for row in splits.train.to_dict(orient="records"):
        assert row["cluster_size"] == expected_train_sizes[row["cluster_id"]]
    train_cluster_set = set(splits.train["cluster_id"].tolist())
    expected_train_accs = {acc for acc, rep in member_to_rep.items() if rep in train_cluster_set}
    assert set(splits.train["accession"].tolist()) == expected_train_accs

    # Zero cluster, accession, or sequence overlap across splits.
    val_clusters = set(splits.val["cluster_id"].tolist())
    test_clusters = set(splits.test["cluster_id"].tolist())
    assert train_cluster_set.isdisjoint(val_clusters)
    assert train_cluster_set.isdisjoint(test_clusters)
    assert val_clusters.isdisjoint(test_clusters)
    for left, right in itertools.combinations([splits.train, splits.val, splits.test], 2):
        assert set(left["accession"]).isdisjoint(set(right["accession"]))
        assert set(left["sequence"]).isdisjoint(set(right["sequence"]))

    # Balanced stratification: 4 equal strata -> 2 clusters per stratum in val and test.
    for held_out in (splits.val, splits.test):
        strata_counts = [
            (60 if len(str(row["sequence"])) < 120 else 180, int(row["superkingdom_id"]))
            for row in held_out.to_dict(orient="records")
        ]
        for expected_stratum in [(60, 1), (60, 3), (180, 1), (180, 3)]:
            assert strata_counts.count(expected_stratum) == 2

    # Determinism check with the same seed.
    splits_repeat = _swissprot_split.build_splits(
        cleaned, member_to_rep, buckets=buckets, val_size=8, test_size=8, seed=7
    )
    assert splits_repeat.val["accession"].tolist() == splits.val["accession"].tolist()
    assert splits_repeat.test["accession"].tolist() == splits.test["accession"].tolist()
