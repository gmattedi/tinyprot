"""Unit tests for DatasetMetadata, ProteinDataset, and BucketBatchIterator."""

from collections.abc import Mapping, Sequence
import itertools
import pathlib

import numpy as np
import pandas as pd
import pydantic
import pytest

from tinyprot.data import data_source, properties, vocab


def _make_metadata(
    fold_families: tuple[str, ...] = ("PF00001", "PF00002"),
) -> data_source.DatasetMetadata:
    return data_source.DatasetMetadata(
        property_stats=properties.PropertyStats(
            mean=(4.0, 0.0, 0.0, 7.0, 0.1, 0.2),
            std=(0.5, 0.1, 1.0, 2.0, 0.05, 0.1),
        ),
        fold_families=fold_families,
        num_train=100,
        num_val=10,
        num_test=10,
    )


def _protein_row(
    accession: str,
    sequence: str,
    *,
    superkingdom_id: int = 1,
    fold_family_id: int = 2,
    cluster_id: str | None = None,
    cluster_size: int = 1,
    all_pfam_ids: object = None,
) -> dict[str, object]:
    return {
        "accession": accession,
        "sequence": sequence,
        "superkingdom_id": superkingdom_id,
        "fold_family_id": fold_family_id,
        "cluster_id": cluster_id if cluster_id is not None else accession,
        "cluster_size": cluster_size,
        "all_pfam_ids": [] if all_pfam_ids is None else all_pfam_ids,
    }


def _write_parquet(
    path: pathlib.Path,
    rows: Sequence[Mapping[str, object]],
) -> pathlib.Path:
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def test_dataset_metadata_json_round_trip_and_pfam_lookup(tmp_path: pathlib.Path):
    meta = _make_metadata(("PF00069", "PF00001", "PF00400"))
    json_path = tmp_path / "nested" / "metadata.json"
    meta.save_json(json_path)

    loaded = data_source.DatasetMetadata.load_json(json_path)
    assert loaded == meta
    expected_ids = {
        None: 0,
        "": 0,
        "   ": 0,
        "PF00069": 2,
        "PF00001": 3,
        "PF00400": 4,
        "PF99999": 1,
    }
    for pfam_id, expected in expected_ids.items():
        assert loaded.family_id_for_pfam(pfam_id) == expected


@pytest.mark.parametrize(
    ("fold_families", "match"),
    (
        (("PF00001", "PF00001"), "Duplicate"),
        ((" PF00001",), "non-empty stripped"),
    ),
)
def test_dataset_metadata_rejects_duplicate_or_blank_pfam(
    fold_families: tuple[str, ...],
    match: str,
):
    with pytest.raises(pydantic.ValidationError, match=match):
        data_source.DatasetMetadata(
            property_stats=_make_metadata().property_stats,
            fold_families=fold_families,
            num_train=1,
            num_val=0,
            num_test=0,
        )


def test_protein_dataset_computes_properties_on_the_fly_and_loads_precomputed(
    tmp_path: pathlib.Path,
):
    meta = _make_metadata()
    seq_a, seq_b = "MKTLLVAGKDEFWYHR", "AAAAAAAAAA"
    base_rows = [
        _protein_row(
            "P00001", seq_a, cluster_id="C1", cluster_size=3, all_pfam_ids=["PF00001", "PF00002"]
        ),
        _protein_row(
            "P00002",
            seq_b,
            superkingdom_id=3,
            fold_family_id=0,
            cluster_id="C2",
            all_pfam_ids=["PF00002", "PF00999"],
        ),
    ]

    # Without precomputed continuous columns -> computed on the fly.
    ds_raw = data_source.ProteinDataset(_write_parquet(tmp_path / "raw.parquet", base_rows), meta)
    assert len(ds_raw) == 2
    assert ds_raw.all_pfam_ids == (("PF00001", "PF00002"), ("PF00002", "PF00999"))

    ex0 = ds_raw[0]
    assert vocab.decode_tokens(ex0.tokens) == seq_a
    expected_norm = meta.property_stats.normalize(properties.compute_properties(seq_a))
    assert np.allclose(ex0.cond_cont, expected_norm)
    assert np.all(ex0.cond_cont_mask)
    assert np.array_equal(ex0.cond_cat, np.array([1, 2], dtype=np.int32))

    # With precomputed continuous columns including a NaN -> mask False and value 0.0.
    precomp_rows = [
        {**row, **properties.compute_properties_dict(str(row["sequence"]))} for row in base_rows
    ]
    precomp_rows[0]["all_pfam_ids"] = "PF00001;PF00002"
    precomp_rows[1]["all_pfam_ids"] = "PF00002;PF00999"
    precomp_rows[1]["gravy"] = float("nan")
    ds_precomp = data_source.ProteinDataset(
        _write_parquet(tmp_path / "precomp.parquet", precomp_rows), meta
    )

    assert ds_precomp.all_pfam_ids == (("PF00001", "PF00002"), ("PF00002", "PF00999"))
    assert np.allclose(ds_precomp[0].cond_cont, ds_raw[0].cond_cont)
    ex1 = ds_precomp[1]
    gravy_idx = properties.CONT_PROPERTY_NAMES.index("gravy")
    assert bool(ex1.cond_cont_mask[gravy_idx]) is False
    assert float(ex1.cond_cont[gravy_idx]) == 0.0


def test_protein_dataset_rejects_missing_columns(tmp_path: pathlib.Path):
    bad_path = _write_parquet(tmp_path / "bad.parquet", [{"accession": "P1", "sequence": "MKT"}])
    with pytest.raises(ValueError, match="missing required columns"):
        data_source.ProteinDataset(bad_path, _make_metadata())


def test_bucket_iterator_eval_visits_every_sequence_once(tmp_path: pathlib.Path):
    meta = _make_metadata()
    # Mix lengths across two buckets: 16 and 32 (token lengths = seq_len + 2).
    seqs = [
        "M" + "A" * 5,  # 8 tokens -> bucket 16
        "M" + "C" * 18,  # 20 tokens -> bucket 32
        "M" + "D" * 10,  # 12 tokens -> bucket 16
        "M" + "E" * 24,  # 26 tokens -> bucket 32
        "M" + "F" * 13,  # 15 tokens -> bucket 16
    ]
    rows = [_protein_row(f"P{idx}", seq, cluster_id=f"C{idx}") for idx, seq in enumerate(seqs)]
    ds = data_source.ProteinDataset(_write_parquet(tmp_path / "val.parquet", rows), meta)
    iterator = data_source.BucketBatchIterator(ds, batch_size=2, buckets=(16, 32), shuffle=False)

    batches = list(iterator)
    assert [(int(b.tokens.shape[0]), int(b.tokens.shape[1])) for b in batches] == [
        (2, 16),
        (1, 16),
        (2, 32),
    ]

    visited = [vocab.decode_tokens(np.asarray(row_tok)) for b in batches for row_tok in b.tokens]
    assert visited == [seqs[0], seqs[2], seqs[4], seqs[1], seqs[3]]
    second_pass = [
        vocab.decode_tokens(np.asarray(row_tok)) for b in iterator for row_tok in b.tokens
    ]
    assert second_pass == visited


def test_bucket_iterator_train_emits_full_batches_and_cluster_balances(tmp_path: pathlib.Path):
    meta = _make_metadata()
    # 1 singleton cluster (superkingdom 1) vs 20 members of a large cluster (superkingdom 2).
    # With gamma=0.75: expected singleton fraction = 1 / (1 + 20^0.25) ~= 0.321 (uniform ~= 0.048).
    rows = [
        _protein_row("SINGLETON", "MKTLLVAGK", cluster_id="C_SINGLE", all_pfam_ids=["PF00001"]),
        *[
            _protein_row(
                f"BIG_{idx}",
                "ACDEFGHIK" if idx % 2 == 0 else "ACDEFGHIKLMNPQRSTVWY",
                superkingdom_id=2,
                fold_family_id=3,
                cluster_id="C_BIG",
                cluster_size=20,
                all_pfam_ids=["PF00002"],
            )
            for idx in range(20)
        ],
    ]

    ds = data_source.ProteinDataset(_write_parquet(tmp_path / "train.parquet", rows), meta)
    train_iter = data_source.BucketBatchIterator(
        ds,
        batch_size=8,
        buckets=(16, 32),
        shuffle=True,
        cluster_balance_gamma=0.75,
        seed=42,
    )

    batches = list(itertools.islice(train_iter, 80))
    assert len(batches) == 80
    for b in batches:
        assert int(b.tokens.shape[0]) == 8
        assert int(b.tokens.shape[1]) in (16, 32)

    superkingdoms = np.concatenate([np.asarray(b.cond_cat[:, 0]) for b in batches])
    assert 0.22 < float(np.mean(superkingdoms == 1)) < 0.42

    first_repeat = next(iter(train_iter))
    assert np.array_equal(np.asarray(first_repeat.tokens), np.asarray(batches[0].tokens))


@pytest.mark.parametrize(
    ("gamma", "pseudocount", "expected_ratio"),
    (
        (0.0, 2.0, 1.0),
        (0.5, 0.0, 100.0**0.5),
        (0.5, 2.0, (102.0 / 3.0) ** 0.5),
    ),
)
def test_compute_cluster_weights_pseudocount_dampens_singletons(
    gamma: float,
    pseudocount: float,
    expected_ratio: float,
):
    sizes = np.array([1, 100], dtype=np.int32)
    probs = data_source.compute_cluster_weights(sizes, gamma=gamma, pseudocount=pseudocount)
    assert np.isclose(probs.sum(), 1.0)
    assert np.isclose(probs[0] / probs[1], expected_ratio, rtol=1e-6)
    if gamma > 0.0 and pseudocount > 0.0:
        raw_probs = data_source.compute_cluster_weights(sizes, gamma=gamma, pseudocount=0.0)
        assert probs[0] < raw_probs[0]


@pytest.mark.parametrize(
    ("batch_size", "buckets", "shuffle", "gamma", "pseudocount", "match"),
    (
        (2, (16,), False, 0.75, 0.0, "exceeding largest bucket"),
        (0, (32,), False, 0.75, 0.0, "batch_size must be positive"),
        (2, (32,), True, -0.1, 0.0, "finite and non-negative"),
        (2, (32,), True, float("nan"), 0.0, "finite and non-negative"),
        (2, (32,), True, float("inf"), 0.0, "finite and non-negative"),
        (2, (32,), True, float("-inf"), 0.0, "finite and non-negative"),
        (2, (32,), True, 0.5, -1.0, "finite and non-negative"),
        (2, (32,), True, 0.5, float("nan"), "finite and non-negative"),
    ),
)
def test_bucket_iterator_validation(
    tmp_path: pathlib.Path,
    batch_size: int,
    buckets: tuple[int, ...],
    *,
    shuffle: bool,
    gamma: float,
    pseudocount: float,
    match: str,
):
    ds = data_source.ProteinDataset(
        _write_parquet(
            tmp_path / "small.parquet",
            [_protein_row("P1", "A" * 20, fold_family_id=0, cluster_id="C1")],
        ),
        _make_metadata(),
    )
    with pytest.raises(ValueError, match=match):
        data_source.BucketBatchIterator(
            ds,
            batch_size=batch_size,
            buckets=buckets,
            shuffle=shuffle,
            cluster_balance_gamma=gamma,
            cluster_balance_pseudocount=pseudocount,
        )


@pytest.mark.parametrize(
    ("raw", "expected"),
    (
        (None, ()),
        (pd.NA, ()),
        (float("nan"), ()),
        (np.float32("nan"), ()),
        ("PF00001; PF00002 ; ", ("PF00001", "PF00002")),
        ([None, pd.NA, float("nan"), " PF00001 ", ""], ("PF00001",)),
    ),
)
def test_parse_pfam_list_handles_missing_values(raw: object, expected: tuple[str, ...]):
    assert data_source._parse_pfam_list(raw) == expected
