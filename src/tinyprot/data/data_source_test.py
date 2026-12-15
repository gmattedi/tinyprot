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
    assert loaded.family_id_for_pfam(None) == 0
    assert loaded.family_id_for_pfam("") == 0
    assert loaded.family_id_for_pfam("   ") == 0
    assert loaded.family_id_for_pfam("PF00069") == 2
    assert loaded.family_id_for_pfam("PF00001") == 3
    assert loaded.family_id_for_pfam("PF00400") == 4
    assert loaded.family_id_for_pfam("PF99999") == 1


def test_dataset_metadata_rejects_duplicate_or_blank_pfam():
    stats = _make_metadata().property_stats
    with pytest.raises(pydantic.ValidationError, match="Duplicate"):
        data_source.DatasetMetadata(
            property_stats=stats,
            fold_families=("PF00001", "PF00001"),
            num_train=1,
            num_val=0,
            num_test=0,
        )
    with pytest.raises(pydantic.ValidationError, match="non-empty stripped"):
        data_source.DatasetMetadata(
            property_stats=stats,
            fold_families=(" PF00001",),
            num_train=1,
            num_val=0,
            num_test=0,
        )


def test_protein_dataset_computes_properties_on_the_fly_and_loads_precomputed(
    tmp_path: pathlib.Path,
):
    meta = _make_metadata()
    seq_a = "MKTLLVAGKDEFWYHR"
    seq_b = "AAAAAAAAAA"
    base_rows = [
        {
            "accession": "P00001",
            "sequence": seq_a,
            "superkingdom_id": 1,
            "fold_family_id": 2,
            "cluster_id": "C1",
            "cluster_size": 3,
            "all_pfam_ids": ["PF00001", "PF00002"],
        },
        {
            "accession": "P00002",
            "sequence": seq_b,
            "superkingdom_id": 3,
            "fold_family_id": 0,
            "cluster_id": "C2",
            "cluster_size": 1,
            "all_pfam_ids": ["PF00002", "PF00999"],
        },
    ]

    # Without precomputed continuous columns -> computed on the fly.
    on_the_fly_path = _write_parquet(tmp_path / "raw.parquet", base_rows)
    ds_raw = data_source.ProteinDataset(on_the_fly_path, meta)

    assert len(ds_raw) == 2
    assert ds_raw.all_pfam_ids == (("PF00001", "PF00002"), ("PF00002", "PF00999"))

    ex0 = ds_raw[0]
    assert vocab.decode_tokens(ex0.tokens) == seq_a
    expected_norm = meta.property_stats.normalize(properties.compute_properties(seq_a))
    assert np.allclose(ex0.cond_cont, expected_norm)
    assert np.all(ex0.cond_cont_mask)
    assert np.array_equal(ex0.cond_cat, np.array([1, 2], dtype=np.int32))

    # With precomputed continuous columns including a NaN -> mask False and value 0.0.
    precomp_rows: list[dict[str, object]] = []
    for row in base_rows:
        enriched: dict[str, object] = dict(row)
        enriched.update(properties.compute_properties_dict(str(row["sequence"])))
        precomp_rows.append(enriched)
    precomp_rows[0]["all_pfam_ids"] = "PF00001;PF00002"
    precomp_rows[1]["all_pfam_ids"] = "PF00002;PF00999"
    precomp_rows[1]["gravy"] = float("nan")
    precomp_path = _write_parquet(tmp_path / "precomp.parquet", precomp_rows)
    ds_precomp = data_source.ProteinDataset(precomp_path, meta)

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
    rows = [
        {
            "accession": f"P{idx}",
            "sequence": seq,
            "superkingdom_id": 1,
            "fold_family_id": 2,
            "cluster_id": f"C{idx}",
            "cluster_size": 1,
            "all_pfam_ids": [],
        }
        for idx, seq in enumerate(seqs)
    ]
    ds = data_source.ProteinDataset(_write_parquet(tmp_path / "val.parquet", rows), meta)
    iterator = data_source.BucketBatchIterator(
        ds,
        batch_size=2,
        buckets=(16, 32),
        shuffle=False,
    )

    batches = list(iterator)
    # Bucket 16 has 3 seqs (batches of 2 and 1); bucket 32 has 2 seqs (1 batch of 2).
    assert [(int(b.tokens.shape[0]), int(b.tokens.shape[1])) for b in batches] == [
        (2, 16),
        (1, 16),
        (2, 32),
    ]

    visited = [vocab.decode_tokens(np.asarray(row_tok)) for b in batches for row_tok in b.tokens]
    assert visited == [seqs[0], seqs[2], seqs[4], seqs[1], seqs[3]]

    # Determinism check: a second pass produces identical order.
    second_pass = [
        vocab.decode_tokens(np.asarray(row_tok)) for b in iterator for row_tok in b.tokens
    ]
    assert second_pass == visited


def test_bucket_iterator_train_emits_full_batches_and_cluster_balances(tmp_path: pathlib.Path):
    meta = _make_metadata()
    # 1 singleton cluster (superkingdom 1) vs 20 members of a large cluster (superkingdom 2).
    # With gamma=0.75: singleton weight = 1.0, each large-cluster member has weight 20^-0.75,
    # so expected singleton fraction = 1 / (1 + 20 * 20^-0.75) = 1 / (1 + 20^0.25) ~= 0.321.
    # Under uniform sampling (gamma=0), singleton fraction would be 1 / 21 ~= 0.048.
    rows: list[dict[str, object]] = [
        {
            "accession": "SINGLETON",
            "sequence": "MKTLLVAGK",  # 11 tokens -> bucket 16
            "superkingdom_id": 1,
            "fold_family_id": 2,
            "cluster_id": "C_SINGLE",
            "cluster_size": 1,
            "all_pfam_ids": ["PF00001"],
        }
    ]
    for idx in range(20):
        seq = "ACDEFGHIK" if idx % 2 == 0 else "ACDEFGHIKLMNPQRSTVWY"
        rows.append(
            {
                "accession": f"BIG_{idx}",
                "sequence": seq,
                "superkingdom_id": 2,
                "fold_family_id": 3,
                "cluster_id": "C_BIG",
                "cluster_size": 20,
                "all_pfam_ids": ["PF00002"],
            }
        )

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
    singleton_rate = float(np.mean(superkingdoms == 1))
    # True rate is ~0.321 (far above uniform 0.048).
    assert 0.22 < singleton_rate < 0.42

    # Re-iterating with the same seed reproduces the exact same first batch.
    first_repeat = next(iter(train_iter))
    assert np.array_equal(np.asarray(first_repeat.tokens), np.asarray(batches[0].tokens))


def test_bucket_iterator_validation(tmp_path: pathlib.Path):
    meta = _make_metadata()
    rows = [
        {
            "accession": "P1",
            "sequence": "A" * 20,  # 22 tokens
            "superkingdom_id": 1,
            "fold_family_id": 0,
            "cluster_id": "C1",
            "cluster_size": 1,
            "all_pfam_ids": [],
        }
    ]
    ds = data_source.ProteinDataset(_write_parquet(tmp_path / "small.parquet", rows), meta)

    with pytest.raises(ValueError, match="exceeding largest bucket"):
        data_source.BucketBatchIterator(ds, batch_size=2, buckets=(16,), shuffle=False)
    with pytest.raises(ValueError, match="batch_size must be positive"):
        data_source.BucketBatchIterator(ds, batch_size=0, buckets=(32,), shuffle=False)
    for bad_gamma in (-0.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite and non-negative"):
            data_source.BucketBatchIterator(
                ds,
                batch_size=2,
                buckets=(32,),
                shuffle=True,
                cluster_balance_gamma=bad_gamma,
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
