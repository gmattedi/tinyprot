"""Unit tests for shared dataset preparation helpers."""

import pathlib

import numpy as np
import pandas as pd
import pytest

from tinyprot.data import data_source, prepare_common, properties, vocab

_AA_ALPHABET = tuple(vocab.AMINO_ACIDS)


def _random_seq(rng: np.random.Generator, length: int) -> str:
    indices = rng.integers(0, len(_AA_ALPHABET), size=length)
    return "".join(_AA_ALPHABET[int(i)] for i in indices)


def test_minhash_reservoir_deduplicates_and_sorts_deterministically() -> None:
    heap: list[tuple[int, str]] = []
    in_heap_acc: dict[str, str] = {}
    records = [
        ("ACC_Z", "ACDEFGHIKL"),
        ("ACC_A", "ACDEFGHIKL"),
        ("ACC_B", "MNPQRSTVWY"),
        ("ACC_C", "GGGGGGGGGG"),
        ("ACC_D", "KKKKKKKKKK"),
    ]
    for acc, seq in records:
        prepare_common.update_minhash_reservoir(
            heap,
            in_heap_acc,
            neg_key=-prepare_common.hash_key(7, seq),
            acc=acc,
            seq=seq,
            capacity=3,
        )

    retained = prepare_common.sorted_minhash_records(heap, in_heap_acc)
    assert len(retained) == 3
    keys = [prepare_common.hash_key(7, seq) for _, seq in retained]
    assert keys == sorted(keys)

    # Full-capacity pass guarantees duplicate sequence retains lexicographically smallest acc.
    full_heap: list[tuple[int, str]] = []
    full_acc: dict[str, str] = {}
    for acc, seq in records:
        prepare_common.update_minhash_reservoir(
            full_heap,
            full_acc,
            neg_key=-prepare_common.hash_key(7, seq),
            acc=acc,
            seq=seq,
            capacity=10,
        )
    by_seq = {seq: acc for acc, seq in prepare_common.sorted_minhash_records(full_heap, full_acc)}
    assert len(by_seq) == 4
    assert by_seq["ACDEFGHIKL"] == "ACC_A"

    zero_heap: list[tuple[int, str]] = []
    zero_acc: dict[str, str] = {}
    prepare_common.update_minhash_reservoir(
        zero_heap, zero_acc, neg_key=-1, acc="ACC_0", seq="ACDEFGHIKL", capacity=0
    )
    assert zero_heap == []
    assert zero_acc == {}


def test_ensure_split_properties_reuses_precomputed_and_matches_spawn_pool() -> None:
    rng = np.random.default_rng(77)
    seqs = [_random_seq(rng, 55 + i) for i in range(16)]
    frame = pd.DataFrame({"sequence": seqs})

    single = prepare_common.ensure_split_properties(frame, threads=1)
    parallel = prepare_common.ensure_split_properties(
        frame, threads=2, parallel_min_rows=4, chunk_size=5
    )
    assert parallel.dtype == np.float32
    assert parallel.shape == (16, properties.NUM_CONT_PROPERTIES)
    assert np.array_equal(parallel, single)

    # Precomputed finite rows are preserved verbatim; NaN rows are recomputed.
    precomp = frame.copy()
    for col_idx, name in enumerate(properties.CONT_PROPERTY_NAMES):
        precomp[name] = single[:, col_idx]
    precomp.loc[0, "gravy"] = np.float32(99.0)
    precomp.loc[1, "gravy"] = np.float32("nan")
    reused = prepare_common.ensure_split_properties(precomp, threads=1)
    assert float(reused[0, properties.CONT_PROPERTY_NAMES.index("gravy")]) == 99.0
    assert np.array_equal(reused[1], single[1])
    assert prepare_common.ensure_split_properties(pd.DataFrame(columns=["sequence"])).shape == (
        0,
        properties.NUM_CONT_PROPERTIES,
    )


def test_fit_property_stats_constant_fallback_and_validation() -> None:
    const_props = np.ones((4, properties.NUM_CONT_PROPERTIES), dtype=np.float32)
    stats = prepare_common.fit_property_stats(const_props)
    assert stats.mean == (1.0,) * properties.NUM_CONT_PROPERTIES
    assert stats.std == (1.0,) * properties.NUM_CONT_PROPERTIES

    with pytest.raises(ValueError, match="empty training split"):
        prepare_common.fit_property_stats(
            np.empty((0, properties.NUM_CONT_PROPERTIES), dtype=np.float32)
        )
    with pytest.raises(ValueError, match="Expected shape"):
        prepare_common.fit_property_stats(np.ones((2, 3), dtype=np.float32))


def test_write_prepared_dataset_round_trip_with_empty_eval(tmp_path: pathlib.Path) -> None:
    train_frame = pd.DataFrame(
        [
            {
                "accession": "P1",
                "sequence": "MKTLLVAGKDEFWYHR" * 3,
                "superkingdom_id": 1,
                "fold_family_id": 2,
                "cluster_id": "P1",
                "cluster_size": 1,
                "all_pfam_ids": ["PF00001"],
            }
        ]
    )
    meta = prepare_common.write_prepared_dataset(
        train_frame,
        prepare_common.empty_split_frame(),
        prepare_common.empty_split_frame(),
        fold_families=("PF00001",),
        output_dir=tmp_path,
        threads=1,
    )
    assert (meta.num_train, meta.num_val, meta.num_test) == (1, 0, 0)
    assert data_source.DatasetMetadata.load_json(tmp_path / "metadata.json") == meta
    assert len(data_source.ProteinDataset(tmp_path / "train.parquet", meta)) == 1
    assert len(data_source.ProteinDataset(tmp_path / "val.parquet", meta)) == 0
    assert len(data_source.ProteinDataset(tmp_path / "test.parquet", meta)) == 0
