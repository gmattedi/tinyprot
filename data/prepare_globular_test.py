"""Unit and end-to-end tests for data/prepare_globular.py."""

import itertools
import pathlib

import numpy as np
import pandas as pd
import prepare_globular
import prepare_swissprot
import pytest

from tinyprot.data import data_source, properties, vocab

_AA_ALPHABET = tuple(vocab.AMINO_ACIDS)


def _random_seq(rng: np.random.Generator, length: int) -> str:
    indices = rng.integers(0, len(_AA_ALPHABET), size=length)
    return "".join(_AA_ALPHABET[int(i)] for i in indices)


@pytest.mark.parametrize(
    ("lines", "expected"),
    (
        (
            (
                "",
                ">MGYP001 plddt=0.92 ptm=0.88",
                "acdefghik",
                "LMNPQRSTV",
                "",
                ">MGYP002\tdesc",
                "WYACDEFGH",
            ),
            (
                ("MGYP001", "ACDEFGHIKLMNPQRSTV"),
                ("MGYP002", "WYACDEFGH"),
            ),
        ),
        (
            (
                "stray line before first header",
                ">EMPTY_SEQ",
                ">",
                "ACDEF",
                ">VALID_ONLY description",
                "  mnpqr  ",
            ),
            (("VALID_ONLY", "MNPQR"),),
        ),
    ),
)
def test_iter_fasta_records(
    lines: tuple[str, ...],
    expected: tuple[tuple[str, str], ...],
):
    assert tuple(prepare_globular.iter_fasta_records(lines)) == expected


def test_sample_globular_fasta_filtering_reproducibility_and_dedup():
    rng = np.random.default_rng(7)
    unique_seqs = [_random_seq(rng, 60) for _ in range(12)]
    records = [
        ("TOO_SHORT", "ACDEF" * 4),  # 20 AA < 50
        ("TOO_LONG", "ACDEF" * 60),  # 300 AA > 254
        ("NON_CANON", "ACDEFX" * 10),  # contains X
        *[(f"MGYP{i:03d}", seq) for i, seq in enumerate(unique_seqs)],
        ("MGYP_DUP_0", unique_seqs[0]),
    ]

    sample_a = prepare_globular.sample_globular_fasta(
        records, total_target=6, min_seq_len=50, max_seq_len=254, seed=11
    )
    sample_b = prepare_globular.sample_globular_fasta(
        reversed(records), total_target=6, min_seq_len=50, max_seq_len=254, seed=11
    )
    sample_other_seed = prepare_globular.sample_globular_fasta(
        records, total_target=6, min_seq_len=50, max_seq_len=254, seed=99
    )

    assert sample_a == sample_b
    assert sample_a != sample_other_seed
    assert len(sample_a) == 6
    assert len({seq for _, seq in sample_a}) == 6
    assert all(50 <= len(seq) <= 254 for _, seq in sample_a)
    assert all(vocab.is_canonical_sequence(seq) for _, seq in sample_a)

    # Full retention deduplicates exact duplicate sequence MGYP_DUP_0 and keeps min accession.
    all_retained = prepare_globular.sample_globular_fasta(
        records, total_target=50, min_seq_len=50, max_seq_len=254, seed=11
    )
    retained_seqs = [seq for _, seq in all_retained]
    assert len(retained_seqs) == len(set(retained_seqs)) == len(unique_seqs)
    acc_by_seq = {seq: acc for acc, seq in all_retained}
    assert acc_by_seq[unique_seqs[0]] == "MGYP000"


def _write_synthetic_swissprot_dir(
    sp_dir: pathlib.Path,
    *,
    shared_train_seq: str,
    shared_val_seq: str,
    shared_train_in_val_seq: str,
) -> data_source.DatasetMetadata:
    rng = np.random.default_rng(123)
    train_rows = [
        {
            "accession": "P_TOP_1",
            "sequence": _random_seq(rng, 70),
            "superkingdom_id": 1,
            "all_pfam_ids": ["PF00010"],
            "cluster_id": "C_TOP_1",
            "cluster_size": 4,
        },
        {
            "accession": "P_TOP_2",
            "sequence": shared_train_seq,
            "superkingdom_id": 3,
            "all_pfam_ids": ["PF00010", "PF00020"],
            "cluster_id": "C_TOP_2",
            "cluster_size": 2,
        },
        {
            "accession": "P_TOP_3",
            "sequence": shared_train_in_val_seq,
            "superkingdom_id": 2,
            "all_pfam_ids": ["PF00020"],
            "cluster_id": "C_TOP_3",
            "cluster_size": 1,
        },
        {
            "accession": "P_OTHER_1",
            "sequence": _random_seq(rng, 80),
            "superkingdom_id": 1,
            "all_pfam_ids": ["PF99999"],
            "cluster_id": "C_OTHER_1",
            "cluster_size": 3,
        },
        {
            "accession": "P_NO_PFAM",
            "sequence": _random_seq(rng, 90),
            "superkingdom_id": 1,
            "all_pfam_ids": [],
            "cluster_id": "C_NO_PFAM",
            "cluster_size": 1,
        },
        {
            "accession": "P_TOO_SHORT",
            "sequence": _random_seq(rng, 40),
            "superkingdom_id": 1,
            "all_pfam_ids": ["PF00010"],
            "cluster_id": "C_SHORT",
            "cluster_size": 1,
        },
    ]
    # Extreme outlier sequences in val/test to verify train-only PropertyStats.
    val_rows = [
        {
            "accession": "V_TOP_1",
            "sequence": "K" * 120,
            "superkingdom_id": 3,
            "all_pfam_ids": ["PF00010"],
            "cluster_id": "V_TOP_1",
            "cluster_size": 1,
        },
        {
            "accession": "V_DUP_TRAIN",
            "sequence": shared_train_in_val_seq,
            "superkingdom_id": 1,
            "all_pfam_ids": ["PF00020"],
            "cluster_id": "V_DUP_TRAIN",
            "cluster_size": 1,
        },
        {
            "accession": "V_SHARED_TEST",
            "sequence": shared_val_seq,
            "superkingdom_id": 1,
            "all_pfam_ids": ["PF00020"],
            "cluster_id": "V_SHARED_TEST",
            "cluster_size": 1,
        },
        {
            "accession": "V_OTHER",
            "sequence": _random_seq(rng, 65),
            "superkingdom_id": 1,
            "all_pfam_ids": ["PF99999"],
            "cluster_id": "V_OTHER",
            "cluster_size": 1,
        },
    ]
    test_rows = [
        {
            "accession": "E_TOP_1",
            "sequence": "D" * 130,
            "superkingdom_id": 2,
            "all_pfam_ids": ["PF00020"],
            "cluster_id": "E_TOP_1",
            "cluster_size": 1,
        },
        {
            "accession": "E_DUP_VAL",
            "sequence": shared_val_seq,
            "superkingdom_id": 1,
            "all_pfam_ids": ["PF00020"],
            "cluster_id": "E_DUP_VAL",
            "cluster_size": 1,
        },
    ]
    splits = prepare_swissprot.SplitTables(
        train=pd.DataFrame(train_rows),
        val=pd.DataFrame(val_rows),
        test=pd.DataFrame(test_rows),
    )
    return prepare_swissprot.finalize_and_write_splits(splits, sp_dir, num_fold_families=2)


def test_prepare_globular_dataset_with_swissprot_mix(tmp_path: pathlib.Path):
    rng = np.random.default_rng(42)
    shared_train_seq = _random_seq(rng, 75)
    shared_val_seq = _random_seq(rng, 85)
    shared_train_in_val_seq = _random_seq(rng, 95)

    sp_dir = tmp_path / "swissprot"
    sp_meta = _write_synthetic_swissprot_dir(
        sp_dir,
        shared_train_seq=shared_train_seq,
        shared_val_seq=shared_val_seq,
        shared_train_in_val_seq=shared_train_in_val_seq,
    )

    fasta_lines = [f">MGYP_DUP_SP\n{shared_train_seq}\n"]
    for idx in range(14):
        seq_len = 60 if idx % 2 == 0 else 180
        fasta_lines.append(f">MGYP{idx:04d} globular\n{_random_seq(rng, seq_len)}\n")
    input_fasta = tmp_path / "globular.fasta"
    input_fasta.write_text("".join(fasta_lines), encoding="utf-8")

    out_dir = tmp_path / "data_v02"
    cfg = prepare_globular.PrepareGlobularConfig(
        output_dir=out_dir,
        input_fasta=input_fasta,
        swissprot_dir=sp_dir,
        min_seq_len=50,
        max_seq_len=254,
        buckets=(128, 256),
        train_globular_size=8,
        val_globular_size=3,
        test_globular_size=3,
        max_swissprot_train=3,
        max_swissprot_val=3,
        max_swissprot_test=2,
        threads=1,
        seed=5,
    )
    saved_meta = prepare_globular.prepare_globular_dataset(cfg)
    loaded_meta = data_source.DatasetMetadata.load_json(out_dir / "metadata.json")
    assert loaded_meta == saved_meta
    assert loaded_meta.fold_families == sp_meta.fold_families

    train_ds = data_source.ProteinDataset(out_dir / "train.parquet", loaded_meta)
    val_ds = data_source.ProteinDataset(out_dir / "val.parquet", loaded_meta)
    test_ds = data_source.ProteinDataset(out_dir / "test.parquet", loaded_meta)
    assert (len(train_ds), len(val_ds), len(test_ds)) == (
        loaded_meta.num_train,
        loaded_meta.num_val,
        loaded_meta.num_test,
    )

    # Top-2 Pfam rows are prioritized ahead of OTHER; unannotated/short rows excluded.
    train_accs = set(train_ds.accessions)
    assert {"P_TOP_1", "P_TOP_2", "P_TOP_3"}.issubset(train_accs)
    assert "P_OTHER_1" not in train_accs
    assert "P_NO_PFAM" not in train_accs
    assert "P_TOO_SHORT" not in train_accs
    assert "MGYP_DUP_SP" not in train_accs

    # Exact deduplication holds strictly across train, val, and test.
    train_seqs = set(train_ds.sequences)
    val_seqs = set(val_ds.sequences)
    test_seqs = set(test_ds.sequences)
    assert len(train_seqs) == len(train_ds)
    assert len(val_seqs) == len(val_ds)
    assert len(test_seqs) == len(test_ds)
    assert train_seqs.isdisjoint(val_seqs)
    assert train_seqs.isdisjoint(test_seqs)
    assert val_seqs.isdisjoint(test_seqs)
    assert "V_DUP_TRAIN" not in set(val_ds.accessions)
    assert "E_DUP_VAL" not in set(test_ds.accessions)

    # PropertyStats are fit strictly on final train rows, ignoring val/test outliers.
    expected_train_props = np.stack(
        [properties.compute_properties(seq) for seq in train_ds.sequences], axis=0
    )
    assert np.allclose(
        loaded_meta.property_stats.mean,
        expected_train_props.mean(axis=0, dtype=np.float64),
        atol=1e-6,
    )
    assert np.allclose(
        loaded_meta.property_stats.std,
        expected_train_props.std(axis=0, dtype=np.float64),
        atol=1e-6,
    )

    # Round-trip batch iteration succeeds on all splits.
    train_iter = data_source.BucketBatchIterator(
        train_ds, batch_size=2, buckets=(128, 256), shuffle=True, seed=0
    )
    sampled_batches = list(itertools.islice(train_iter, 2))
    assert len(sampled_batches) == 2
    assert all(int(b.tokens.shape[1]) in (128, 256) for b in sampled_batches)


def test_prepare_globular_dataset_pure_globular_without_swissprot(tmp_path: pathlib.Path):
    rng = np.random.default_rng(19)
    fasta_lines = [
        f">MGYP{idx:04d}\n{_random_seq(rng, 55 if idx % 2 == 0 else 150)}\n" for idx in range(12)
    ]
    input_fasta = tmp_path / "pure_globular.fasta"
    input_fasta.write_text("".join(fasta_lines), encoding="utf-8")

    out_dir = tmp_path / "pure_out"
    cfg = prepare_globular.PrepareGlobularConfig(
        output_dir=out_dir,
        input_fasta=input_fasta,
        swissprot_dir=None,
        train_globular_size=6,
        val_globular_size=3,
        test_globular_size=3,
        threads=1,
        seed=3,
    )
    meta = prepare_globular.prepare_globular_dataset(cfg)
    assert meta.fold_families == ()
    assert (meta.num_train, meta.num_val, meta.num_test) == (6, 3, 3)

    train_ds = data_source.ProteinDataset(out_dir / "train.parquet", meta)
    assert np.all(train_ds.cond_cat == 0)
    assert np.all(train_ds.cluster_sizes == 1)
    assert train_ds.cluster_ids == train_ds.accessions
    assert all(pfams == () for pfams in train_ds.all_pfam_ids)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    (
        ({"max_seq_len": 256, "buckets": (128, 256)}, "exceeds largest bucket"),
        ({"min_seq_len": 100, "max_seq_len": 50}, "Invalid length bounds"),
        ({"train_globular_size": -1}, "quotas must be >= 0"),
        ({"threads": 0}, "threads"),
        ({"http_timeout_s": 0.0}, "http_timeout_s"),
        ({"http_timeout_s": float("nan")}, "http_timeout_s"),
        ({"http_timeout_s": float("inf")}, "http_timeout_s"),
    ),
)
def test_prepare_globular_dataset_validates_config_fail_fast(
    tmp_path: pathlib.Path,
    kwargs: dict[str, object],
    match: str,
):
    cfg = prepare_globular.PrepareGlobularConfig(
        output_dir=tmp_path / "out",
        input_fasta=tmp_path / "missing.fasta",
        swissprot_dir=None,
        **kwargs,  # ty: ignore[invalid-argument-type]
    )
    with pytest.raises(ValueError, match=match):
        prepare_globular.prepare_globular_dataset(cfg)


def test_ensure_properties_spawn_pool_matches_single_thread():
    rng = np.random.default_rng(77)
    frame = pd.DataFrame({"sequence": [_random_seq(rng, 55 + i) for i in range(16)]})
    single = prepare_globular._ensure_properties(frame, threads=1)
    parallel = prepare_globular._ensure_properties(
        frame, threads=2, parallel_min_rows=4, chunk_size=5
    )
    assert parallel.dtype == np.float32
    assert parallel.shape == (16, properties.NUM_CONT_PROPERTIES)
    assert np.array_equal(parallel, single)
