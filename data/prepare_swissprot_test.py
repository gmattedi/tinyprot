"""Unit and end-to-end tests for data/prepare_swissprot.py."""

import itertools
import pathlib

import numpy as np
import pandas as pd
import prepare_swissprot
import pytest

from tinyprot.data import data_source, properties, vocab

_AA_ALPHABET = tuple(vocab.AMINO_ACIDS)
_SPLIT_COLUMNS = (
    "accession",
    "sequence",
    "superkingdom_id",
    "all_pfam_ids",
    "cluster_id",
    "cluster_size",
)


def _random_seq(rng: np.random.Generator, length: int) -> str:
    indices = rng.integers(0, len(_AA_ALPHABET), size=length)
    return "".join(_AA_ALPHABET[int(i)] for i in indices)


def _split_row(
    accession: str,
    sequence: str,
    *,
    superkingdom_id: int = 1,
    all_pfam_ids: list[str] | None = None,
    cluster_id: str | None = None,
    cluster_size: int = 1,
) -> dict[str, object]:
    return {
        "accession": accession,
        "sequence": sequence,
        "superkingdom_id": superkingdom_id,
        "all_pfam_ids": list(all_pfam_ids) if all_pfam_ids is not None else [],
        "cluster_id": cluster_id if cluster_id is not None else accession,
        "cluster_size": cluster_size,
    }


def test_public_reexports_preserved():
    expected = (
        "SWISSPROT_STREAM_URL",
        "PrepareConfig",
        "LeakageAuditBackend",
        "SplitTables",
        "LeakageAuditResult",
        "download_swissprot_tsv",
        "parse_lineage_superkingdom",
        "parse_pfam_ids",
        "clean_swissprot_table",
        "write_fasta",
        "load_clusters_tsv",
        "cluster_with_mmseqs",
        "build_splits",
        "audit_split_leakage",
        "fit_fold_families",
        "assign_fold_family_id",
        "fit_property_stats",
        "finalize_and_write_splits",
        "prepare_swissprot",
        "main",
    )
    for name in expected:
        assert hasattr(prepare_swissprot, name)


def test_prepare_swissprot_validates_buckets_fail_fast(tmp_path: pathlib.Path):
    # max_seq_len=256 requires 258 tokens (> largest bucket 256); must fail before I/O.
    cfg = prepare_swissprot.PrepareConfig(
        output_dir=tmp_path / "out",
        input_tsv=tmp_path / "nonexistent.tsv",
        buckets=(128, 256),
        min_seq_len=32,
        max_seq_len=256,
    )
    with pytest.raises(ValueError, match="exceeds largest bucket"):
        prepare_swissprot.prepare_swissprot(cfg)


def test_train_only_metadata_fitting_ignores_val_and_test(tmp_path: pathlib.Path):
    train_seqs = [
        "MKTLLVAGKDEFWYHR" * 3,  # 48 AA
        "ACDEFGHIKLMNPQRS" * 4,  # 64 AA
        "VWYMKTLLVAGKDEFW" * 5,  # 80 AA
    ]
    # Extreme outliers in val/test with dominant Pfam PF99999 absent from train.
    val_seq = "K" * 400
    test_seq = "D" * 450

    splits = prepare_swissprot.SplitTables(
        train=pd.DataFrame(
            [
                _split_row("T1", train_seqs[0], all_pfam_ids=["PF00020", "PF00010"]),
                _split_row("T2", train_seqs[1], all_pfam_ids=["PF00010"]),
                _split_row(
                    "T3", train_seqs[2], superkingdom_id=3, all_pfam_ids=["PF00005", "PF00030"]
                ),
            ]
        ),
        val=pd.DataFrame(
            [_split_row(f"V{i}", val_seq, all_pfam_ids=["PF99999"]) for i in range(5)]
        ),
        test=pd.DataFrame(
            [
                _split_row("E1", test_seq, superkingdom_id=2),
                _split_row("E2", test_seq, superkingdom_id=2, all_pfam_ids=["PF99999", "PF00005"]),
            ]
        ),
    )

    # Top-2 on train: PF00010 (count=2), then tie between PF00005/PF00020/PF00030 -> PF00005.
    metadata = prepare_swissprot.finalize_and_write_splits(splits, tmp_path, num_fold_families=2)
    assert metadata.fold_families == ("PF00010", "PF00005")
    assert (metadata.num_train, metadata.num_val, metadata.num_test) == (3, 5, 2)

    expected_train_props = np.stack([properties.compute_properties(s) for s in train_seqs], axis=0)
    assert np.allclose(
        metadata.property_stats.mean, expected_train_props.mean(axis=0, dtype=np.float64), atol=1e-6
    )
    assert np.allclose(
        metadata.property_stats.std, expected_train_props.std(axis=0, dtype=np.float64), atol=1e-6
    )

    val_ds = data_source.ProteinDataset(tmp_path / "val.parquet", metadata)
    test_ds = data_source.ProteinDataset(tmp_path / "test.parquet", metadata)
    assert np.all(val_ds.cond_cat[:, 1] == data_source.FOLD_FAMILY_OTHER_ID)
    assert test_ds.cond_cat[:, 1].tolist() == [data_source.FOLD_FAMILY_NULL_ID, 3]


def test_fit_fold_families_ranks_by_distinct_train_clusters():
    # PF00001 appears in 5 seqs inside 1 cluster (C_BIG); PF00002 in 2 clusters; PF00003 in 1.
    pfam_lists = [["PF00001"]] * 5 + [["PF00002"], ["PF00002"], ["PF00003"]]
    cluster_ids = ["C_BIG"] * 5 + ["C_A", "C_B", "C_C"]
    assert prepare_swissprot.fit_fold_families(pfam_lists, cluster_ids, num_fold_families=2) == (
        "PF00002",
        "PF00001",
    )


@pytest.mark.parametrize(
    ("pfams", "expected"),
    (
        (("PF00005", "PF00010"), 4),
        (("PF00010", "PF00050"), 3),
        (("PF00005", "PF00010", "PF00050"), 4),
        (("PF99999",), data_source.FOLD_FAMILY_OTHER_ID),
        ((), data_source.FOLD_FAMILY_NULL_ID),
    ),
)
def test_assign_fold_family_id_rules(pfams: tuple[str, ...], expected: int):
    pfam_to_id = {
        "PF00010": data_source.FOLD_FAMILY_OFFSET + 0,
        "PF00050": data_source.FOLD_FAMILY_OFFSET + 1,
        "PF00005": data_source.FOLD_FAMILY_OFFSET + 2,
    }
    assert prepare_swissprot.assign_fold_family_id(pfams, pfam_to_id) == expected


def test_assign_fold_family_id_prevents_dead_parquet_slots(tmp_path: pathlib.Path):
    rng = np.random.default_rng(271)
    empty_split = pd.DataFrame(columns=list(_SPLIT_COLUMNS))
    splits = prepare_swissprot.SplitTables(
        train=pd.DataFrame(
            [
                _split_row(
                    "T1", _random_seq(rng, 48), all_pfam_ids=["PF00001", "PF00099"], cluster_id="C1"
                ),
                _split_row(
                    "T2", _random_seq(rng, 48), all_pfam_ids=["PF00001", "PF00099"], cluster_id="C2"
                ),
                _split_row("T3", _random_seq(rng, 48), all_pfam_ids=["PF00001"], cluster_id="C3"),
            ]
        ),
        val=empty_split,
        test=empty_split,
    )
    meta = prepare_swissprot.finalize_and_write_splits(splits, tmp_path, num_fold_families=2)
    assert meta.fold_families == ("PF00001", "PF00099")
    train_ds = data_source.ProteinDataset(tmp_path / "train.parquet", meta)
    assert train_ds.cond_cat[:, 1].tolist() == [3, 3, 2]


def test_end_to_end_pipeline_round_trip_with_protein_dataset_and_bucket_iterator(
    tmp_path: pathlib.Path,
):
    rng = np.random.default_rng(99)
    raw_rows: list[dict[str, str]] = []
    cluster_lines: list[str] = []

    lineages = [
        "cellular organisms (no rank), Bacteria (domain), Bacillota (phylum)",
        "cellular organisms (no rank), Archaea (domain), Euryarchaeota (phylum)",
        "cellular organisms (no rank), Eukaryota (domain), Metazoa (kingdom)",
        "Viruses (no rank), Duplodnaviria (realm)",
    ]
    pfam_pool = ["PF00069;", "PF00001;PF00400;", "PF00076;", ""]

    for cid in range(24):
        rep_acc = f"P{cid:05d}"
        seq_len = 50 if cid % 2 == 0 else 160
        for m_idx in range(2 if cid % 3 == 0 else 1):
            acc = rep_acc if m_idx == 0 else f"{rep_acc}_M{m_idx}"
            raw_rows.append(
                {
                    "Entry": acc,
                    "Sequence": _random_seq(rng, seq_len),
                    "Fragment": "",
                    "Taxonomic lineage": lineages[cid % len(lineages)],
                    "Pfam": pfam_pool[cid % len(pfam_pool)],
                }
            )
            cluster_lines.append(f"{rep_acc}\t{acc}")

    raw_rows.append(
        {
            "Entry": "P_FRAG_DROP",
            "Sequence": _random_seq(rng, 60),
            "Fragment": "fragment",
            "Taxonomic lineage": lineages[0],
            "Pfam": "PF00069;",
        }
    )

    input_tsv = tmp_path / "raw_swissprot.tsv"
    pd.DataFrame(raw_rows).to_csv(input_tsv, sep="\t", index=False)
    clusters_tsv = tmp_path / "precomputed_clusters.tsv"
    clusters_tsv.write_text("\n".join(cluster_lines) + "\n", encoding="utf-8")

    output_dir = tmp_path / "prepared"
    cfg = prepare_swissprot.PrepareConfig(
        output_dir=output_dir,
        input_tsv=input_tsv,
        clusters_tsv=clusters_tsv,
        work_dir=tmp_path / "work",
        buckets=(128, 256),
        min_seq_len=32,
        max_seq_len=250,
        val_size=4,
        test_size=4,
        num_fold_families=8,
        run_leakage_audit=True,
        leakage_audit_backend=prepare_swissprot.LeakageAuditBackend.PYHMMER,
        threads=1,
        seed=42,
    )
    saved_meta = prepare_swissprot.prepare_swissprot(cfg)
    loaded_meta = data_source.DatasetMetadata.load_json(output_dir / "metadata.json")
    assert loaded_meta == saved_meta
    assert (loaded_meta.num_val, loaded_meta.num_test) == (4, 4)
    assert loaded_meta.num_train >= 16

    train_ds = data_source.ProteinDataset(output_dir / "train.parquet", loaded_meta)
    val_ds = data_source.ProteinDataset(output_dir / "val.parquet", loaded_meta)
    test_ds = data_source.ProteinDataset(output_dir / "test.parquet", loaded_meta)
    assert (len(train_ds), len(val_ds), len(test_ds)) == (
        loaded_meta.num_train,
        loaded_meta.num_val,
        loaded_meta.num_test,
    )

    train_iter = data_source.BucketBatchIterator(
        train_ds, batch_size=4, buckets=(128, 256), shuffle=True, seed=0
    )
    train_batches = list(itertools.islice(train_iter, 3))
    assert len(train_batches) == 3
    for batch_item in train_batches:
        assert int(batch_item.tokens.shape[0]) == 4
        assert int(batch_item.tokens.shape[1]) in (128, 256)
        assert int(batch_item.cond_cont.shape[1]) == properties.NUM_CONT_PROPERTIES
        assert int(batch_item.cond_cat.shape[1]) == 2

    for eval_ds in (val_ds, test_ds):
        eval_batches = list(
            data_source.BucketBatchIterator(
                eval_ds, batch_size=2, buckets=(128, 256), shuffle=False
            )
        )
        assert sum(int(b.tokens.shape[0]) for b in eval_batches) == len(eval_ds)
