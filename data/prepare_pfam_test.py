"""Unit and end-to-end tests for data/prepare_pfam.py."""

import gzip
import itertools
import logging
import pathlib

import numpy as np
import pandas as pd
import prepare_pfam
import pytest

from tinyprot.data import data_source, properties, vocab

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


def _kmer_jaccard(seq_a: str, seq_b: str, k: int) -> float:
    kmers_a = {seq_a[i : i + k] for i in range(len(seq_a) - k + 1)}
    kmers_b = {seq_b[i : i + k] for i in range(len(seq_b) - k + 1)}
    return len(kmers_a & kmers_b) / len(kmers_a | kmers_b)


@pytest.mark.parametrize(
    ("chunks", "expected"),
    (
        ((), ()),
        ((b"line1\nli", b"ne2\nline3"), ("line1", "line2", "line3")),
        (
            tuple(bytes([b]) for b in b"a\nbc\n"),
            ("a", "bc"),
        ),
        (
            tuple(
                gzip.compress(b"alpha\nbeta\ngamma\n")[i : i + 7]
                for i in range(0, len(gzip.compress(b"alpha\nbeta\ngamma\n")), 7)
            ),
            ("alpha", "beta", "gamma"),
        ),
        (
            (gzip.compress(b"part1\npart2\n") + gzip.compress(b"part3\npart4"),),
            ("part1", "part2", "part3", "part4"),
        ),
    ),
)
def test_iter_decompressed_lines(chunks: tuple[bytes, ...], expected: tuple[str, ...]):
    assert tuple(prepare_pfam.iter_decompressed_lines(chunks)) == expected


def _hmm_block(identifier: str, acc: str, desc: str, entry_type: str, ml: str) -> list[str]:
    return [
        f"#=GF ID   {identifier}",
        f"#=GF AC   {acc}",
        f"#=GF DE   {desc}",
        f"#=GF TP   {entry_type}",
        f"#=GF ML   {ml}",
        "//",
    ]


def test_parse_pfam_hmm_dat_filters_globular_domains():
    lines = [
        "# STOCKHOLM 1.0",
        *_hmm_block(
            "023R_N", "PF51254.1", "Putative 023R globular N-terminal domain", "Domain", "141"
        ),
        *_hmm_block("Kinase_fam", "PF00001.20", "Protein kinase family", "Family", "150"),
        *_hmm_block("Short_dom", "PF00002.1", "Short globular domain", "Domain", "40"),
        *_hmm_block("Long_dom", "PF00003.1", "Long globular domain", "Domain", "300"),
        *_hmm_block("7tm_1", "PF00004.5", "Seven receptor domain", "Domain", "180"),
        *_hmm_block("Good_ID", "PF00005.2", "Putative Transmembrane beta barrel", "Domain", "120"),
        *_hmm_block("Bad_ML", "PF00006.1", "Malformed model length", "Domain", "not_an_int"),
        *_hmm_block("SH3_like", "PF00018.30", "SH3 fold domain", "Domain", "55")[:-1],
    ]
    eligible = prepare_pfam.parse_pfam_hmm_dat(lines, min_model_len=55, max_model_len=240)
    assert set(eligible.keys()) == {"PF51254", "PF00018"}
    assert eligible["PF51254"] == prepare_pfam.PfamFamilyInfo(
        accession="PF51254",
        identifier="023R_N",
        description="Putative 023R globular N-terminal domain",
        entry_type="Domain",
        model_length=141,
    )
    assert eligible["PF00018"].model_length == 55


@pytest.mark.parametrize(
    ("header", "expected"),
    (
        (">Q6YH71_9VIRU/4-144 Q6YH71.1 PF51254.1;023R_N;", ("Q6YH71_9VIRU/4-144", "PF51254")),
        (">A0A001/1-90 PF00018.29;SH3_1;", ("A0A001/1-90", "PF00018")),
        (">ONLY_ACC", None),
        (">ACC NO_PFAM_TOKEN", None),
        ("not_a_header PF00001.1", None),
    ),
)
def test_parse_pfam_fasta_header(header: str, expected: tuple[str, str] | None):
    assert prepare_pfam.parse_pfam_fasta_header(header) == expected


def test_iter_pfam_fasta_records_skips_ineligible_families():
    lines = [
        ">SKIP1/1-60 U1.1 PF99999.1;BAD;",
        "ACDEFGHIKL",
        ">KEEP1/1-60 U2.1 PF00010.2;GOOD;",
        "acdef",
        "GHIKL",
        "",
        ">KEEP2/5-65 U3.1 PF00010.2;GOOD;",
        "MNPQR",
    ]
    records = tuple(
        prepare_pfam.iter_pfam_fasta_records(lines, eligible_families=frozenset({"PF00010"}))
    )
    assert records == (
        ("PF00010", "KEEP1/1-60", "ACDEFGHIKL"),
        ("PF00010", "KEEP2/5-65", "MNPQR"),
    )


def test_select_top_pfam_families_streaming_tiebreak_and_non_contiguous(
    caplog: pytest.LogCaptureFixture,
):
    rng = np.random.default_rng(13)
    f1_seqs = [_random_seq(rng, 60) for _ in range(5)]
    f2_seqs = [_random_seq(rng, 60) for _ in range(5)]
    f3_seqs = [_random_seq(rng, 60) for _ in range(3)]
    f4_seqs = [_random_seq(rng, 60) for _ in range(6)]
    records = [
        # PF00020 and PF00010 both have 5 valid records -> PF00010 wins tie-break.
        *[("PF00020", f"B{i}", s) for i, s in enumerate(f2_seqs)],
        ("PF00020", "B_SHORT", "ACDEF"),
        ("PF00020", "B_NONCANON", "ACDEFX" * 10),
        *[("PF00010", f"A{i}", s) for i, s in enumerate(f1_seqs)],
        ("PF00010", "A0_DUP", f1_seqs[0]),  # Duplicate seq: keeps lexicographically min acc "A0".
        *[("PF00030", f"C{i}", s) for i, s in enumerate(f3_seqs)],
        *[("PF00040", f"D{i}", s) for i, s in enumerate(f4_seqs)],
        # Non-contiguous continuation for PF00010 merges cleanly and logs a warning.
        ("PF00010", "A_EXTRA", _random_seq(rng, 65)),
    ]

    with caplog.at_level(logging.WARNING):
        selected = prepare_pfam.select_top_pfam_families(
            records,
            num_families=2,
            max_per_family=4,
            min_seq_len=50,
            max_seq_len=254,
            seed=7,
        )

    assert "Non-contiguous Pfam family block" in caplog.text
    assert [fam.pfam_acc for fam in selected] == ["PF00010", "PF00040"]
    assert selected[0].total_valid_count == 7  # 5 + 1 dup + 1 extra in non-contiguous block
    assert selected[1].total_valid_count == 6
    assert all(len(fam.records) == 4 for fam in selected)

    # Full retention verifies exact dedup within PF00010 keeps lexicographically min accession.
    full = prepare_pfam.select_top_pfam_families(
        records,
        num_families=4,
        max_per_family=20,
        min_seq_len=50,
        max_seq_len=254,
        seed=7,
    )
    pf10 = next(fam for fam in full if fam.pfam_acc == "PF00010")
    acc_by_seq = {seq: acc for acc, seq in pf10.records}
    assert acc_by_seq[f1_seqs[0]] == "A0"
    assert len(pf10.records) == 6


def test_cluster_sequences_kmer_groups_homologs_deterministically():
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
    labels = prepare_pfam.cluster_sequences_kmer(seqs, k=4, jaccard_threshold=0.15)
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == labels[4]
    assert len({labels[0], labels[3], labels[5]}) == 3

    # Permutation invariance: reversed input induces the exact same partition.
    rev_labels = prepare_pfam.cluster_sequences_kmer(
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


def _write_synthetic_pfam_files(
    tmp_path: pathlib.Path,
    *,
    num_eligible_families: int,
    use_gzip: bool,
) -> tuple[pathlib.Path, pathlib.Path]:
    rng = np.random.default_rng(101)
    hmm_blocks = [
        "# STOCKHOLM 1.0",
        "#=GF ID   Membrane_bad",
        "#=GF AC   PF99001.1",
        "#=GF DE   Transmembrane channel domain",
        "#=GF TP   Domain",
        "#=GF ML   120",
        "//",
        "#=GF ID   Family_bad",
        "#=GF AC   PF99002.1",
        "#=GF DE   Globular enzyme",
        "#=GF TP   Family",
        "#=GF ML   120",
        "//",
    ]
    fasta_lines = [
        f">MEMB1/1-70 M1.1 PF99001.1;Membrane_bad;\n{_random_seq(rng, 70)}\n",
        f">FAM1/1-70 M2.1 PF99002.1;Family_bad;\n{_random_seq(rng, 70)}\n",
    ]

    shared_cross_family_seq = _random_seq(rng, 75)
    for fam_idx in range(num_eligible_families):
        pfam_acc = f"PF{10000 + fam_idx:05d}"
        hmm_blocks.extend(
            [
                f"#=GF ID   Glob_{fam_idx}",
                f"#=GF AC   {pfam_acc}.3",
                f"#=GF DE   Globular fold domain {fam_idx}",
                "#=GF TP   Domain",
                f"#=GF ML   {80 + fam_idx * 5}",
                "//",
            ]
        )
        # Create distinct clusters (1 large + several small) so train/val/test all populate cleanly.
        num_clusters = 8 + fam_idx
        for cluster_i in range(num_clusters):
            seq_len = 60 if cluster_i % 2 == 0 else 150
            anchor = _random_seq(rng, seq_len)
            cluster_size = 4 if cluster_i == 0 else 2 if cluster_i <= 2 else 1
            for member_j in range(cluster_size):
                seq = anchor if member_j == 0 else _mutate_seq(anchor, (member_j * 5,))
                acc = f"U{fam_idx}_{cluster_i}_{member_j}/1-{seq_len}"
                fasta_lines.append(f">{acc} Q{fam_idx}.1 {pfam_acc}.3;Glob_{fam_idx};\n{seq}\n")
        if fam_idx >= num_eligible_families - 2:
            fasta_lines.append(
                f">SHARED_{fam_idx}/1-75 Q{fam_idx}.1 {pfam_acc}.3;Glob_{fam_idx};\n"
                f"{shared_cross_family_seq}\n"
            )

    hmm_text = "\n".join(hmm_blocks) + "\n"
    fasta_text = "".join(fasta_lines)
    if use_gzip:
        hmm_path = tmp_path / "Pfam-A.hmm.dat.gz"
        fasta_path = tmp_path / "Pfam-A.fasta.gz"
        hmm_path.write_bytes(gzip.compress(hmm_text.encode("utf-8")))
        fasta_path.write_bytes(gzip.compress(fasta_text.encode("utf-8")))
    else:
        hmm_path = tmp_path / "Pfam-A.hmm.dat"
        fasta_path = tmp_path / "Pfam-A.fasta"
        hmm_path.write_text(hmm_text, encoding="utf-8")
        fasta_path.write_text(fasta_text, encoding="utf-8")
    return hmm_path, fasta_path


@pytest.mark.parametrize("use_gzip", (True, False))
def test_prepare_pfam_dataset_end_to_end(tmp_path: pathlib.Path, *, use_gzip: bool):
    hmm_path, fasta_path = _write_synthetic_pfam_files(
        tmp_path, num_eligible_families=4, use_gzip=use_gzip
    )
    out_dir = tmp_path / "data_v03"
    cfg = prepare_pfam.PreparePfamConfig(
        output_dir=out_dir,
        hmm_dat_path=hmm_path,
        fasta_path=fasta_path,
        num_families=3,
        max_per_family=100,
        val_per_family=2,
        test_per_family=2,
        min_seq_len=50,
        max_seq_len=254,
        min_model_len=55,
        max_model_len=240,
        kmer_size=4,
        cluster_jaccard_threshold=0.15,
        buckets=(128, 256),
        threads=1,
        seed=5,
    )
    saved_meta = prepare_pfam.prepare_pfam_dataset(cfg)
    loaded_meta = data_source.DatasetMetadata.load_json(out_dir / "metadata.json")
    assert loaded_meta == saved_meta
    # Top-3 families by descending size: PF10003 > PF10002 > PF10001 (PF10000 excluded).
    assert loaded_meta.fold_families == ("PF10003", "PF10002", "PF10001")

    train_ds = data_source.ProteinDataset(out_dir / "train.parquet", loaded_meta)
    val_ds = data_source.ProteinDataset(out_dir / "val.parquet", loaded_meta)
    test_ds = data_source.ProteinDataset(out_dir / "test.parquet", loaded_meta)
    assert (len(train_ds), len(val_ds), len(test_ds)) == (
        loaded_meta.num_train,
        loaded_meta.num_val,
        loaded_meta.num_test,
    )
    assert len(train_ds) > 0
    assert len(val_ds) == 6
    assert len(test_ds) == 6

    # Exact global deduplication and zero cross-split cluster leakage.
    train_seqs, val_seqs, test_seqs = (
        set(train_ds.sequences),
        set(val_ds.sequences),
        set(test_ds.sequences),
    )
    assert len(train_seqs) == len(train_ds)
    assert len(val_seqs) == len(val_ds)
    assert len(test_seqs) == len(test_ds)
    assert train_seqs.isdisjoint(val_seqs)
    assert train_seqs.isdisjoint(test_seqs)
    assert val_seqs.isdisjoint(test_seqs)

    train_cids, val_cids, test_cids = (
        set(train_ds.cluster_ids),
        set(val_ds.cluster_ids),
        set(test_ds.cluster_ids),
    )
    assert train_cids.isdisjoint(val_cids)
    assert train_cids.isdisjoint(test_cids)
    assert val_cids.isdisjoint(test_cids)

    # Verify schema invariants on every split.
    for ds in (train_ds, val_ds, test_ds):
        assert np.all(ds.cond_cat[:, 0] == int(properties.Superkingdom.NULL))
        counts_by_cid: dict[str, int] = {}
        for cid in ds.cluster_ids:
            counts_by_cid[cid] = counts_by_cid.get(cid, 0) + 1
        for idx, pfams in enumerate(ds.all_pfam_ids):
            assert len(pfams) == 1
            pfam = pfams[0]
            assert int(ds.cond_cat[idx, 1]) == loaded_meta.family_id_for_pfam(pfam)
            assert ds.cluster_ids[idx].startswith(f"{pfam}_c")
            assert int(ds.cluster_sizes[idx]) == counts_by_cid[ds.cluster_ids[idx]]

    # Within each family, no val/test sequence shares >= threshold k-mer Jaccard with any train seq.
    for pfam in loaded_meta.fold_families:
        t_fam = [
            s
            for s, p in zip(train_ds.sequences, train_ds.all_pfam_ids, strict=True)
            if p == (pfam,)
        ]
        eval_fam = [
            s
            for ds in (val_ds, test_ds)
            for s, p in zip(ds.sequences, ds.all_pfam_ids, strict=True)
            if p == (pfam,)
        ]
        for s_eval in eval_fam:
            assert all(_kmer_jaccard(s_eval, s_tr, 4) < 0.15 for s_tr in t_fam)

    # PropertyStats are fit strictly on train split.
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

    # BucketBatchIterator round-trips cleanly.
    train_iter = data_source.BucketBatchIterator(
        train_ds, batch_size=2, buckets=(128, 256), shuffle=True, seed=0
    )
    batches = list(itertools.islice(train_iter, 2))
    assert len(batches) == 2
    assert all(int(b.tokens.shape[1]) in (128, 256) for b in batches)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    (
        ({"max_seq_len": 256, "buckets": (128, 256)}, "exceeds largest bucket"),
        ({"min_seq_len": 100, "max_seq_len": 50}, "sequence length bounds"),
        ({"min_model_len": 200, "max_model_len": 100}, "model length bounds"),
        ({"num_families": 0}, "num_families"),
        ({"max_per_family": 0}, "max_per_family"),
        ({"val_per_family": -1}, "val_per_family"),
        ({"test_per_family": -1}, "test_per_family"),
        ({"kmer_size": 0}, "kmer_size"),
        ({"kmer_size": 60, "min_seq_len": 50}, "kmer_size"),
        ({"cluster_jaccard_threshold": 0.0}, "cluster_jaccard_threshold"),
        ({"cluster_jaccard_threshold": 1.5}, "cluster_jaccard_threshold"),
        ({"threads": 0}, "threads"),
        ({"http_timeout_s": float("nan")}, "http_timeout_s"),
    ),
)
def test_prepare_pfam_dataset_validates_config_fail_fast(
    tmp_path: pathlib.Path,
    kwargs: dict[str, object],
    match: str,
):
    cfg = prepare_pfam.PreparePfamConfig(
        output_dir=tmp_path / "out",
        hmm_dat_path=tmp_path / "missing.dat",
        fasta_path=tmp_path / "missing.fasta",
        **kwargs,  # ty: ignore[invalid-argument-type]
    )
    with pytest.raises(ValueError, match=match):
        prepare_pfam.prepare_pfam_dataset(cfg)


def test_spawn_multiprocessing_matches_single_thread(tmp_path: pathlib.Path):
    rng = np.random.default_rng(77)
    frame = pd.DataFrame({"sequence": [_random_seq(rng, 55 + i) for i in range(16)]})
    single_props = prepare_pfam._compute_split_properties(frame, threads=1)
    parallel_props = prepare_pfam._compute_split_properties(
        frame, threads=2, parallel_min_rows=4, chunk_size=5
    )
    assert parallel_props.dtype == np.float32
    assert np.array_equal(parallel_props, single_props)

    # Also verify parallel family clustering across 8 families matches single-thread exactly.
    hmm_path, fasta_path = _write_synthetic_pfam_files(
        tmp_path, num_eligible_families=8, use_gzip=False
    )
    meta_1 = prepare_pfam.prepare_pfam_dataset(
        prepare_pfam.PreparePfamConfig(
            output_dir=tmp_path / "t1",
            hmm_dat_path=hmm_path,
            fasta_path=fasta_path,
            num_families=8,
            val_per_family=2,
            test_per_family=2,
            threads=1,
            seed=11,
        )
    )
    meta_2 = prepare_pfam.prepare_pfam_dataset(
        prepare_pfam.PreparePfamConfig(
            output_dir=tmp_path / "t2",
            hmm_dat_path=hmm_path,
            fasta_path=fasta_path,
            num_families=8,
            val_per_family=2,
            test_per_family=2,
            threads=2,
            seed=11,
        )
    )
    assert meta_1 == meta_2
    for split_name in ("train", "val", "test"):
        df1 = pd.read_parquet(tmp_path / "t1" / f"{split_name}.parquet")
        df2 = pd.read_parquet(tmp_path / "t2" / f"{split_name}.parquet")
        pd.testing.assert_frame_equal(df1, df2)
