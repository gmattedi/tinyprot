"""Unit and end-to-end tests for data/prepare_pfam.py."""

import gzip
import itertools
import logging
import pathlib
import shutil
import subprocess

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


def _hmm_block(identifier: str, acc: str, desc: str, entry_type: str, ml: str) -> list[str]:
    return [
        f"#=GF ID   {identifier}",
        f"#=GF AC   {acc}",
        f"#=GF DE   {desc}",
        f"#=GF TP   {entry_type}",
        f"#=GF ML   {ml}",
        "//",
    ]


def _write_synthetic_pfam_files(
    tmp_path: pathlib.Path,
    *,
    num_eligible_families: int,
    use_gzip: bool,
) -> tuple[pathlib.Path, pathlib.Path]:
    rng = np.random.default_rng(101)
    hmm_blocks = [
        "# STOCKHOLM 1.0",
        *_hmm_block("Membrane_bad", "PF99001.1", "Transmembrane channel domain", "Domain", "120"),
        *_hmm_block("Family_bad", "PF99002.1", "Globular enzyme", "Family", "120"),
    ]
    fasta_lines = [
        f">MEMB1/1-70 M1.1 PF99001.1;Membrane_bad;\n{_random_seq(rng, 70)}\n",
        f">FAM1/1-70 M2.1 PF99002.1;Family_bad;\n{_random_seq(rng, 70)}\n",
    ]

    shared_cross_family_seq = _random_seq(rng, 75)
    for fam_idx in range(num_eligible_families):
        pfam_acc = f"PF{10000 + fam_idx:05d}"
        hmm_blocks.extend(
            _hmm_block(
                f"Glob_{fam_idx}",
                f"{pfam_acc}.3",
                f"Globular fold domain {fam_idx}",
                "Domain",
                str(80 + fam_idx * 5),
            )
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
    out_dir = tmp_path / "data_v04"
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
        cluster_backend=prepare_pfam.ClusterBackend.KMER,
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
    split_datasets = (train_ds, val_ds, test_ds)
    assert all(len(set(ds.sequences)) == len(ds) for ds in split_datasets)
    for left, right in itertools.combinations(split_datasets, 2):
        assert set(left.sequences).isdisjoint(right.sequences)
        assert set(left.cluster_ids).isdisjoint(right.cluster_ids)

    # Verify schema invariants on every split.
    for ds in split_datasets:
        assert np.all(ds.cond_cat[:, 0] == int(properties.Superkingdom.NULL))
        counts_by_cid = {cid: ds.cluster_ids.count(cid) for cid in set(ds.cluster_ids)}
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
        ({"tm_window": 0}, "tm_window"),
        ({"tm_kd_threshold": float("nan")}, "tm_kd_threshold"),
        ({"max_tm_family_frac": 1.2}, "max_tm_family_frac"),
        ({"tm_candidate_buffer": -1}, "tm_candidate_buffer"),
        ({"mmseqs_min_seq_id": 0.0}, "mmseqs_min_seq_id"),
        ({"mmseqs_cov": 1.5}, "mmseqs_cov"),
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


def test_prepare_pfam_single_cluster_and_empty_eval_splits(tmp_path: pathlib.Path):
    rng = np.random.default_rng(55)
    anchor = _random_seq(rng, 70)
    hmm_path = tmp_path / "single.dat"
    fasta_path = tmp_path / "single.fasta"
    hmm_path.write_text(
        "\n".join(["# STOCKHOLM 1.0", *_hmm_block("Solo", "PF20001.1", "Globular", "Domain", "70")])
        + "\n",
        encoding="utf-8",
    )
    seqs = [anchor, _mutate_seq(anchor, (5,)), _mutate_seq(anchor, (10,))]
    fasta_path.write_text(
        "".join(f">S{i}/1-70 Q{i}.1 PF20001.1;Solo;\n{s}\n" for i, s in enumerate(seqs)),
        encoding="utf-8",
    )
    for tag, quota in (("single_cluster", 2), ("zero_eval", 0)):
        out_dir = tmp_path / tag
        meta = prepare_pfam.prepare_pfam_dataset(
            prepare_pfam.PreparePfamConfig(
                output_dir=out_dir,
                hmm_dat_path=hmm_path,
                fasta_path=fasta_path,
                num_families=1,
                val_per_family=quota,
                test_per_family=quota,
                cluster_backend=prepare_pfam.ClusterBackend.KMER,
                threads=1,
            )
        )
        assert (meta.num_train, meta.num_val, meta.num_test) == (3, 0, 0)
        for split_name, expected_len in (("train", 3), ("val", 0), ("test", 0)):
            ds = data_source.ProteinDataset(out_dir / f"{split_name}.parquet", meta)
            assert len(ds) == expected_len


def test_spawn_multiprocessing_matches_single_thread(tmp_path: pathlib.Path):
    hmm_path, fasta_path = _write_synthetic_pfam_files(
        tmp_path, num_eligible_families=8, use_gzip=False
    )
    metas = [
        prepare_pfam.prepare_pfam_dataset(
            prepare_pfam.PreparePfamConfig(
                output_dir=tmp_path / f"t{threads}",
                hmm_dat_path=hmm_path,
                fasta_path=fasta_path,
                num_families=8,
                val_per_family=2,
                test_per_family=2,
                cluster_backend=prepare_pfam.ClusterBackend.KMER,
                threads=threads,
                seed=11,
            )
        )
        for threads in (1, 2)
    ]
    assert metas[0] == metas[1]
    for split_name in ("train", "val", "test"):
        pd.testing.assert_frame_equal(
            pd.read_parquet(tmp_path / "t1" / f"{split_name}.parquet"),
            pd.read_parquet(tmp_path / "t2" / f"{split_name}.parquet"),
        )


def test_prepare_pfam_tm_screen_rejects_unannotated_membrane_and_backfills(
    tmp_path: pathlib.Path,
) -> None:
    rng = np.random.default_rng(303)
    hmm_blocks = [
        "# STOCKHOLM 1.0",
        *_hmm_block("Rhomboid_like", "PF01694.1", "Rhomboid peptidase domain", "Domain", "120"),
        *_hmm_block("Glob_A", "PF30001.1", "Soluble globular fold A", "Domain", "100"),
        *_hmm_block("Glob_B", "PF30002.1", "Soluble globular fold B", "Domain", "100"),
    ]
    fasta_lines: list[str] = []
    # Largest family is an unannotated integral membrane family (100% TM helices).
    for i in range(10):
        flank = _random_seq(rng, 20)
        tm_seq = flank + "I" * 20 + _random_seq(rng, 20)
        fasta_lines.append(f">RHOM_{i}/1-60 R{i}.1 PF01694.1;Rhomboid_like;\n{tm_seq}\n")
    for fam_idx, pfam_acc in enumerate(("PF30001", "PF30002")):
        for i in range(6 - fam_idx):
            sol_seq = _random_seq(rng, 60)
            fasta_lines.append(f">SOL_{fam_idx}_{i}/1-60 S{i}.1 {pfam_acc}.1;Glob;\n{sol_seq}\n")

    hmm_path = tmp_path / "pfam.dat"
    fasta_path = tmp_path / "pfam.fasta"
    hmm_path.write_text("\n".join(hmm_blocks) + "\n", encoding="utf-8")
    fasta_path.write_text("".join(fasta_lines), encoding="utf-8")

    meta = prepare_pfam.prepare_pfam_dataset(
        prepare_pfam.PreparePfamConfig(
            output_dir=tmp_path / "out",
            hmm_dat_path=hmm_path,
            fasta_path=fasta_path,
            num_families=2,
            tm_candidate_buffer=2,
            val_per_family=1,
            test_per_family=1,
            cluster_backend=prepare_pfam.ClusterBackend.KMER,
            threads=1,
            seed=3,
        )
    )
    assert meta.fold_families == ("PF30001", "PF30002")
    assert "PF01694" not in meta.fold_families


def _build_clan_clusters_tsv(
    fasta_entries: list[tuple[str, str]],
) -> tuple[str, list[tuple[str, str]]]:
    by_fam: dict[str, list[tuple[str, str]]] = {}
    for fid, seq in fasta_entries:
        assert fid.replace("_", "").isalnum()
        by_fam.setdefault(fid.split("_", 1)[0], []).append((fid, seq))
    fam_a, fam_b = by_fam["f0"], by_fam["f1"]
    tsv_lines: list[str] = []
    clan_seq_pairs: list[tuple[str, str]] = []
    assigned: set[str] = set()
    for pair_idx in range(2):
        (rep, seq_a), (member, seq_b) = fam_a[pair_idx], fam_b[pair_idx]
        tsv_lines.extend((f"{rep}\t{rep}", f"{rep}\t{member}"))
        assigned.update((rep, member))
        clan_seq_pairs.append((seq_a, seq_b))
    big_members = [*fam_a[2:4], *fam_b[2:4]]
    tsv_lines.extend(f"{big_members[0][0]}\t{member}" for member, _ in big_members)
    assigned.update(member for member, _ in big_members)
    clan_seq_pairs.append((fam_a[2][1], fam_b[2][1]))
    tsv_lines.extend(f"{fid}\t{fid}" for fid, _ in fasta_entries if fid not in assigned)
    return "\n".join(tsv_lines) + "\n", clan_seq_pairs


def test_prepare_pfam_joint_mmseqs_prevents_cross_family_clan_leakage(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hmm_path, fasta_path = _write_synthetic_pfam_files(
        tmp_path, num_eligible_families=3, use_gzip=False
    )
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/mmseqs")
    recorded_cmds: list[list[str]] = []
    clan_seq_pairs: list[tuple[str, str]] = []

    def _fake_mmseqs_run(cmd: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is True
        recorded_cmds.append(cmd)
        lines = pathlib.Path(cmd[2]).read_text(encoding="utf-8").splitlines()
        fasta_entries = [
            (lines[i][1:].strip(), lines[i + 1].strip()) for i in range(0, len(lines), 2)
        ]
        tsv_text, pairs = _build_clan_clusters_tsv(fasta_entries)
        clan_seq_pairs.extend(pairs)
        pathlib.Path(f"{cmd[3]}_cluster.tsv").write_text(tsv_text, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _fake_mmseqs_run)
    out_dir = tmp_path / "data_v04"
    meta = prepare_pfam.prepare_pfam_dataset(
        prepare_pfam.PreparePfamConfig(
            output_dir=out_dir,
            work_dir=tmp_path / "work",
            hmm_dat_path=hmm_path,
            fasta_path=fasta_path,
            num_families=3,
            val_per_family=2,
            test_per_family=2,
            cluster_backend=prepare_pfam.ClusterBackend.AUTO,
            mmseqs_min_seq_id=0.40,
            mmseqs_cov=0.80,
            threads=2,
            seed=7,
        )
    )

    assert len(recorded_cmds) == 1
    assert recorded_cmds[0][:2] == ["/usr/bin/mmseqs", "easy-cluster"]
    assert recorded_cmds[0][5:] == [
        "--min-seq-id",
        "0.4",
        "-c",
        "0.8",
        "--cov-mode",
        "0",
        "--threads",
        "2",
    ]
    datasets = {
        name: data_source.ProteinDataset(out_dir / f"{name}.parquet", meta)
        for name in ("train", "val", "test")
    }
    assert all(len(ds) > 0 for ds in datasets.values())

    cids_by_split = {name: set(ds.cluster_ids) for name, ds in datasets.items()}
    assert cids_by_split["train"].isdisjoint(cids_by_split["val"])
    assert cids_by_split["train"].isdisjoint(cids_by_split["test"])
    assert cids_by_split["val"].isdisjoint(cids_by_split["test"])

    seq_to_split: dict[str, str] = {}
    seq_to_cid: dict[str, str] = {}
    for split_name, ds in datasets.items():
        counts = {cid: ds.cluster_ids.count(cid) for cid in set(ds.cluster_ids)}
        assert all(cid.startswith("mmseqs_c") for cid in counts)
        for idx, seq in enumerate(ds.sequences):
            seq_to_split[seq], seq_to_cid[seq] = split_name, ds.cluster_ids[idx]
            assert int(ds.cluster_sizes[idx]) == counts[ds.cluster_ids[idx]]

    assert {pfams[0] for pfams in datasets["train"].all_pfam_ids} == set(meta.fold_families)
    assert len(clan_seq_pairs) == 3
    for seq_a, seq_b in clan_seq_pairs:
        assert seq_to_cid[seq_a] == seq_to_cid[seq_b]
        assert seq_to_split[seq_a] == seq_to_split[seq_b]


def test_prepare_pfam_backend_fallback_warning_and_missing_mmseqs_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    hmm_path, fasta_path = _write_synthetic_pfam_files(
        tmp_path, num_eligible_families=2, use_gzip=False
    )
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    with caplog.at_level(logging.WARNING):
        prepare_pfam.prepare_pfam_dataset(
            prepare_pfam.PreparePfamConfig(
                output_dir=tmp_path / "auto_fallback",
                hmm_dat_path=hmm_path,
                fasta_path=fasta_path,
                num_families=2,
                val_per_family=1,
                test_per_family=1,
                cluster_backend=prepare_pfam.ClusterBackend.AUTO,
                threads=1,
            )
        )
    assert "k-mer fallback" in caplog.text

    # Explicit MMSEQS fails fast before reading HMM/FASTA inputs.
    with pytest.raises(RuntimeError, match="--cluster-backend kmer"):
        prepare_pfam.prepare_pfam_dataset(
            prepare_pfam.PreparePfamConfig(
                output_dir=tmp_path / "mmseqs_missing",
                work_dir=tmp_path / "work_missing",
                hmm_dat_path=tmp_path / "nonexistent.dat",
                fasta_path=tmp_path / "nonexistent.fasta",
                num_families=2,
                cluster_backend=prepare_pfam.ClusterBackend.MMSEQS,
                threads=1,
            )
        )
