"""Unit and end-to-end tests for data/prepare_swissprot.py."""

from collections.abc import Generator, Iterator
import contextlib
import dataclasses
import itertools
import pathlib
import shutil
import subprocess

import httpx
import numpy as np
import pandas as pd
import prepare_swissprot
import pyhmmer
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
        chars[pos] = _AA_ALPHABET[(cur_idx + 7) % len(_AA_ALPHABET)]
    return "".join(chars)


def test_download_swissprot_tsv_atomic_write_and_cleanup(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    payload = b"Entry\tSequence\nP00001\t" + b"A" * 32 + b"\n"

    class _FakeResponse:
        def __init__(self, *, fail: bool) -> None:
            self.headers: dict[str, str] = {"content-length": str(len(payload))}
            self._fail = fail

        def raise_for_status(self) -> None:
            if self._fail:
                raise httpx.HTTPStatusError(
                    "boom",
                    request=httpx.Request("GET", "https://example.test/swissprot"),
                    response=httpx.Response(500),
                )

        def iter_bytes(self, chunk_size: int) -> Iterator[bytes]:
            for start in range(0, len(payload), chunk_size):
                yield payload[start : start + chunk_size]

    @contextlib.contextmanager
    def _ok_stream(*_args: object, **_kwargs: object) -> Generator[_FakeResponse]:
        yield _FakeResponse(fail=False)

    monkeypatch.setattr(httpx, "stream", _ok_stream)
    out_path = tmp_path / "raw" / "swissprot.tsv"
    written = prepare_swissprot.download_swissprot_tsv(out_path)
    assert written == out_path
    assert out_path.read_bytes() == payload
    assert [p.name for p in out_path.parent.iterdir()] == ["swissprot.tsv"]

    @contextlib.contextmanager
    def _fail_stream(*_args: object, **_kwargs: object) -> Generator[_FakeResponse]:
        yield _FakeResponse(fail=True)

    monkeypatch.setattr(httpx, "stream", _fail_stream)
    fail_path = tmp_path / "fail_dir" / "swissprot.tsv"
    with pytest.raises(httpx.HTTPStatusError, match="boom"):
        prepare_swissprot.download_swissprot_tsv(fail_path)
    assert not fail_path.exists()
    assert list(fail_path.parent.iterdir()) == []


def test_clean_swissprot_table_filtering_parsing_and_dedup():
    seq_dup = "MKTLLVAGKDEFWYHRSTQN" * 2  # 40 AA
    seq_valid_min = "A" * 32
    seq_valid_max = "G" * 50
    seq_too_short = "M" * 31
    seq_too_long = "V" * 51
    seq_non_canonical = "MKTLLVAGKX" + "A" * 30  # contains 'X'

    raw = pd.DataFrame(
        [
            # Fragment should be dropped.
            {
                "Entry": "P_FRAG",
                "Sequence": "M" * 40,
                "Fragment": "fragment",
                "Taxonomic lineage": "Bacteria (domain), Pseudomonadota (phylum)",
                "Pfam": "PF00001;",
            },
            # Length & canonical filters.
            {
                "Entry": "P_SHORT",
                "Sequence": seq_too_short,
                "Fragment": "",
                "Taxonomic lineage": "Bacteria",
                "Pfam": "",
            },
            {
                "Entry": "P_LONG",
                "Sequence": seq_too_long,
                "Fragment": "",
                "Taxonomic lineage": "Archaea",
                "Pfam": "",
            },
            {
                "Entry": "P_NONCANON",
                "Sequence": seq_non_canonical,
                "Fragment": "",
                "Taxonomic lineage": "Eukaryota",
                "Pfam": "",
            },
            # Exact duplicates: P_DUP_B has 2 Pfams (wins over P_DUP_A with 1 Pfam),
            # P_DUP_C also has 2 Pfams, so P_DUP_B wins by lexicographically smaller accession.
            {
                "Entry": "P_DUP_A",
                "Sequence": seq_dup,
                "Fragment": "",
                "Taxonomic lineage": "cellular organisms (no rank), Bacteria (domain)",
                "Pfam": "PF00001;",
            },
            {
                "Entry": "P_DUP_C",
                "Sequence": seq_dup,
                "Fragment": "false",
                "Taxonomic lineage": "cellular organisms (no rank), Eukaryota (domain)",
                "Pfam": "PF00069; PF00001; PF00069;",
            },
            {
                "Entry": "P_DUP_B",
                "Sequence": seq_dup,
                "Fragment": None,
                "Taxonomic lineage": "Viruses (no rank), Riboviria (realm)",
                "Pfam": "PF00400;PF00069;",
            },
            # Boundary-valid entries.
            {
                "Entry": "P_MIN",
                "Sequence": seq_valid_min,
                "Fragment": "",
                "Taxonomic lineage": "Archaea (domain), Euryarchaeota (phylum)",
                "Pfam": "",
            },
            {
                "Entry": "P_MAX",
                "Sequence": seq_valid_max,
                "Fragment": "",
                "Taxonomic lineage": "unclassified sequences",
                "Pfam": "PF00100;invalid_id;PF00010;",
            },
        ]
    )

    cleaned = prepare_swissprot.clean_swissprot_table(raw, min_seq_len=32, max_seq_len=50)
    assert cleaned["accession"].tolist() == ["P_DUP_B", "P_MAX", "P_MIN"]

    by_acc = {row["accession"]: row for row in cleaned.to_dict(orient="records")}
    assert by_acc["P_DUP_B"]["superkingdom_id"] == int(properties.Superkingdom.VIRUSES)
    assert by_acc["P_DUP_B"]["all_pfam_ids"] == ["PF00069", "PF00400"]

    assert by_acc["P_MIN"]["superkingdom_id"] == int(properties.Superkingdom.ARCHAEA)
    assert by_acc["P_MIN"]["all_pfam_ids"] == []

    assert by_acc["P_MAX"]["superkingdom_id"] == int(properties.Superkingdom.NULL)
    assert by_acc["P_MAX"]["all_pfam_ids"] == ["PF00010", "PF00100"]


def test_clean_swissprot_table_rejects_duplicate_canonical_columns():
    dup_frame = pd.DataFrame([{"Entry": "P1", "accession": "P2", "Sequence": "A" * 40}])
    with pytest.raises(ValueError, match="duplicate columns"):
        prepare_swissprot.clean_swissprot_table(dup_frame)


def test_load_clusters_tsv_and_missing_mmseqs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    clusters_path = tmp_path / "clusters.tsv"
    clusters_path.write_text("C1\tC1\nC1\tM1\n\nC2\tC2\n", encoding="utf-8")
    mapping = prepare_swissprot.load_clusters_tsv(clusters_path)
    assert mapping == {"C1": "C1", "M1": "C1", "C2": "C2"}

    bad_path = tmp_path / "bad.tsv"
    bad_path.write_text("C1\tM1\nC2\tM1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting clusters"):
        prepare_swissprot.load_clusters_tsv(bad_path)

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match="MMseqs2"):
        prepare_swissprot.cluster_with_mmseqs(tmp_path / "dummy.fasta", tmp_path / "work")


def test_cluster_with_mmseqs_wraps_called_process_error_as_runtime_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/mmseqs")

    def _fail_run(*_args: object, **_kwargs: object) -> None:
        raise subprocess.CalledProcessError(returncode=2, cmd=["/usr/bin/mmseqs", "easy-cluster"])

    monkeypatch.setattr(subprocess, "run", _fail_run)
    with pytest.raises(RuntimeError, match="exit code 2") as exc_info:
        prepare_swissprot.cluster_with_mmseqs(tmp_path / "cleaned.fasta", tmp_path / "work")
    assert isinstance(exc_info.value.__cause__, subprocess.CalledProcessError)


def test_build_splits_stratification_cluster_sizes_and_zero_overlap():
    rng = np.random.default_rng(123)
    buckets = (128, 256)
    rows: list[dict[str, object]] = []
    member_to_rep: dict[str, str] = {}

    # Create 40 clusters across 4 strata: 2 buckets (128, 256) x 2 superkingdoms (1, 3),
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
    splits = prepare_swissprot.build_splits(
        cleaned,
        member_to_rep,
        buckets=buckets,
        val_size=8,
        test_size=8,
        seed=7,
    )

    assert len(splits.val) == 8
    assert len(splits.test) == 8

    # 1 representative per cluster in val and test.
    assert splits.val["cluster_id"].nunique() == 8
    assert splits.test["cluster_id"].nunique() == 8
    assert set(splits.val["cluster_size"].tolist()) == {1}
    assert set(splits.test["cluster_size"].tolist()) == {1}

    # Remaining 24 clusters go to train with ALL members retained and accurate cluster_size.
    assert splits.train["cluster_id"].nunique() == 24
    expected_train_sizes = splits.train.groupby("cluster_id").size().to_dict()
    for row in splits.train.to_dict(orient="records"):
        assert row["cluster_size"] == expected_train_sizes[row["cluster_id"]]
    # Total train rows must match all members belonging to train clusters.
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
            (
                60 if len(str(row["sequence"])) < 120 else 180,
                int(row["superkingdom_id"]),
            )
            for row in held_out.to_dict(orient="records")
        ]
        for expected_stratum in [(60, 1), (60, 3), (180, 1), (180, 3)]:
            assert strata_counts.count(expected_stratum) == 2

    # Determinism check with the same seed.
    splits_repeat = prepare_swissprot.build_splits(
        cleaned,
        member_to_rep,
        buckets=buckets,
        val_size=8,
        test_size=8,
        seed=7,
    )
    assert splits_repeat.val["accession"].tolist() == splits.val["accession"].tolist()
    assert splits_repeat.test["accession"].tolist() == splits.test["accession"].tolist()


def test_audit_split_leakage_catches_single_domain_in_multidomain_train():
    rng = np.random.default_rng(2026)

    # Construct a 64-AA domain embedded inside a 192-AA multi-domain training protein.
    shared_domain = _random_seq(rng, 64)
    multidomain_train = _random_seq(rng, 64) + shared_domain + _random_seq(rng, 64)
    # Near-duplicate single-domain query in val (4 point mutations -> ~93.75% identity).
    leaking_val_seq = _mutate_seq(shared_domain, (5, 20, 38, 55))

    # Distinct unrelated sequences.
    clean_val_seq = _random_seq(rng, 70)
    clean_test_seq = _random_seq(rng, 80)
    other_train_seqs = [_random_seq(rng, 90) for _ in range(5)]

    train_rows = [
        {
            "accession": "TR_MULTI",
            "sequence": multidomain_train,
            "superkingdom_id": 1,
            "all_pfam_ids": ["PF00001"],
            "cluster_id": "TR_MULTI",
            "cluster_size": 1,
        },
        *[
            {
                "accession": f"TR_{idx}",
                "sequence": seq,
                "superkingdom_id": 1,
                "all_pfam_ids": [],
                "cluster_id": f"TR_{idx}",
                "cluster_size": 1,
            }
            for idx, seq in enumerate(other_train_seqs)
        ],
    ]
    val_rows = [
        {
            "accession": "VAL_LEAK",
            "sequence": leaking_val_seq,
            "superkingdom_id": 1,
            "all_pfam_ids": ["PF00001"],
            "cluster_id": "VAL_LEAK",
            "cluster_size": 1,
        },
        {
            "accession": "VAL_CLEAN",
            "sequence": clean_val_seq,
            "superkingdom_id": 3,
            "all_pfam_ids": [],
            "cluster_id": "VAL_CLEAN",
            "cluster_size": 1,
        },
    ]
    test_rows = [
        {
            "accession": "TEST_CLEAN",
            "sequence": clean_test_seq,
            "superkingdom_id": 2,
            "all_pfam_ids": [],
            "cluster_id": "TEST_CLEAN",
            "cluster_size": 1,
        },
    ]

    splits = prepare_swissprot.SplitTables(
        train=pd.DataFrame(train_rows),
        val=pd.DataFrame(val_rows),
        test=pd.DataFrame(test_rows),
    )
    result = prepare_swissprot.audit_split_leakage(
        splits,
        min_identity=0.30,
        min_coverage=0.80,
        threads=1,
        backend=prepare_swissprot.LeakageAuditBackend.PYHMMER,
    )

    assert result.dropped_val == ("VAL_LEAK",)
    assert result.dropped_test == ()
    assert result.splits.val["accession"].tolist() == ["VAL_CLEAN"]
    assert result.splits.test["accession"].tolist() == ["TEST_CLEAN"]
    assert len(result.splits.train) == len(train_rows)


def test_alignment_identity_and_coverage_exact_gapped_and_threshold():
    @dataclasses.dataclass(frozen=True)
    class _FakeAlignment:
        hmm_length: int
        target_length: int
        hmm_sequence: str
        target_sequence: str

    # Exact 60-AA alignment must produce identity == 1.0 (never > 1.0).
    exact_seq = "MKTLLVAGKDEFWYHRSTQN" * 3
    exact_aln = _FakeAlignment(60, 60, exact_seq, exact_seq)
    exact_id, exact_cov = prepare_swissprot._alignment_identity_and_coverage(exact_aln)
    assert exact_id == pytest.approx(1.0)
    assert exact_cov == pytest.approx(1.0)

    # Gapped alignment with 60 columns (54 aligned pairs + 6 target insertions):
    # - 18 identical pairs -> identity = 18/60 = 0.30, coverage = 54/60 = 0.90 -> exceeds.
    # - 17 identical pairs -> identity = 17/60 = 0.2833 < 0.30 -> does NOT exceed.
    q_gapped = "A" * 54 + "." * 6
    t_at_thresh = "A" * 18 + "C" * 36 + "g" * 6
    t_below_thresh = "A" * 17 + "C" * 37 + "g" * 6

    aln_at = _FakeAlignment(60, 66, q_gapped, t_at_thresh)
    id_at, cov_at = prepare_swissprot._alignment_identity_and_coverage(aln_at)
    assert 0.0 <= id_at <= 1.0
    assert id_at == pytest.approx(0.30)
    assert cov_at == pytest.approx(0.90)
    assert prepare_swissprot._alignment_exceeds_leakage(
        aln_at, min_identity=0.30, min_coverage=0.80
    )

    aln_below = _FakeAlignment(60, 66, q_gapped, t_below_thresh)
    id_below, cov_below = prepare_swissprot._alignment_identity_and_coverage(aln_below)
    assert id_below == pytest.approx(17 / 60)
    assert cov_below == pytest.approx(0.90)
    assert not prepare_swissprot._alignment_exceeds_leakage(
        aln_below, min_identity=0.30, min_coverage=0.80
    )

    # Verify against a real pyhmmer Alignment (exact + gapped with insertion):
    # pyhmmer's len(alignment) is hmm_to - hmm_from (59 for a 60-AA hit), so
    # using len(alignment.hmm_sequence) is required to keep identity <= 1.0.
    rng = np.random.default_rng(77)
    base_domain = _random_seq(rng, 60)
    gapped_target = base_domain[:30] + "GGGGG" + base_domain[30:]
    alphabet: pyhmmer.easel.Alphabet = pyhmmer.easel.Alphabet.amino()
    query = pyhmmer.easel.TextSequence(name="Q", sequence=base_domain).digitize(alphabet)
    targets: pyhmmer.easel.DigitalSequenceBlock = pyhmmer.easel.DigitalSequenceBlock(
        alphabet,
        [
            pyhmmer.easel.TextSequence(name="EXACT", sequence=base_domain).digitize(alphabet),
            pyhmmer.easel.TextSequence(name="GAPPED", sequence=gapped_target).digitize(alphabet),
        ],
    )
    hits_by_name = {
        hit.name: hit
        for top_hits in pyhmmer.hmmer.phmmer([query], targets, cpus=1)
        for hit in top_hits
    }
    real_exact_id, real_exact_cov = prepare_swissprot._alignment_identity_and_coverage(
        hits_by_name["EXACT"].best_domain.alignment
    )
    assert real_exact_id == pytest.approx(1.0)
    assert real_exact_cov == pytest.approx(1.0)

    real_gapped_id, real_gapped_cov = prepare_swissprot._alignment_identity_and_coverage(
        hits_by_name["GAPPED"].best_domain.alignment
    )
    assert 0.0 < real_gapped_id < 1.0
    assert 0.0 < real_gapped_cov <= 1.0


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
    # Extreme outliers in val/test with dominant Pfam PF99999 that is absent from train.
    val_seq = "K" * 400
    test_seq = "D" * 450

    splits = prepare_swissprot.SplitTables(
        train=pd.DataFrame(
            [
                {
                    "accession": "T1",
                    "sequence": train_seqs[0],
                    "superkingdom_id": 1,
                    "all_pfam_ids": ["PF00020", "PF00010"],
                    "cluster_id": "T1",
                    "cluster_size": 1,
                },
                {
                    "accession": "T2",
                    "sequence": train_seqs[1],
                    "superkingdom_id": 1,
                    "all_pfam_ids": ["PF00010"],
                    "cluster_id": "T2",
                    "cluster_size": 1,
                },
                {
                    "accession": "T3",
                    "sequence": train_seqs[2],
                    "superkingdom_id": 3,
                    "all_pfam_ids": ["PF00005", "PF00030"],
                    "cluster_id": "T3",
                    "cluster_size": 1,
                },
            ]
        ),
        val=pd.DataFrame(
            [
                {
                    "accession": f"V{i}",
                    "sequence": val_seq,
                    "superkingdom_id": 1,
                    "all_pfam_ids": ["PF99999"],
                    "cluster_id": f"V{i}",
                    "cluster_size": 1,
                }
                for i in range(5)
            ]
        ),
        test=pd.DataFrame(
            [
                {
                    "accession": "E1",
                    "sequence": test_seq,
                    "superkingdom_id": 2,
                    "all_pfam_ids": [],
                    "cluster_id": "E1",
                    "cluster_size": 1,
                },
                {
                    "accession": "E2",
                    "sequence": test_seq,
                    "superkingdom_id": 2,
                    "all_pfam_ids": ["PF99999", "PF00005"],
                    "cluster_id": "E2",
                    "cluster_size": 1,
                },
            ]
        ),
    )

    # Top-2 on train: PF00010 (count=2), then tie between PF00005/PF00020/PF00030 (count=1)
    # -> deterministic tie-break selects PF00005! PF99999 from val/test is ignored.
    metadata = prepare_swissprot.finalize_and_write_splits(
        splits,
        tmp_path,
        num_fold_families=2,
    )
    assert metadata.fold_families == ("PF00010", "PF00005")
    assert metadata.num_train == 3
    assert metadata.num_val == 5
    assert metadata.num_test == 2

    # PropertyStats must equal train-only mean and std exactly.
    expected_train_props = np.stack([properties.compute_properties(s) for s in train_seqs], axis=0)
    expected_mean = expected_train_props.mean(axis=0, dtype=np.float64)
    expected_std = expected_train_props.std(axis=0, dtype=np.float64)
    assert np.allclose(metadata.property_stats.mean, expected_mean, rtol=1e-6, atol=1e-6)
    assert np.allclose(metadata.property_stats.std, expected_std, rtol=1e-6, atol=1e-6)

    # Check primary fold_family_id mapping in written Parquet files:
    # - val PF99999 (not in Top-2) -> OTHER (1)
    # - test E1 ([]) -> NULL (0)
    # - test E2 (["PF99999", "PF00005"]) -> rarest Top-K hit PF00005 -> ID 3
    val_ds = data_source.ProteinDataset(tmp_path / "val.parquet", metadata)
    test_ds = data_source.ProteinDataset(tmp_path / "test.parquet", metadata)
    assert np.all(val_ds.cond_cat[:, 1] == data_source.FOLD_FAMILY_OTHER_ID)
    assert test_ds.cond_cat[:, 1].tolist() == [data_source.FOLD_FAMILY_NULL_ID, 3]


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

    # Create 24 distinct clusters (some with 2 members) spanning buckets 128 and 256.
    for cid in range(24):
        rep_acc = f"P{cid:05d}"
        seq_len = 50 if cid % 2 == 0 else 160
        lineage = lineages[cid % len(lineages)]
        pfam = pfam_pool[cid % len(pfam_pool)]
        num_members = 2 if cid % 3 == 0 else 1

        for m_idx in range(num_members):
            acc = rep_acc if m_idx == 0 else f"{rep_acc}_M{m_idx}"
            raw_rows.append(
                {
                    "Entry": acc,
                    "Sequence": _random_seq(rng, seq_len),
                    "Fragment": "",
                    "Taxonomic lineage": lineage,
                    "Pfam": pfam,
                }
            )
            cluster_lines.append(f"{rep_acc}\t{acc}")

    # Add a fragment row to verify end-to-end cleaning drops it before clustering.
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
    assert loaded_meta.num_val == 4
    assert loaded_meta.num_test == 4
    assert loaded_meta.num_train >= 16

    train_ds = data_source.ProteinDataset(output_dir / "train.parquet", loaded_meta)
    val_ds = data_source.ProteinDataset(output_dir / "val.parquet", loaded_meta)
    test_ds = data_source.ProteinDataset(output_dir / "test.parquet", loaded_meta)

    assert len(train_ds) == loaded_meta.num_train
    assert len(val_ds) == loaded_meta.num_val
    assert len(test_ds) == loaded_meta.num_test

    # Verify BucketBatchIterator works cleanly for both train and eval splits.
    train_iter = data_source.BucketBatchIterator(
        train_ds,
        batch_size=4,
        buckets=(128, 256),
        shuffle=True,
        seed=0,
    )
    train_batches = list(itertools.islice(train_iter, 3))
    assert len(train_batches) == 3
    for batch_item in train_batches:
        assert int(batch_item.tokens.shape[0]) == 4
        assert int(batch_item.tokens.shape[1]) in (128, 256)
        assert int(batch_item.cond_cont.shape[1]) == properties.NUM_CONT_PROPERTIES
        assert int(batch_item.cond_cat.shape[1]) == 2

    val_iter = data_source.BucketBatchIterator(
        val_ds,
        batch_size=2,
        buckets=(128, 256),
        shuffle=False,
    )
    val_batches = list(val_iter)
    assert sum(int(b.tokens.shape[0]) for b in val_batches) == len(val_ds)

    test_iter = data_source.BucketBatchIterator(
        test_ds,
        batch_size=2,
        buckets=(128, 256),
        shuffle=False,
    )
    test_batches = list(test_iter)
    assert sum(int(b.tokens.shape[0]) for b in test_batches) == len(test_ds)


def test_fit_fold_families_ranks_by_distinct_train_clusters(tmp_path: pathlib.Path):
    # PF00001 appears in 5 sequences inside 1 cluster (C_BIG -> 1 distinct cluster).
    # PF00002 appears in 2 distinct clusters (C_A, C_B -> 2 distinct clusters).
    # PF00003 appears in 1 distinct cluster (C_C -> ties with PF00001; PF00001 wins by ID).
    pfam_lists = [
        ["PF00001"],
        ["PF00001"],
        ["PF00001"],
        ["PF00001"],
        ["PF00001"],
        ["PF00002"],
        ["PF00002"],
        ["PF00003"],
    ]
    cluster_ids = ["C_BIG", "C_BIG", "C_BIG", "C_BIG", "C_BIG", "C_A", "C_B", "C_C"]
    ranked = prepare_swissprot.fit_fold_families(pfam_lists, cluster_ids, num_fold_families=2)
    assert ranked == ("PF00002", "PF00001")

    # End-to-end check via finalize_and_write_splits: train cluster ranking ignores sequence count.
    rng = np.random.default_rng(314)
    train_rows = [
        {
            "accession": f"T{idx}",
            "sequence": _random_seq(rng, 48),
            "superkingdom_id": 1,
            "all_pfam_ids": pfams,
            "cluster_id": cid,
            "cluster_size": 5 if cid == "C_BIG" else 1,
        }
        for idx, (pfams, cid) in enumerate(zip(pfam_lists, cluster_ids, strict=True))
    ]
    val_rows = [
        {
            "accession": "V0",
            "sequence": _random_seq(rng, 48),
            "superkingdom_id": 1,
            "all_pfam_ids": ["PF00002"],
            "cluster_id": "V0",
            "cluster_size": 1,
        }
    ]
    test_rows = [
        {
            "accession": "E0",
            "sequence": _random_seq(rng, 48),
            "superkingdom_id": 1,
            "all_pfam_ids": ["PF00001"],
            "cluster_id": "E0",
            "cluster_size": 1,
        }
    ]
    splits = prepare_swissprot.SplitTables(
        train=pd.DataFrame(train_rows),
        val=pd.DataFrame(val_rows),
        test=pd.DataFrame(test_rows),
    )
    meta = prepare_swissprot.finalize_and_write_splits(splits, tmp_path, num_fold_families=2)
    assert meta.fold_families == ("PF00002", "PF00001")


def test_assign_fold_family_id_prefers_rarest_top_k_pfam(tmp_path: pathlib.Path):
    # Top-3 ordered most-common -> rarest:
    # PF00010 (rank 0, ID=2), PF00050 (rank 1, ID=3), PF00005 (rank 2, ID=4).
    pfam_to_id = {
        "PF00010": data_source.FOLD_FAMILY_OFFSET + 0,
        "PF00050": data_source.FOLD_FAMILY_OFFSET + 1,
        "PF00005": data_source.FOLD_FAMILY_OFFSET + 2,
    }

    # Multi-domain with #1 most common + rarest Top-K (even when rarer is alphabetically smaller
    # or alphabetically larger than the common domain): must pick the highest rank index (rarest).
    assert prepare_swissprot.assign_fold_family_id(["PF00005", "PF00010"], pfam_to_id) == 4
    assert prepare_swissprot.assign_fold_family_id(["PF00010", "PF00050"], pfam_to_id) == 3
    assert (
        prepare_swissprot.assign_fold_family_id(["PF00005", "PF00010", "PF00050"], pfam_to_id) == 4
    )
    assert (
        prepare_swissprot.assign_fold_family_id(["PF99999"], pfam_to_id)
        == data_source.FOLD_FAMILY_OTHER_ID
    )
    assert (
        prepare_swissprot.assign_fold_family_id([], pfam_to_id) == data_source.FOLD_FAMILY_NULL_ID
    )

    # Verify Parquet assignment prevents dead slots when a rare Top-K Pfam co-occurs with #1 Pfam.
    rng = np.random.default_rng(271)
    train_rows = [
        # PF00001 in 3 clusters (rank 0 -> ID 2); PF00099 only co-occurs with PF00001 in 2 clusters
        # (rank 1 -> ID 3). Old first-alphabetical rule would assign every protein to PF00001!
        {
            "accession": "T1",
            "sequence": _random_seq(rng, 48),
            "superkingdom_id": 1,
            "all_pfam_ids": ["PF00001", "PF00099"],
            "cluster_id": "C1",
            "cluster_size": 1,
        },
        {
            "accession": "T2",
            "sequence": _random_seq(rng, 48),
            "superkingdom_id": 1,
            "all_pfam_ids": ["PF00001", "PF00099"],
            "cluster_id": "C2",
            "cluster_size": 1,
        },
        {
            "accession": "T3",
            "sequence": _random_seq(rng, 48),
            "superkingdom_id": 1,
            "all_pfam_ids": ["PF00001"],
            "cluster_id": "C3",
            "cluster_size": 1,
        },
    ]
    empty_split = pd.DataFrame(
        columns=[
            "accession",
            "sequence",
            "superkingdom_id",
            "all_pfam_ids",
            "cluster_id",
            "cluster_size",
        ]
    )
    splits = prepare_swissprot.SplitTables(
        train=pd.DataFrame(train_rows),
        val=empty_split,
        test=empty_split,
    )
    meta = prepare_swissprot.finalize_and_write_splits(splits, tmp_path, num_fold_families=2)
    assert meta.fold_families == ("PF00001", "PF00099")
    train_ds = data_source.ProteinDataset(tmp_path / "train.parquet", meta)
    # T1 and T2 receive ID 3 (PF00099, rarer Top-K); T3 receives ID 2 (PF00001).
    assert train_ds.cond_cat[:, 1].tolist() == [3, 3, 2]


def test_audit_split_leakage_mmseqs_backend_thresholds_and_exact_match(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    rng = np.random.default_rng(101)
    train_seq_exact = _random_seq(rng, 60)
    train_rows = [
        {
            "accession": "TR_EXACT",
            "sequence": train_seq_exact,
            "superkingdom_id": 1,
            "all_pfam_ids": [],
            "cluster_id": "TR_EXACT",
            "cluster_size": 1,
        },
        {
            "accession": "TR_OTHER",
            "sequence": _random_seq(rng, 180),
            "superkingdom_id": 1,
            "all_pfam_ids": [],
            "cluster_id": "TR_OTHER",
            "cluster_size": 1,
        },
    ]
    val_rows = [
        {
            "accession": "VAL_EXACT",
            "sequence": train_seq_exact,
            "superkingdom_id": 1,
            "all_pfam_ids": [],
            "cluster_id": "VAL_EXACT",
            "cluster_size": 1,
        },
        {
            "accession": "VAL_QCOV_LEAK",
            "sequence": _random_seq(rng, 64),
            "superkingdom_id": 1,
            "all_pfam_ids": [],
            "cluster_id": "VAL_QCOV_LEAK",
            "cluster_size": 1,
        },
        {
            "accession": "VAL_LOW_ID",
            "sequence": _random_seq(rng, 64),
            "superkingdom_id": 1,
            "all_pfam_ids": [],
            "cluster_id": "VAL_LOW_ID",
            "cluster_size": 1,
        },
        {
            "accession": "VAL_CLEAN",
            "sequence": _random_seq(rng, 64),
            "superkingdom_id": 1,
            "all_pfam_ids": [],
            "cluster_id": "VAL_CLEAN",
            "cluster_size": 1,
        },
    ]
    test_rows = [
        {
            "accession": "TEST_TCOV_LEAK",
            "sequence": _random_seq(rng, 180),
            "superkingdom_id": 2,
            "all_pfam_ids": [],
            "cluster_id": "TEST_TCOV_LEAK",
            "cluster_size": 1,
        },
        {
            "accession": "TEST_LOW_COV",
            "sequence": _random_seq(rng, 90),
            "superkingdom_id": 2,
            "all_pfam_ids": [],
            "cluster_id": "TEST_LOW_COV",
            "cluster_size": 1,
        },
    ]
    splits = prepare_swissprot.SplitTables(
        train=pd.DataFrame(train_rows),
        val=pd.DataFrame(val_rows),
        test=pd.DataFrame(test_rows),
    )

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/mmseqs")
    recorded_cmds: list[list[str]] = []
    recorded_queries: list[str] = []

    def _fake_mmseqs_run(cmd: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is True
        recorded_cmds.append(cmd)
        held_out_fasta = pathlib.Path(cmd[2])
        hits_tsv = pathlib.Path(cmd[4])
        recorded_queries.append(held_out_fasta.read_text(encoding="utf-8"))
        # Columns: query,target,fident,alnlen,qlen,tlen,qcov,tcov,evalue
        hits_tsv.write_text(
            "VAL_QCOV_LEAK\tTR_OTHER\t0.35\t54\t64\t180\t0.84\t0.30\t1e-8\n"
            "VAL_LOW_ID\tTR_OTHER\t0.29\t60\t64\t180\t0.94\t0.33\t1e-4\n"
            "TEST_TCOV_LEAK\tTR_EXACT\t0.30\t48\t180\t60\t0.27\t0.80\t1e-6\n"
            "TEST_LOW_COV\tTR_OTHER\t0.90\t50\t90\t180\t0.79\t0.28\t1e-12\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _fake_mmseqs_run)

    work_dir = tmp_path / "work"
    result = prepare_swissprot.audit_split_leakage(
        splits,
        min_identity=0.30,
        min_coverage=0.80,
        threads=2,
        backend=prepare_swissprot.LeakageAuditBackend.MMSEQS,
        work_dir=work_dir,
    )

    assert len(recorded_cmds) == 1
    cmd = recorded_cmds[0]
    assert cmd[:2] == ["/usr/bin/mmseqs", "easy-search"]
    assert cmd[4] == str(work_dir / "leakage_audit" / "hits.tsv")
    assert cmd[6:] == [
        "-s",
        "7.5",
        "-e",
        "1e-3",
        "--min-seq-id",
        "0.3",
        "--threads",
        "2",
        "--format-output",
        "query,target,fident,alnlen,qlen,tlen,qcov,tcov,evalue",
    ]
    # Exact match VAL_EXACT is caught directly without needing MMseqs search.
    assert ">VAL_EXACT\n" not in recorded_queries[0]
    assert ">VAL_QCOV_LEAK\n" in recorded_queries[0]
    assert ">TEST_TCOV_LEAK\n" in recorded_queries[0]

    assert result.dropped_val == ("VAL_EXACT", "VAL_QCOV_LEAK")
    assert result.dropped_test == ("TEST_TCOV_LEAK",)
    assert result.splits.val["accession"].tolist() == ["VAL_LOW_ID", "VAL_CLEAN"]
    assert result.splits.test["accession"].tolist() == ["TEST_LOW_COV"]

    # Also verify work_dir=None uses an ephemeral temp directory cleanly.
    result_tmp = prepare_swissprot.audit_split_leakage(
        splits,
        min_identity=0.30,
        min_coverage=0.80,
        threads=2,
        backend=prepare_swissprot.LeakageAuditBackend.MMSEQS,
        work_dir=None,
    )
    assert result_tmp.dropped_val == ("VAL_EXACT", "VAL_QCOV_LEAK")
    assert result_tmp.dropped_test == ("TEST_TCOV_LEAK",)
    assert not pathlib.Path(recorded_cmds[1][4]).exists()


def test_audit_split_leakage_mmseqs_errors_and_auto_resolution(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    rng = np.random.default_rng(505)
    shared = _random_seq(rng, 64)
    splits = prepare_swissprot.SplitTables(
        train=pd.DataFrame(
            [
                {
                    "accession": "TR_0",
                    "sequence": shared,
                    "superkingdom_id": 1,
                    "all_pfam_ids": [],
                    "cluster_id": "TR_0",
                    "cluster_size": 1,
                }
            ]
        ),
        val=pd.DataFrame(
            [
                {
                    "accession": "VAL_NEAR",
                    "sequence": _mutate_seq(shared, (4, 20, 40)),
                    "superkingdom_id": 1,
                    "all_pfam_ids": [],
                    "cluster_id": "VAL_NEAR",
                    "cluster_size": 1,
                }
            ]
        ),
        test=pd.DataFrame(
            [
                {
                    "accession": "TEST_CLEAN",
                    "sequence": _random_seq(rng, 70),
                    "superkingdom_id": 2,
                    "all_pfam_ids": [],
                    "cluster_id": "TEST_CLEAN",
                    "cluster_size": 1,
                }
            ]
        ),
    )

    # 1. Missing binary raises clear RuntimeError when MMSEQS backend is explicitly requested.
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert (
        prepare_swissprot._resolve_leakage_backend(prepare_swissprot.LeakageAuditBackend.AUTO)
        is prepare_swissprot.LeakageAuditBackend.PYHMMER
    )
    with pytest.raises(RuntimeError, match="MMseqs2"):
        prepare_swissprot.audit_split_leakage(
            splits,
            backend=prepare_swissprot.LeakageAuditBackend.MMSEQS,
            work_dir=tmp_path / "work",
        )

    # 2. AUTO falls back to pyhmmer when mmseqs is absent and catches the near-duplicate.
    pyhmmer_res = prepare_swissprot.audit_split_leakage(
        splits,
        threads=1,
        backend=prepare_swissprot.LeakageAuditBackend.AUTO,
    )
    assert pyhmmer_res.dropped_val == ("VAL_NEAR",)
    assert pyhmmer_res.dropped_test == ()

    # 3. AUTO resolves to MMSEQS when mmseqs is present, and wraps CalledProcessError cleanly.
    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/mmseqs")
    assert (
        prepare_swissprot._resolve_leakage_backend(prepare_swissprot.LeakageAuditBackend.AUTO)
        is prepare_swissprot.LeakageAuditBackend.MMSEQS
    )

    def _fail_run(*_args: object, **_kwargs: object) -> None:
        raise subprocess.CalledProcessError(returncode=3, cmd=["/usr/bin/mmseqs", "easy-search"])

    monkeypatch.setattr(subprocess, "run", _fail_run)
    with pytest.raises(RuntimeError, match="exit code 3") as exc_info:
        prepare_swissprot.audit_split_leakage(
            splits,
            backend=prepare_swissprot.LeakageAuditBackend.AUTO,
            work_dir=tmp_path / "work",
        )
    assert isinstance(exc_info.value.__cause__, subprocess.CalledProcessError)


def test_audit_split_leakage_mmseqs_edge_cases_and_stale_tmp_cleanup(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
):
    rng = np.random.default_rng(606)
    splits = prepare_swissprot.SplitTables(
        train=pd.DataFrame(
            [
                {
                    "accession": "TR_0",
                    "sequence": _random_seq(rng, 60),
                    "superkingdom_id": 1,
                    "all_pfam_ids": [],
                    "cluster_id": "TR_0",
                    "cluster_size": 1,
                }
            ]
        ),
        val=pd.DataFrame(
            [
                {
                    "accession": "VAL_0",
                    "sequence": _random_seq(rng, 60),
                    "superkingdom_id": 1,
                    "all_pfam_ids": [],
                    "cluster_id": "VAL_0",
                    "cluster_size": 1,
                }
            ]
        ),
        test=pd.DataFrame(
            [
                {
                    "accession": "TEST_0",
                    "sequence": _random_seq(rng, 60),
                    "superkingdom_id": 2,
                    "all_pfam_ids": [],
                    "cluster_id": "TEST_0",
                    "cluster_size": 1,
                }
            ]
        ),
    )

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/mmseqs")
    work_dir = tmp_path / "work"
    stale_tmp = work_dir / "leakage_audit" / "tmp"
    stale_tmp.mkdir(parents=True, exist_ok=True)
    stale_marker = stale_tmp / "stale_intermediate.db"
    stale_marker.write_text("stale", encoding="utf-8")

    # 1. Empty hits.tsv (0 hits) + stale tmp_dir cleanup across repeated runs.
    def _empty_hits_run(cmd: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is True
        tmp_arg = pathlib.Path(cmd[5])
        assert tmp_arg.is_dir()
        assert list(tmp_arg.iterdir()) == []
        # Simulate MMseqs2 writing intermediate state that must be cleared on the next run.
        (tmp_arg / "run_state.db").write_text("temp", encoding="utf-8")
        pathlib.Path(cmd[4]).write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _empty_hits_run)
    first = prepare_swissprot.audit_split_leakage(
        splits,
        backend=prepare_swissprot.LeakageAuditBackend.MMSEQS,
        work_dir=work_dir,
    )
    assert not stale_marker.exists()
    assert first.dropped_val == ()
    assert first.dropped_test == ()
    assert first.splits.val["accession"].tolist() == ["VAL_0"]
    assert first.splits.test["accession"].tolist() == ["TEST_0"]

    # Second run in the same work_dir must also see an empty tmp_dir.
    second = prepare_swissprot.audit_split_leakage(
        splits,
        backend=prepare_swissprot.LeakageAuditBackend.MMSEQS,
        work_dir=work_dir,
    )
    assert second.dropped_val == ()
    assert second.dropped_test == ()

    # 2. Missing hits.tsv raises RuntimeError (even if a prior run left hits.tsv on disk).
    def _missing_hits_run(cmd: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is True
        assert not pathlib.Path(cmd[4]).exists()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _missing_hits_run)
    with pytest.raises(RuntimeError, match="Expected MMseqs2 search output"):
        prepare_swissprot.audit_split_leakage(
            splits,
            backend=prepare_swissprot.LeakageAuditBackend.MMSEQS,
            work_dir=work_dir,
        )

    # 3. Malformed hits.tsv (< 9 columns) raises ValueError.
    def _malformed_hits_run(cmd: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is True
        pathlib.Path(cmd[4]).write_text("VAL_0\tTR_0\t0.50\t40\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _malformed_hits_run)
    with pytest.raises(ValueError, match="Malformed MMseqs2 search line"):
        prepare_swissprot.audit_split_leakage(
            splits,
            backend=prepare_swissprot.LeakageAuditBackend.MMSEQS,
            work_dir=work_dir,
        )
