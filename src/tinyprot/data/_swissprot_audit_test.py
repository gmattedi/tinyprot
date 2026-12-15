"""Unit tests for MMseqs2 clustering and post-split train-vs-eval leakage auditing."""

from collections.abc import Sequence
import dataclasses
import pathlib
import shutil
import subprocess

import numpy as np
import pandas as pd
import pyhmmer
import pytest

from tinyprot.data import _swissprot_audit, _swissprot_split, vocab

_AA_ALPHABET = tuple(vocab.AMINO_ACIDS)


def _random_seq(rng: np.random.Generator, length: int) -> str:
    indices = rng.integers(0, len(_AA_ALPHABET), size=length)
    return "".join(_AA_ALPHABET[int(i)] for i in indices)


def _mutate_seq(seq: str, positions: tuple[int, ...]) -> str:
    chars = list(seq)
    for pos in positions:
        chars[pos] = _AA_ALPHABET[(_AA_ALPHABET.index(chars[pos]) + 7) % len(_AA_ALPHABET)]
    return "".join(chars)


def _split_df(entries: Sequence[tuple[str, str]], *, superkingdom_id: int = 1) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "accession": acc,
                "sequence": seq,
                "superkingdom_id": superkingdom_id,
                "all_pfam_ids": [],
                "cluster_id": acc,
                "cluster_size": 1,
            }
            for acc, seq in entries
        ]
    )


def test_audit_split_leakage_catches_single_domain_in_multidomain_train() -> None:
    rng = np.random.default_rng(2026)
    shared_domain = _random_seq(rng, 64)
    multidomain_train = _random_seq(rng, 64) + shared_domain + _random_seq(rng, 64)
    leaking_val_seq = _mutate_seq(shared_domain, (5, 20, 38, 55))

    splits = _swissprot_split.SplitTables(
        train=_split_df(
            [
                ("TR_MULTI", multidomain_train),
                *((f"TR_{i}", _random_seq(rng, 90)) for i in range(5)),
            ]
        ),
        val=_split_df([("VAL_LEAK", leaking_val_seq), ("VAL_CLEAN", _random_seq(rng, 70))]),
        test=_split_df([("TEST_CLEAN", _random_seq(rng, 80))], superkingdom_id=2),
    )
    result = _swissprot_audit.audit_split_leakage(
        splits,
        min_identity=0.30,
        min_coverage=0.80,
        threads=1,
        backend=_swissprot_audit.LeakageAuditBackend.PYHMMER,
    )

    assert result.dropped_val == ("VAL_LEAK",)
    assert result.dropped_test == ()
    assert result.splits.val["accession"].tolist() == ["VAL_CLEAN"]
    assert result.splits.test["accession"].tolist() == ["TEST_CLEAN"]
    assert len(result.splits.train) == 6


@dataclasses.dataclass(frozen=True)
class _FakeAlignment:
    hmm_length: int
    target_length: int
    hmm_sequence: str
    target_sequence: str


@pytest.mark.parametrize(
    ("aln", "expected_id", "expected_cov", "exceeds"),
    (
        (
            _FakeAlignment(60, 60, "MKTLLVAGKDEFWYHRSTQN" * 3, "MKTLLVAGKDEFWYHRSTQN" * 3),
            1.0,
            1.0,
            True,
        ),
        # 60 alignment columns (54 aligned + 6 insertions):
        # 18/60=0.30 -> exceeds; 17/60 -> does not.
        (
            _FakeAlignment(60, 66, "A" * 54 + "." * 6, "A" * 18 + "C" * 36 + "g" * 6),
            0.30,
            0.90,
            True,
        ),
        (
            _FakeAlignment(60, 66, "A" * 54 + "." * 6, "A" * 17 + "C" * 37 + "g" * 6),
            17 / 60,
            0.90,
            False,
        ),
    ),
)
def test_alignment_identity_and_coverage_synthetic(
    aln: _FakeAlignment,
    expected_id: float,
    expected_cov: float,
    *,
    exceeds: bool,
) -> None:
    identity, coverage = _swissprot_audit._alignment_identity_and_coverage(aln)
    assert 0.0 <= identity <= 1.0
    assert identity == pytest.approx(expected_id)
    assert coverage == pytest.approx(expected_cov)
    assert (
        _swissprot_audit._alignment_exceeds_leakage(aln, min_identity=0.30, min_coverage=0.80)
        is exceeds
    )


def test_alignment_identity_and_coverage_real_pyhmmer() -> None:
    # pyhmmer's len(alignment) is hmm_to - hmm_from (59 for a 60-AA hit), so
    # len(alignment.hmm_sequence) is required to keep identity <= 1.0.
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

    exact_id, exact_cov = _swissprot_audit._alignment_identity_and_coverage(
        hits_by_name["EXACT"].best_domain.alignment
    )
    assert exact_id == pytest.approx(1.0)
    assert exact_cov == pytest.approx(1.0)

    gapped_id, gapped_cov = _swissprot_audit._alignment_identity_and_coverage(
        hits_by_name["GAPPED"].best_domain.alignment
    )
    assert 0.0 < gapped_id < 1.0
    assert 0.0 < gapped_cov <= 1.0


def test_audit_split_leakage_mmseqs_backend_thresholds_and_exact_match(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(101)
    train_seq_exact = _random_seq(rng, 60)
    splits = _swissprot_split.SplitTables(
        train=_split_df([("TR_EXACT", train_seq_exact), ("TR_OTHER", _random_seq(rng, 180))]),
        val=_split_df(
            [
                ("VAL_EXACT", train_seq_exact),
                ("VAL_QCOV_LEAK", _random_seq(rng, 64)),
                ("VAL_LOW_ID", _random_seq(rng, 64)),
                ("VAL_CLEAN", _random_seq(rng, 64)),
            ]
        ),
        test=_split_df(
            [
                ("TEST_TCOV_LEAK", _random_seq(rng, 180)),
                ("TEST_LOW_COV", _random_seq(rng, 90)),
            ],
            superkingdom_id=2,
        ),
    )

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/mmseqs")
    recorded_cmds: list[list[str]] = []
    recorded_queries: list[str] = []

    def _fake_mmseqs_run(cmd: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is True
        recorded_cmds.append(cmd)
        recorded_queries.append(pathlib.Path(cmd[2]).read_text(encoding="utf-8"))
        # Columns: query,target,fident,alnlen,qlen,tlen,qcov,tcov,evalue
        pathlib.Path(cmd[4]).write_text(
            "VAL_QCOV_LEAK\tTR_OTHER\t0.35\t54\t64\t180\t0.84\t0.30\t1e-8\n"
            "VAL_LOW_ID\tTR_OTHER\t0.29\t60\t64\t180\t0.94\t0.33\t1e-4\n"
            "TEST_TCOV_LEAK\tTR_EXACT\t0.30\t48\t180\t60\t0.27\t0.80\t1e-6\n"
            "TEST_LOW_COV\tTR_OTHER\t0.90\t50\t90\t180\t0.79\t0.28\t1e-12\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _fake_mmseqs_run)

    work_dir = tmp_path / "work"
    result = _swissprot_audit.audit_split_leakage(
        splits,
        min_identity=0.30,
        min_coverage=0.80,
        threads=2,
        backend=_swissprot_audit.LeakageAuditBackend.MMSEQS,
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
    assert ">VAL_EXACT\n" not in recorded_queries[0]
    assert ">VAL_QCOV_LEAK\n" in recorded_queries[0]
    assert ">TEST_TCOV_LEAK\n" in recorded_queries[0]

    assert result.dropped_val == ("VAL_EXACT", "VAL_QCOV_LEAK")
    assert result.dropped_test == ("TEST_TCOV_LEAK",)
    assert result.splits.val["accession"].tolist() == ["VAL_LOW_ID", "VAL_CLEAN"]
    assert result.splits.test["accession"].tolist() == ["TEST_LOW_COV"]

    result_tmp = _swissprot_audit.audit_split_leakage(
        splits,
        min_identity=0.30,
        min_coverage=0.80,
        threads=2,
        backend=_swissprot_audit.LeakageAuditBackend.MMSEQS,
        work_dir=None,
    )
    assert result_tmp.dropped_val == ("VAL_EXACT", "VAL_QCOV_LEAK")
    assert result_tmp.dropped_test == ("TEST_TCOV_LEAK",)
    assert not pathlib.Path(recorded_cmds[1][4]).exists()


def test_audit_split_leakage_mmseqs_errors_and_auto_resolution(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(505)
    shared = _random_seq(rng, 64)
    splits = _swissprot_split.SplitTables(
        train=_split_df([("TR_0", shared)]),
        val=_split_df([("VAL_NEAR", _mutate_seq(shared, (4, 20, 40)))]),
        test=_split_df([("TEST_CLEAN", _random_seq(rng, 70))], superkingdom_id=2),
    )

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert (
        _swissprot_audit._resolve_leakage_backend(_swissprot_audit.LeakageAuditBackend.AUTO)
        is _swissprot_audit.LeakageAuditBackend.PYHMMER
    )
    with pytest.raises(RuntimeError, match="MMseqs2"):
        _swissprot_audit.audit_split_leakage(
            splits,
            backend=_swissprot_audit.LeakageAuditBackend.MMSEQS,
            work_dir=tmp_path / "work",
        )

    pyhmmer_res = _swissprot_audit.audit_split_leakage(
        splits,
        threads=1,
        backend=_swissprot_audit.LeakageAuditBackend.AUTO,
    )
    assert pyhmmer_res.dropped_val == ("VAL_NEAR",)
    assert pyhmmer_res.dropped_test == ()

    monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/mmseqs")
    assert (
        _swissprot_audit._resolve_leakage_backend(_swissprot_audit.LeakageAuditBackend.AUTO)
        is _swissprot_audit.LeakageAuditBackend.MMSEQS
    )

    def _fail_run(*_args: object, **_kwargs: object) -> None:
        raise subprocess.CalledProcessError(returncode=3, cmd=["/usr/bin/mmseqs", "easy-search"])

    monkeypatch.setattr(subprocess, "run", _fail_run)
    with pytest.raises(RuntimeError, match="exit code 3") as exc_info:
        _swissprot_audit.audit_split_leakage(
            splits,
            backend=_swissprot_audit.LeakageAuditBackend.AUTO,
            work_dir=tmp_path / "work",
        )
    assert isinstance(exc_info.value.__cause__, subprocess.CalledProcessError)


def test_audit_split_leakage_mmseqs_edge_cases_and_stale_tmp_cleanup(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(606)
    splits = _swissprot_split.SplitTables(
        train=_split_df([("TR_0", _random_seq(rng, 60))]),
        val=_split_df([("VAL_0", _random_seq(rng, 60))]),
        test=_split_df([("TEST_0", _random_seq(rng, 60))], superkingdom_id=2),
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
        (tmp_arg / "run_state.db").write_text("temp", encoding="utf-8")
        pathlib.Path(cmd[4]).write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _empty_hits_run)
    for _ in range(2):
        res = _swissprot_audit.audit_split_leakage(
            splits,
            backend=_swissprot_audit.LeakageAuditBackend.MMSEQS,
            work_dir=work_dir,
        )
        assert not stale_marker.exists()
        assert res.dropped_val == ()
        assert res.dropped_test == ()
        assert res.splits.val["accession"].tolist() == ["VAL_0"]
        assert res.splits.test["accession"].tolist() == ["TEST_0"]

    # 2. Missing hits.tsv raises RuntimeError (even if a prior run left hits.tsv on disk).
    def _missing_hits_run(cmd: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is True
        assert not pathlib.Path(cmd[4]).exists()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _missing_hits_run)
    with pytest.raises(RuntimeError, match="Expected MMseqs2 search output"):
        _swissprot_audit.audit_split_leakage(
            splits,
            backend=_swissprot_audit.LeakageAuditBackend.MMSEQS,
            work_dir=work_dir,
        )

    # 3. Malformed hits.tsv (< 9 columns) raises ValueError.
    def _malformed_hits_run(cmd: list[str], *, check: bool) -> subprocess.CompletedProcess[str]:
        assert check is True
        pathlib.Path(cmd[4]).write_text("VAL_0\tTR_0\t0.50\t40\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", _malformed_hits_run)
    with pytest.raises(ValueError, match="Malformed MMseqs2 search line"):
        _swissprot_audit.audit_split_leakage(
            splits,
            backend=_swissprot_audit.LeakageAuditBackend.MMSEQS,
            work_dir=work_dir,
        )
