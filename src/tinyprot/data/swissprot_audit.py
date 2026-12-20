"""Post-split sequence leakage auditing with MMseqs2 and pyhmmer backends."""

from collections.abc import Generator, Sequence
import contextlib
import dataclasses
import enum
import itertools
import pathlib
import shutil
import tempfile
from typing import Final, Protocol

import pandas as pd
import pyhmmer

from tinyprot.data import swissprot_clean, swissprot_split

DEFAULT_LEAKAGE_MIN_IDENTITY: Final = 0.30
DEFAULT_LEAKAGE_MIN_COVERAGE: Final = 0.80

_PHMMER_EVALUE: Final = 10.0
_MMSEQS_AUDIT_SENSITIVITY: Final = 7.5
_MMSEQS_AUDIT_EVALUE: Final = "1e-3"
_MMSEQS_AUDIT_FORMAT_OUTPUT: Final = "query,target,fident,alnlen,qlen,tlen,qcov,tcov,evalue"
_MIN_MMSEQS_HITS_COLS: Final = 9
_MMSEQS_AUDIT_MISSING_MSG: Final = (
    "MMseqs2 ('mmseqs') was not found on PATH for leakage auditing. Install MMseqs2 "
    "or pass --leakage-audit-backend pyhmmer."
)


class LeakageAuditBackend(enum.StrEnum):
    """Search backend used for post-split train-vs-eval leakage auditing."""

    AUTO = enum.auto()
    MMSEQS = enum.auto()
    PYHMMER = enum.auto()


@dataclasses.dataclass(frozen=True, slots=True)
class LeakageAuditResult:
    """Filtered split tables and dropped held-out accessions from auditing."""

    splits: swissprot_split.SplitTables
    dropped_val: tuple[str, ...]
    dropped_test: tuple[str, ...]


class _AlignmentLike(Protocol):
    """Minimal alignment interface shared by pyhmmer and test doubles."""

    @property
    def hmm_length(self) -> int: ...

    @property
    def target_length(self) -> int: ...

    @property
    def hmm_sequence(self) -> str: ...

    @property
    def target_sequence(self) -> str: ...


def _alignment_identity_and_coverage(alignment: _AlignmentLike) -> tuple[float, float]:
    """Computes alignment column identity and shorter-sequence coverage.

    Counts total alignment columns including gaps from the aligned HMM string
    rather than calling len on the alignment object, because pyhmmer's length
    method returns the HMM span difference (off by one and excluding target
    insertions).

    Args:
        alignment: Pairwise local alignment providing query and target sequences
            and original residue lengths.

    Returns:
        Two-tuple of column identity fraction and shorter-sequence aligned
        coverage fraction.

    Raises:
        ValueError: If the aligned query and target strings differ in length.
    """
    q_aln = alignment.hmm_sequence
    t_aln = alignment.target_sequence
    if len(q_aln) != len(t_aln):
        raise ValueError(f"Mismatched alignment sequence lengths: {len(q_aln)} vs {len(t_aln)}.")
    aln_cols = len(q_aln)
    min_seq_len = min(alignment.hmm_length, alignment.target_length)
    if aln_cols == 0 or min_seq_len == 0:
        return 0.0, 0.0

    aligned_pairs = 0
    identical_pairs = 0
    for q_ch, t_ch in zip(q_aln, t_aln, strict=True):
        if q_ch.isalpha() and t_ch.isalpha():
            aligned_pairs += 1
            if q_ch.upper() == t_ch.upper():
                identical_pairs += 1

    return identical_pairs / aln_cols, aligned_pairs / min_seq_len


def _alignment_exceeds_leakage(
    alignment: _AlignmentLike,
    *,
    min_identity: float,
    min_coverage: float,
) -> bool:
    """Returns whether a local alignment crosses identity and coverage cutoffs."""
    identity, coverage = _alignment_identity_and_coverage(alignment)
    return identity >= min_identity and coverage >= min_coverage


def _find_leaking_accessions(
    held_out: pd.DataFrame,
    train_block: pyhmmer.easel.DigitalSequenceBlock,
    train_seq_set: frozenset[str],
    alphabet: pyhmmer.easel.Alphabet,
    *,
    min_identity: float,
    min_coverage: float,
    threads: int,
) -> frozenset[str]:
    """Finds held-out accessions with a leaking local hit in the training block.

    Args:
        held_out: Held-out split table with accession and sequence columns.
        train_block: Digitized training sequence block searched by phmmer.
        train_seq_set: Exact training sequences for fast exact-match detection.
        alphabet: Easel amino acid alphabet for digitizing query sequences.
        min_identity: Alignment identity threshold flagging a leak.
        min_coverage: Shorter-sequence alignment coverage threshold.
        threads: Number of CPU threads passed to phmmer.

    Returns:
        Frozen set of held-out accessions matching a training sequence above
        both cutoffs.
    """
    if held_out.empty or len(train_block) == 0:
        return frozenset()

    leaking: set[str] = set()
    queries: list[pyhmmer.easel.DigitalSequence] = []
    for acc, seq in zip(held_out["accession"].tolist(), held_out["sequence"].tolist(), strict=True):
        acc_str, seq_str = str(acc), str(seq)
        if seq_str in train_seq_set:
            leaking.add(acc_str)
            continue
        queries.append(
            pyhmmer.easel.TextSequence(name=acc_str, sequence=seq_str).digitize(alphabet)
        )

    if not queries:
        return frozenset(leaking)

    for top_hits in pyhmmer.hmmer.phmmer(
        queries,
        train_block,
        cpus=max(1, threads),
        E=_PHMMER_EVALUE,
    ):
        query_name = top_hits.query.name
        if query_name in leaking:
            continue
        for hit in top_hits:
            if any(
                _alignment_exceeds_leakage(
                    domain.alignment,
                    min_identity=min_identity,
                    min_coverage=min_coverage,
                )
                for domain in hit.domains
            ):
                leaking.add(query_name)
                break
    return frozenset(leaking)


def _resolve_leakage_backend(backend: LeakageAuditBackend) -> LeakageAuditBackend:
    """Resolves AUTO to MMSEQS when mmseqs is on PATH, otherwise PYHMMER."""
    if backend is LeakageAuditBackend.AUTO:
        return (
            LeakageAuditBackend.MMSEQS
            if shutil.which("mmseqs") is not None
            else LeakageAuditBackend.PYHMMER
        )
    return backend


@contextlib.contextmanager
def _leakage_audit_dir(work_dir: pathlib.Path | None) -> Generator[pathlib.Path]:
    """Yields a working directory for MMseqs2 leakage auditing."""
    if work_dir is not None:
        audit_dir = work_dir / "leakage_audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        yield audit_dir
        return
    with tempfile.TemporaryDirectory(prefix="tinyprot_leakage_audit_") as tmp_root:
        yield pathlib.Path(tmp_root)


def _parse_mmseqs_leakage_hits(
    hits_tsv: pathlib.Path,
    *,
    min_identity: float,
    min_coverage: float,
) -> frozenset[str]:
    """Parses MMseqs2 easy-search TSV hits exceeding the leakage cutoffs.

    Args:
        hits_tsv: Path to the tab-separated MMseqs2 search output file.
        min_identity: Minimum fractional identity required to flag a leak.
        min_coverage: Minimum query or target coverage required to flag a leak.

    Returns:
        Frozen set of leaking query accessions.

    Raises:
        ValueError: If any non-empty TSV line has fewer than the expected
            number of tab-separated columns.
    """
    leaking: set[str] = set()
    with hits_tsv.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split("\t")
            if len(parts) < _MIN_MMSEQS_HITS_COLS:
                raise ValueError(
                    f"Malformed MMseqs2 search line {line_num} in {hits_tsv}: "
                    f"expected at least {_MIN_MMSEQS_HITS_COLS} tab-separated fields, "
                    f"got {len(parts)}."
                )
            fident, qcov, tcov = float(parts[2]), float(parts[6]), float(parts[7])
            if fident >= min_identity and max(qcov, tcov) >= min_coverage:
                leaking.add(parts[0].strip())
    return frozenset(leaking)


def _run_mmseqs_leakage_search(
    mmseqs_bin: str,
    audit_dir: pathlib.Path,
    *,
    query_accs: Sequence[str],
    query_seqs: Sequence[str],
    train_accessions: Sequence[str],
    train_sequences: Sequence[str],
    min_identity: float,
    min_coverage: float,
    threads: int,
) -> frozenset[str]:
    """Runs MMseqs2 easy-search against training sequences and parses leaks.

    Args:
        mmseqs_bin: Path to the mmseqs executable.
        audit_dir: Working directory for temporary FASTA, search, and scratch
            files.
        query_accs: Held-out query sequence accessions.
        query_seqs: Held-out query amino acid sequences.
        train_accessions: Training target sequence accessions.
        train_sequences: Training target amino acid sequences.
        min_identity: Fractional sequence identity threshold.
        min_coverage: Alignment coverage threshold.
        threads: Number of CPU threads for MMseqs2.

    Returns:
        Frozen set of query accessions with a leaking hit against training
        sequences.
    """
    train_fasta = swissprot_clean.write_fasta(
        train_accessions, train_sequences, audit_dir / "train.fasta"
    )
    held_out_fasta = swissprot_clean.write_fasta(
        query_accs, query_seqs, audit_dir / "held_out.fasta"
    )
    hits_tsv = audit_dir / "hits.tsv"
    hits_tsv.unlink(missing_ok=True)
    tmp_dir = audit_dir / "tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        mmseqs_bin,
        "easy-search",
        str(held_out_fasta),
        str(train_fasta),
        str(hits_tsv),
        str(tmp_dir),
        "-s",
        str(_MMSEQS_AUDIT_SENSITIVITY),
        "-e",
        _MMSEQS_AUDIT_EVALUE,
        "--min-seq-id",
        str(min_identity),
        "--threads",
        str(max(1, threads)),
        "--format-output",
        _MMSEQS_AUDIT_FORMAT_OUTPUT,
    ]
    swissprot_split.run_mmseqs(
        cmd, subcommand="easy-search", expected_output=hits_tsv, output_label="search"
    )
    return _parse_mmseqs_leakage_hits(
        hits_tsv, min_identity=min_identity, min_coverage=min_coverage
    )


def _find_leaking_accessions_mmseqs(
    splits: swissprot_split.SplitTables,
    train_accessions: Sequence[str],
    train_sequences: Sequence[str],
    train_seq_set: frozenset[str],
    *,
    min_identity: float,
    min_coverage: float,
    threads: int,
    work_dir: pathlib.Path | None,
) -> tuple[frozenset[str], frozenset[str]]:
    """Finds leaking validation and test accessions via MMseqs2 easy-search.

    Args:
        splits: Split tables containing validation and test rows to audit.
        train_accessions: Training sequence accessions.
        train_sequences: Training amino acid sequences.
        train_seq_set: Exact training sequences for fast exact-match detection.
        min_identity: Fractional sequence identity threshold.
        min_coverage: Alignment coverage threshold.
        threads: Number of CPU threads for MMseqs2.
        work_dir: Optional working directory for MMseqs2 scratch files.

    Returns:
        Two-tuple of leaking validation and test accession sets.
    """
    mmseqs_bin = swissprot_split.require_mmseqs_bin(_MMSEQS_AUDIT_MISSING_MSG)
    val_accs = [str(acc) for acc in splits.val["accession"].tolist()]
    val_seqs = [str(seq) for seq in splits.val["sequence"].tolist()]
    test_accs = [str(acc) for acc in splits.test["accession"].tolist()]
    test_seqs = [str(seq) for seq in splits.test["sequence"].tolist()]

    leaking: set[str] = set()
    query_accs: list[str] = []
    query_seqs: list[str] = []
    for acc, seq in itertools.chain(
        zip(val_accs, val_seqs, strict=True),
        zip(test_accs, test_seqs, strict=True),
    ):
        if seq in train_seq_set:
            leaking.add(acc)
        else:
            query_accs.append(acc)
            query_seqs.append(seq)

    if query_accs:
        with _leakage_audit_dir(work_dir) as audit_dir:
            leaking.update(
                _run_mmseqs_leakage_search(
                    mmseqs_bin,
                    audit_dir,
                    query_accs=query_accs,
                    query_seqs=query_seqs,
                    train_accessions=train_accessions,
                    train_sequences=train_sequences,
                    min_identity=min_identity,
                    min_coverage=min_coverage,
                    threads=threads,
                )
            )
    return frozenset(leaking.intersection(val_accs)), frozenset(leaking.intersection(test_accs))


def _find_leaking_accessions_pyhmmer(
    splits: swissprot_split.SplitTables,
    train_accessions: Sequence[str],
    train_sequences: Sequence[str],
    train_seq_set: frozenset[str],
    *,
    min_identity: float,
    min_coverage: float,
    threads: int,
) -> tuple[frozenset[str], frozenset[str]]:
    """Finds leaking validation and test accessions via pyhmmer phmmer.

    Args:
        splits: Split tables containing validation and test rows to audit.
        train_accessions: Training sequence accessions.
        train_sequences: Training amino acid sequences.
        train_seq_set: Exact training sequences for fast exact-match detection.
        min_identity: Fractional alignment identity threshold.
        min_coverage: Shorter-sequence alignment coverage threshold.
        threads: Number of CPU threads for pyhmmer.

    Returns:
        Two-tuple of leaking validation and test accession sets.
    """
    alphabet: pyhmmer.easel.Alphabet = pyhmmer.easel.Alphabet.amino()
    train_block: pyhmmer.easel.DigitalSequenceBlock = pyhmmer.easel.DigitalSequenceBlock(
        alphabet,
        [
            pyhmmer.easel.TextSequence(name=acc, sequence=seq).digitize(alphabet)
            for acc, seq in zip(train_accessions, train_sequences, strict=True)
        ],
    )
    dropped_val = _find_leaking_accessions(
        splits.val,
        train_block,
        train_seq_set,
        alphabet,
        min_identity=min_identity,
        min_coverage=min_coverage,
        threads=threads,
    )
    dropped_test = _find_leaking_accessions(
        splits.test,
        train_block,
        train_seq_set,
        alphabet,
        min_identity=min_identity,
        min_coverage=min_coverage,
        threads=threads,
    )
    return dropped_val, dropped_test


def _drop_accessions(frame: pd.DataFrame, dropped: frozenset[str]) -> pd.DataFrame:
    """Drops rows whose accession is flagged as leaking and resets the index."""
    out = (
        frame.loc[~frame["accession"].isin(dropped)].reset_index(drop=True)
        if dropped
        else frame.reset_index(drop=True)
    )
    if not isinstance(out, pd.DataFrame):
        raise TypeError(f"Expected DataFrame after filtering, got {type(out).__name__}.")
    return out


def audit_split_leakage(
    splits: swissprot_split.SplitTables,
    *,
    min_identity: float = DEFAULT_LEAKAGE_MIN_IDENTITY,
    min_coverage: float = DEFAULT_LEAKAGE_MIN_COVERAGE,
    threads: int = swissprot_split.DEFAULT_THREADS,
    backend: LeakageAuditBackend = LeakageAuditBackend.AUTO,
    work_dir: pathlib.Path | None = None,
) -> LeakageAuditResult:
    """Audits validation and test splits against train for sequence leakage.

    Drops any held-out sequence with an exact match in the training split or a
    local alignment hit exceeding the configured identity and coverage cutoffs
    (using MMseqs2 easy-search at sensitivity 7.5 when available, or pyhmmer
    phmmer otherwise).

    Args:
        splits: Split tables to audit.
        min_identity: Identity threshold for flagging a leak.
        min_coverage: Shorter-sequence alignment coverage threshold.
        threads: Number of CPU threads for the search backend.
        backend: Search backend; AUTO prefers MMSEQS if mmseqs is on PATH and
            falls back to PYHMMER otherwise.
        work_dir: Optional working directory for MMseqs2 temporary search files;
            uses a leakage_audit subdirectory when provided, else a temporary
            directory.

    Returns:
        Audit result containing filtered split tables and sorted tuples of
        dropped validation and test accessions.

    Raises:
        ValueError: If an unsupported leakage audit backend is supplied.
    """
    if splits.train.empty:
        return LeakageAuditResult(splits=splits, dropped_val=(), dropped_test=())

    train_accessions = [str(acc) for acc in splits.train["accession"].tolist()]
    train_sequences = [str(seq) for seq in splits.train["sequence"].tolist()]
    train_seq_set = frozenset(train_sequences)

    resolved_backend = _resolve_leakage_backend(backend)
    if resolved_backend is LeakageAuditBackend.MMSEQS:
        dropped_val, dropped_test = _find_leaking_accessions_mmseqs(
            splits,
            train_accessions,
            train_sequences,
            train_seq_set,
            min_identity=min_identity,
            min_coverage=min_coverage,
            threads=threads,
            work_dir=work_dir,
        )
    elif resolved_backend is LeakageAuditBackend.PYHMMER:
        dropped_val, dropped_test = _find_leaking_accessions_pyhmmer(
            splits,
            train_accessions,
            train_sequences,
            train_seq_set,
            min_identity=min_identity,
            min_coverage=min_coverage,
            threads=threads,
        )
    else:
        raise ValueError(f"Unsupported leakage audit backend: {resolved_backend!r}.")

    return LeakageAuditResult(
        splits=swissprot_split.SplitTables(
            train=splits.train.reset_index(drop=True),
            val=_drop_accessions(splits.val, dropped_val),
            test=_drop_accessions(splits.test, dropped_test),
        ),
        dropped_val=tuple(sorted(dropped_val)),
        dropped_test=tuple(sorted(dropped_test)),
    )
