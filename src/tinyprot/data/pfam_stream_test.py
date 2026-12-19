"""Unit tests for tinyprot.data.pfam_stream."""

import gzip
import logging

import numpy as np
import pytest

from tinyprot.data import pfam_stream, properties, vocab

_AA_ALPHABET = tuple(vocab.AMINO_ACIDS)


def _random_seq(rng: np.random.Generator, length: int) -> str:
    indices = rng.integers(0, len(_AA_ALPHABET), size=length)
    return "".join(_AA_ALPHABET[int(i)] for i in indices)


def _hmm_block(identifier: str, acc: str, desc: str, entry_type: str, ml: str) -> list[str]:
    return [
        f"#=GF ID   {identifier}",
        f"#=GF AC   {acc}",
        f"#=GF DE   {desc}",
        f"#=GF TP   {entry_type}",
        f"#=GF ML   {ml}",
        "//",
    ]


@pytest.mark.parametrize(
    ("chunks", "expected"),
    (
        ((), ()),
        ((b"line1\nli", b"ne2\nline3"), ("line1", "line2", "line3")),
        (
            tuple(bytes([b]) for b in "日本語\r\n蛋白\n".encode()),
            ("日本語", "蛋白"),
        ),
        (
            (b"line1\r", b"\nline2\r\nline3\r"),
            ("line1", "line2", "line3"),
        ),
        (
            tuple(
                gzip.compress(b"alpha\r\nbeta\ngamma\r\n")[i : i + 7]
                for i in range(0, len(gzip.compress(b"alpha\r\nbeta\ngamma\r\n")), 7)
            ),
            ("alpha", "beta", "gamma"),
        ),
        (
            (gzip.compress(b"part1\npart2\n") + gzip.compress(b"part3\npart4"),),
            ("part1", "part2", "part3", "part4"),
        ),
    ),
)
def test_iter_decompressed_lines(chunks: tuple[bytes, ...], expected: tuple[str, ...]) -> None:
    assert tuple(pfam_stream.iter_decompressed_lines(chunks)) == expected


@pytest.mark.parametrize(
    "chunks",
    (
        (gzip.compress(b"alpha\nbeta\ngamma\n")[:-1],),
        (gzip.compress(b"alpha\nbeta\ngamma\n")[:-10],),
        (gzip.compress(b"ok\n") + gzip.compress(b"truncated\n")[:-4],),
    ),
)
def test_iter_decompressed_lines_truncated_gzip_raises(chunks: tuple[bytes, ...]) -> None:
    with pytest.raises(EOFError, match="Truncated gzip stream"):
        list(pfam_stream.iter_decompressed_lines(chunks))


def test_parse_pfam_hmm_dat_filters_globular_domains() -> None:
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
    eligible = pfam_stream.parse_pfam_hmm_dat(lines, min_model_len=55, max_model_len=240)
    assert set(eligible.keys()) == {"PF51254", "PF00018"}
    assert eligible["PF51254"] == pfam_stream.PfamFamilyInfo(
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
def test_parse_pfam_fasta_header(header: str, expected: tuple[str, str] | None) -> None:
    assert pfam_stream.parse_pfam_fasta_header(header) == expected


def test_iter_pfam_fasta_records_skips_ineligible_families() -> None:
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
        pfam_stream.iter_pfam_fasta_records(lines, eligible_families=frozenset({"PF00010"}))
    )
    assert records == (
        ("PF00010", "KEEP1/1-60", "ACDEFGHIKL"),
        ("PF00010", "KEEP2/5-65", "MNPQR"),
    )


def test_select_top_pfam_families_streaming_tiebreak_and_non_contiguous(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rng = np.random.default_rng(13)
    f1_seqs = [_random_seq(rng, 60) for _ in range(5)]
    f2_seqs = [_random_seq(rng, 60) for _ in range(5)]
    f3_seqs = [_random_seq(rng, 60) for _ in range(3)]
    f4_seqs = [_random_seq(rng, 60) for _ in range(6)]
    records = [
        *[("PF00020", f"B{i}", s) for i, s in enumerate(f2_seqs)],
        ("PF00020", "B_SHORT", "ACDEF"),
        ("PF00020", "B_NONCANON", "ACDEFX" * 10),
        *[("PF00010", f"A{i}", s) for i, s in enumerate(f1_seqs)],
        ("PF00010", "A0_DUP", f1_seqs[0]),
        *[("PF00030", f"C{i}", s) for i, s in enumerate(f3_seqs)],
        *[("PF00040", f"D{i}", s) for i, s in enumerate(f4_seqs)],
        ("PF00010", "A_EXTRA", _random_seq(rng, 65)),
    ]

    with caplog.at_level(logging.WARNING):
        selected = pfam_stream.select_top_pfam_families(
            records,
            num_families=2,
            max_per_family=4,
            min_seq_len=50,
            max_seq_len=254,
            seed=7,
        )

    assert "Non-contiguous Pfam family block" in caplog.text
    assert [fam.pfam_acc for fam in selected] == ["PF00010", "PF00040"]
    assert selected[0].total_valid_count == 7
    assert selected[1].total_valid_count == 6
    assert all(len(fam.records) == 4 for fam in selected)

    full = pfam_stream.select_top_pfam_families(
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


def test_pfam_release_39_0_urls_are_pinned() -> None:
    assert pfam_stream.PFAM_RELEASE == "39.0"
    assert pfam_stream.PFAM_HMM_DAT_URL == (
        "https://ftp.ebi.ac.uk/pub/databases/Pfam/releases/Pfam39.0/Pfam-A.hmm.dat.gz"
    )
    assert pfam_stream.PFAM_FASTA_URL == (
        "https://ftp.ebi.ac.uk/pub/databases/Pfam/releases/Pfam39.0/Pfam-A.fasta.gz"
    )


def test_max_kd19_window_exact_and_validation() -> None:
    # Hydrophilic flank + 19-residue isoleucine TM helix (KD=4.5) + flank.
    tm_seq = "D" * 15 + "I" * 19 + "K" * 15
    assert pfam_stream.max_kd19_window(tm_seq) == pytest.approx(4.5)
    assert pfam_stream.max_kd19_window(tm_seq.lower()) == pytest.approx(4.5)

    # Compare against explicit reference sliding mean on a mixed sequence.
    mixed = "MKTLLVAGKDEFWYHRSTQNACDEFGHIKLMNPQRSTVWY"
    expected = max(
        sum(properties.KYTE_DOOLITTLE[aa] for aa in mixed[i : i + 19]) / 19
        for i in range(len(mixed) - 19 + 1)
    )
    assert pfam_stream.max_kd19_window(mixed) == pytest.approx(expected)

    # Sequences shorter than window fall back to full-sequence mean.
    short = "AIKD"
    short_mean = sum(properties.KYTE_DOOLITTLE[aa] for aa in short) / len(short)
    assert pfam_stream.max_kd19_window(short, window=19) == pytest.approx(short_mean)

    with pytest.raises(ValueError, match="window"):
        pfam_stream.max_kd19_window("ACDEF", window=0)
    with pytest.raises(ValueError, match="non-empty"):
        pfam_stream.max_kd19_window("")
    with pytest.raises(ValueError, match="non-canonical"):
        pfam_stream.max_kd19_window("ACDEFX")
    with pytest.raises(ValueError, match="non-canonical"):
        pfam_stream.max_kd19_window("ACDEFé")


def test_filter_tm_families_rejects_membrane_and_backfills() -> None:
    soluble_seq = "DKERQNDKERQNDKERQNDKERQNDKERQNDKERQNDKERQN"
    tm_seq = "D" * 15 + "ILVFILVFILVFILVFILV" + "K" * 15
    candidates = (
        pfam_stream.SelectedFamily(
            pfam_acc="PF00001",
            total_valid_count=500,
            records=tuple((f"S1_{i}", soluble_seq) for i in range(4)),
        ),
        pfam_stream.SelectedFamily(
            pfam_acc="PF01694",
            total_valid_count=450,
            records=(
                ("TM_0", tm_seq),
                ("TM_1", tm_seq),
                ("TM_2", soluble_seq),
                ("TM_3", soluble_seq),
            ),
        ),
        pfam_stream.SelectedFamily(
            pfam_acc="PF00002",
            total_valid_count=400,
            # Exactly 1/4 = 0.25 meets max_tm_family_frac=0.25 (strict > rejects).
            records=(
                ("B_0", tm_seq),
                ("B_1", soluble_seq),
                ("B_2", soluble_seq),
                ("B_3", soluble_seq),
            ),
        ),
        pfam_stream.SelectedFamily(
            pfam_acc="PF00003",
            total_valid_count=350,
            records=tuple((f"S3_{i}", soluble_seq) for i in range(4)),
        ),
    )

    kept, rejected = pfam_stream.filter_tm_families(
        candidates,
        num_families=2,
        tm_window=19,
        tm_kd_threshold=1.6,
        max_tm_family_frac=0.25,
    )
    assert [fam.pfam_acc for fam in kept] == ["PF00001", "PF00002"]
    assert [fam.pfam_acc for fam in rejected] == ["PF01694"]

    with pytest.raises(ValueError, match="Invalid TM filter"):
        pfam_stream.filter_tm_families(candidates, num_families=2, max_tm_family_frac=1.5)
