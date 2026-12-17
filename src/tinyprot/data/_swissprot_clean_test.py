"""Unit tests for Swiss-Prot download, column normalization, cleaning, and FASTA export."""

from collections.abc import Generator, Iterator
import contextlib
import pathlib

import httpx
import pandas as pd
import pytest

from tinyprot.data import _swissprot_clean, properties


def _raw_row(
    entry: str,
    sequence: str,
    *,
    fragment: object = "",
    lineage: object = "Bacteria",
    pfam: object = "",
) -> dict[str, object]:
    return {
        "Entry": entry,
        "Sequence": sequence,
        "Fragment": fragment,
        "Taxonomic lineage": lineage,
        "Pfam": pfam,
    }


def test_download_swissprot_tsv_atomic_write_and_cleanup(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    def _stream(*, fail: bool) -> Generator[_FakeResponse]:
        yield _FakeResponse(fail=fail)

    monkeypatch.setattr(httpx, "stream", lambda *_a, **_k: _stream(fail=False))
    out_path = tmp_path / "raw" / "swissprot.tsv"
    written = _swissprot_clean.download_swissprot_tsv(out_path)
    assert written == out_path
    assert out_path.read_bytes() == payload
    assert [p.name for p in out_path.parent.iterdir()] == ["swissprot.tsv"]

    monkeypatch.setattr(httpx, "stream", lambda *_a, **_k: _stream(fail=True))
    fail_path = tmp_path / "fail_dir" / "swissprot.tsv"
    with pytest.raises(httpx.HTTPStatusError, match="boom"):
        _swissprot_clean.download_swissprot_tsv(fail_path)
    assert not fail_path.exists()
    assert list(fail_path.parent.iterdir()) == []


def test_clean_swissprot_table_filtering_parsing_and_dedup() -> None:
    seq_dup = "MKTLLVAGKDEFWYHRSTQN" * 2  # 40 AA
    raw = pd.DataFrame(
        [
            _raw_row("P_FRAG", "M" * 40, fragment="fragment", pfam="PF00001;"),
            _raw_row("P_SHORT", "M" * 31),
            _raw_row("P_LONG", "V" * 51, lineage="Archaea"),
            _raw_row("P_NONCANON", "MKTLLVAGKX" + "A" * 30, lineage="Eukaryota"),
            # Exact duplicates: P_DUP_B (2 Pfams) beats P_DUP_A (1 Pfam) and ties P_DUP_C (2 Pfams),
            # winning on lexicographically smaller accession.
            _raw_row(
                "P_DUP_A",
                seq_dup,
                lineage="cellular organisms (no rank), Bacteria (domain)",
                pfam="PF00001;",
            ),
            _raw_row(
                "P_DUP_C",
                seq_dup,
                fragment="false",
                lineage="cellular organisms (no rank), Eukaryota (domain)",
                pfam="PF00069; PF00001; PF00069;",
            ),
            _raw_row(
                "P_DUP_B",
                seq_dup,
                fragment=None,
                lineage="Viruses (no rank), Riboviria (realm)",
                pfam="PF00400;PF00069;",
            ),
            _raw_row("P_MIN", "A" * 32, lineage="Archaea (domain), Euryarchaeota (phylum)"),
            _raw_row(
                "P_MAX",
                "G" * 50,
                lineage="unclassified sequences",
                pfam="PF00100;invalid_id;PF00010;",
            ),
        ]
    )

    cleaned = _swissprot_clean.clean_swissprot_table(raw, min_seq_len=32, max_seq_len=50)
    assert cleaned["accession"].tolist() == ["P_DUP_B", "P_MAX", "P_MIN"]

    by_acc = {row["accession"]: row for row in cleaned.to_dict(orient="records")}
    assert by_acc["P_DUP_B"]["superkingdom_id"] == int(properties.Superkingdom.VIRUSES)
    assert by_acc["P_DUP_B"]["all_pfam_ids"] == ["PF00069", "PF00400"]
    assert by_acc["P_MIN"]["superkingdom_id"] == int(properties.Superkingdom.ARCHAEA)
    assert by_acc["P_MIN"]["all_pfam_ids"] == []
    assert by_acc["P_MAX"]["superkingdom_id"] == int(properties.Superkingdom.NULL)
    assert by_acc["P_MAX"]["all_pfam_ids"] == ["PF00010", "PF00100"]


@pytest.mark.parametrize(
    ("frame", "kwargs", "match"),
    (
        (
            pd.DataFrame([{"Entry": "P1", "accession": "P2", "Sequence": "A" * 40}]),
            {},
            "duplicate columns",
        ),
        (
            pd.DataFrame([{"Entry": "P1"}]),
            {},
            "missing required columns",
        ),
        (
            pd.DataFrame([{"Entry": "P1", "Sequence": "A" * 40}]),
            {"min_seq_len": 50, "max_seq_len": 40},
            "Invalid length bounds",
        ),
    ),
)
def test_clean_swissprot_table_validation(
    frame: pd.DataFrame,
    kwargs: dict[str, int],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        _swissprot_clean.clean_swissprot_table(frame, **kwargs)


@pytest.mark.parametrize(
    ("raw_pfam", "expected"),
    (
        (None, ()),
        ("", ()),
        ("PF00400; pf00069 ; invalid; PF00069;", ("PF00069", "PF00400")),
        (["PF00100", None, "PF00010", "PF00100"], ("PF00010", "PF00100")),
    ),
)
def test_parse_pfam_ids(raw_pfam: object, expected: tuple[str, ...]) -> None:
    assert _swissprot_clean.parse_pfam_ids(raw_pfam) == expected


def test_write_fasta(tmp_path: pathlib.Path) -> None:
    out = _swissprot_clean.write_fasta(["P1", "P2"], ["MKT", "ACDE"], tmp_path / "sub" / "seq.fa")
    assert out.read_text(encoding="utf-8") == ">P1\nMKT\n>P2\nACDE\n"
