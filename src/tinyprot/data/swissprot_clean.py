"""UniProt Swiss-Prot download, normalization, filtering, and FASTA export."""

import collections
from collections.abc import Sequence
import math
import os
import pathlib
import re
import tempfile
from typing import Final

import httpx
import immutabledict
import numpy as np
import pandas as pd
import rich.progress

from tinyprot import config
from tinyprot.data import properties, vocab

SWISSPROT_STREAM_URL: Final = (
    "https://rest.uniprot.org/uniprotkb/stream"
    "?query=reviewed:true&format=tsv&fields=accession,sequence,fragment,lineage,xref_pfam"
)
DEFAULT_HTTP_TIMEOUT: Final = 60.0
_DOWNLOAD_CHUNK_BYTES: Final = 65_536

_COLUMN_ALIASES: Final = immutabledict.immutabledict(
    {
        "entry": "accession",
        "accession": "accession",
        "sequence": "sequence",
        "fragment": "fragment",
        "taxonomic lineage": "lineage",
        "lineage": "lineage",
        "pfam": "xref_pfam",
        "xref_pfam": "xref_pfam",
    }
)
_REQUIRED_CLEAN_COLUMNS: Final = ("accession", "sequence")
_CLEANED_COLUMNS: Final = (
    "accession",
    "sequence",
    "superkingdom_id",
    "all_pfam_ids",
)
_FALSY_FRAGMENT_VALUES: Final = frozenset({"", "false", "0", "no", "none", "nan"})
_PFAM_PATTERN: Final = re.compile(r"^PF\d+$")
_LINEAGE_RANK_SUFFIX: Final = re.compile(r"\s*\([^)]*\)\s*$")


def download_swissprot_tsv(
    output_path: pathlib.Path,
    *,
    url: str = SWISSPROT_STREAM_URL,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
) -> pathlib.Path:
    """Streams the UniProt Swiss-Prot TSV atomically to the destination path.

    Args:
        output_path: Destination path for the downloaded TSV file.
        url: UniProt REST stream URL.
        timeout: HTTP request timeout in seconds.

    Returns:
        Path to the written TSV file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = pathlib.Path(tmp_file.name)
            with (
                httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as response,
                rich.progress.Progress(
                    rich.progress.TextColumn("[bold blue]{task.description}"),
                    rich.progress.BarColumn(),
                    rich.progress.DownloadColumn(),
                    rich.progress.TransferSpeedColumn(),
                    rich.progress.TimeElapsedColumn(),
                ) as progress,
            ):
                response.raise_for_status()
                content_length = response.headers.get("content-length")
                total_bytes = int(content_length) if content_length is not None else None
                task_id = progress.add_task("Downloading Swiss-Prot TSV", total=total_bytes)
                for chunk in response.iter_bytes(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                    tmp_file.write(chunk)
                    progress.update(task_id, advance=len(chunk))
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        tmp_path.replace(output_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
        raise
    return output_path


def _is_missing(value: object) -> bool:
    """Returns whether a cell represents a missing value (None, pd.NA, or NaN)."""
    if value is None or value is pd.NA:
        return True
    return isinstance(value, (float, np.floating)) and math.isnan(float(value))


def _is_fragment(value: object) -> bool:
    """Returns whether a UniProt fragment cell marks a fragment entry."""
    if _is_missing(value):
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    return str(value).strip().lower() not in _FALSY_FRAGMENT_VALUES


def parse_lineage_superkingdom(lineage: object) -> int:
    """Extracts the superkingdom ID from a UniProt lineage value.

    Args:
        lineage: Raw lineage cell containing comma- or semicolon-delimited
            taxonomic ranks, or a missing value.

    Returns:
        Matched superkingdom ID, or 0 if missing or unrecognized.
    """
    if _is_missing(lineage):
        return int(properties.Superkingdom.NULL)
    text = str(lineage).strip()
    if not text:
        return int(properties.Superkingdom.NULL)

    for raw_token in re.split(r"[,;]", text):
        cleaned = _LINEAGE_RANK_SUFFIX.sub("", raw_token).strip()
        superkingdom_id = properties.parse_superkingdom(cleaned)
        if superkingdom_id != int(properties.Superkingdom.NULL):
            return superkingdom_id
    return int(properties.Superkingdom.NULL)


def parse_pfam_ids(raw_pfam: object) -> tuple[str, ...]:
    """Parses semicolon-delimited Pfam accessions into a sorted unique tuple.

    Args:
        raw_pfam: Missing value, semicolon-delimited text, or sequence of raw
            Pfam tokens.

    Returns:
        Sorted tuple of unique uppercase Pfam accessions matching PF followed
        by digits.
    """
    if _is_missing(raw_pfam):
        return ()
    if isinstance(raw_pfam, (list, tuple, np.ndarray)):
        raw_tokens = [str(item) for item in raw_pfam if not _is_missing(item)]
    else:
        raw_tokens = str(raw_pfam).split(";")

    pfams = {
        cleaned
        for token in raw_tokens
        if (cleaned := token.strip().upper()) and _PFAM_PATTERN.match(cleaned)
    }
    return tuple(sorted(pfams))


def _normalize_input_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalizes UniProt TSV headers or field names to canonical column names.

    Args:
        frame: Raw Swiss-Prot table with UniProt display or field headers.

    Returns:
        Table with recognized columns renamed to canonical field names.

    Raises:
        ValueError: If duplicate columns map to the same canonical field or
            required columns are missing.
    """
    sources_by_canonical: dict[str, list[str]] = collections.defaultdict(list)
    rename_map: dict[str, str] = {}
    for col in frame.columns:
        col_name = str(col)
        canonical = _COLUMN_ALIASES.get(col_name.strip().lower())
        if canonical is not None:
            sources_by_canonical[canonical].append(col_name)
            rename_map[col_name] = canonical

    duplicates = {key: cols for key, cols in sources_by_canonical.items() if len(cols) > 1}
    if duplicates:
        raise ValueError(
            f"Input Swiss-Prot table has duplicate columns for canonical fields: {duplicates}."
        )

    normalized = frame.rename(columns=rename_map)
    missing = [col for col in _REQUIRED_CLEAN_COLUMNS if col not in normalized.columns]
    if missing:
        raise ValueError(
            f"Input Swiss-Prot table is missing required columns {missing}; "
            f"found columns {list(frame.columns)}."
        )
    return normalized


def _parse_clean_row(
    raw_acc: object,
    raw_seq: object,
    raw_frag: object,
    raw_lin: object,
    raw_pfam: object,
    *,
    min_seq_len: int,
    max_seq_len: int,
) -> tuple[str, str, int, tuple[str, ...]] | None:
    """Validates and parses one raw Swiss-Prot row, or returns None if filtered.

    Args:
        raw_acc: Raw accession cell.
        raw_seq: Raw amino acid sequence cell.
        raw_frag: Raw fragment indicator cell.
        raw_lin: Raw taxonomic lineage cell.
        raw_pfam: Raw Pfam cross-reference cell.
        min_seq_len: Inclusive minimum canonical sequence length.
        max_seq_len: Inclusive maximum canonical sequence length.

    Returns:
        Four-tuple of cleaned accession, uppercase sequence, superkingdom ID,
        and parsed Pfam accessions, or None if the row is filtered out.
    """
    if _is_fragment(raw_frag) or _is_missing(raw_acc) or _is_missing(raw_seq):
        return None

    accession = str(raw_acc).strip()
    seq = str(raw_seq).strip().upper()
    if not accession or not (min_seq_len <= len(seq) <= max_seq_len):
        return None
    if not vocab.is_canonical_sequence(seq):
        return None

    return accession, seq, parse_lineage_superkingdom(raw_lin), parse_pfam_ids(raw_pfam)


def clean_swissprot_table(
    frame: pd.DataFrame,
    *,
    min_seq_len: int = config.DEFAULT_DATA_CONFIG.min_seq_len,
    max_seq_len: int = config.DEFAULT_DATA_CONFIG.max_seq_len,
) -> pd.DataFrame:
    """Filters fragments, invalid or out-of-range sequences, and duplicates.

    When multiple accessions share an identical sequence, keeps the entry with
    the largest number of Pfam annotations, breaking ties by lexicographically
    smallest accession.

    Args:
        frame: Raw Swiss-Prot table using UniProt TSV headers or field names.
        min_seq_len: Inclusive minimum residue length.
        max_seq_len: Inclusive maximum residue length.

    Returns:
        Cleaned table with columns accession, sequence, superkingdom_id, and
        all_pfam_ids, sorted by accession.

    Raises:
        ValueError: If length bounds are invalid or required input columns are
            missing or duplicated.
    """
    if min_seq_len < 1 or min_seq_len > max_seq_len:
        raise ValueError(
            f"Invalid length bounds: min_seq_len={min_seq_len}, max_seq_len={max_seq_len}."
        )

    normalized = _normalize_input_columns(frame)
    num_rows = len(normalized)
    fragments = normalized["fragment"].tolist() if "fragment" in normalized else [None] * num_rows
    lineages = normalized["lineage"].tolist() if "lineage" in normalized else [None] * num_rows
    pfam_cells = (
        normalized["xref_pfam"].tolist() if "xref_pfam" in normalized else [None] * num_rows
    )

    best_by_seq: dict[str, tuple[str, int, tuple[str, ...]]] = {}
    for raw_acc, raw_seq, raw_frag, raw_lin, raw_pfam in zip(
        normalized["accession"].tolist(),
        normalized["sequence"].tolist(),
        fragments,
        lineages,
        pfam_cells,
        strict=True,
    ):
        parsed = _parse_clean_row(
            raw_acc,
            raw_seq,
            raw_frag,
            raw_lin,
            raw_pfam,
            min_seq_len=min_seq_len,
            max_seq_len=max_seq_len,
        )
        if parsed is None:
            continue
        accession, seq, superkingdom_id, pfam_ids = parsed
        existing = best_by_seq.get(seq)
        if existing is None or (-len(pfam_ids), accession) < (-len(existing[2]), existing[0]):
            best_by_seq[seq] = (accession, superkingdom_id, pfam_ids)

    rows = [
        {
            "accession": acc,
            "sequence": seq,
            "superkingdom_id": sk_id,
            "all_pfam_ids": list(pfams),
        }
        for seq, (acc, sk_id, pfams) in best_by_seq.items()
    ]
    rows.sort(key=lambda row: str(row["accession"]))
    if not rows:
        return pd.DataFrame(columns=list(_CLEANED_COLUMNS))
    return pd.DataFrame(rows)


def write_fasta(
    accessions: Sequence[str],
    sequences: Sequence[str],
    output_path: pathlib.Path,
) -> pathlib.Path:
    """Writes protein sequences to a FASTA file.

    Args:
        accessions: Sequence accessions used as FASTA record headers.
        sequences: Amino acid sequences aligned one-to-one with accessions.
        output_path: Destination FASTA file path.

    Returns:
        Path to the written FASTA file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for accession, seq in zip(accessions, sequences, strict=True):
            handle.write(f">{accession}\n{seq}\n")
    return output_path
