"""Streaming Pfam-A HMM metadata parsing and bounded top-K FASTA selection."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
import dataclasses
import gzip
import heapq
import logging
import math
import pathlib
from typing import Final
import zlib

import immutabledict
import numpy as np

from tinyprot.data import prepare_common, properties, vocab

PFAM_RELEASE: Final = "39.0"
PFAM_HMM_DAT_URL: Final = (
    f"https://ftp.ebi.ac.uk/pub/databases/Pfam/releases/Pfam{PFAM_RELEASE}/Pfam-A.hmm.dat.gz"
)
PFAM_FASTA_URL: Final = (
    f"https://ftp.ebi.ac.uk/pub/databases/Pfam/releases/Pfam{PFAM_RELEASE}/Pfam-A.fasta.gz"
)

EXCLUDED_FAMILY_TERMS: Final = (
    "transmembrane",
    "membrane",
    "channel",
    "porin",
    "permease",
    "transporter",
    "rhodopsin",
    "gpcr",
    "7tm",
    "coiled-coil",
    "coiled coil",
    "collagen",
    "disordered",
    "unstructured",
    "low-complexity",
    "low complexity",
    "repeat",
    "tail fiber",
    "tail_fiber",
    "capsid",
    "spike",
    "envelope",
    "flagell",
    "pilus",
    "pilin",
    "fimbri",
)

_GZIP_MAGIC: Final = b"\x1f\x8b"
_HTTP_CHUNK_BYTES: Final = 131_072
_CANONICAL_AA_SET: Final = frozenset(vocab.AMINO_ACIDS)
_ASCII_TABLE_SIZE: Final = 128

logger = logging.getLogger(__name__)


def _build_kd_ascii_lut() -> np.ndarray:
    lut = np.full(_ASCII_TABLE_SIZE, np.nan, dtype=np.float64)
    for aa, hydropathy in properties.KYTE_DOOLITTLE.items():
        lut[ord(aa)] = hydropathy
    lut.flags.writeable = False
    return lut


_KD_ASCII_LUT: Final = _build_kd_ascii_lut()


@dataclasses.dataclass(frozen=True, slots=True)
class PfamFamilyInfo:
    """Metadata for an eligible globular Pfam-A Domain family."""

    accession: str
    identifier: str
    description: str
    entry_type: str
    model_length: int


@dataclasses.dataclass(frozen=True, slots=True)
class SelectedFamily:
    """Bounded deterministic sequence sample and total count for one family."""

    pfam_acc: str
    total_valid_count: int
    records: tuple[tuple[str, str], ...]


@dataclasses.dataclass(slots=True)
class _FamilyAccumulator:
    pfam_acc: str
    total_valid_count: int = 0
    heap: list[tuple[int, str]] = dataclasses.field(default_factory=list)
    in_heap_acc: dict[str, str] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True, slots=True)
class _ReverseStr:
    value: str

    def __lt__(self, other: object) -> bool:
        return self.value > other.value if isinstance(other, _ReverseStr) else NotImplemented


hash_key = prepare_common.hash_key


def _iter_gzip_bytes(chunks: Iterable[bytes]) -> Iterator[bytes]:
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    fed_bytes = False
    for chunk in chunks:
        data = chunk
        while data:
            fed_bytes = True
            if out := decomp.decompress(data):
                yield out
            if decomp.eof:
                data = decomp.unused_data
                decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
                fed_bytes = False
            else:
                break
    if fed_bytes and not decomp.eof:
        raise EOFError("Truncated gzip stream: ended before end-of-stream marker.")
    if flushed := decomp.flush():
        yield flushed


def iter_decompressed_lines(chunks: Iterable[bytes]) -> Iterator[str]:
    """Streams UTF-8 lines from raw or gzip-compressed byte chunks."""
    chunk_iter = iter(chunks)
    prefix = b""
    for chunk in chunk_iter:
        if chunk:
            prefix += chunk
            if len(prefix) >= len(_GZIP_MAGIC):
                break
    if not prefix:
        return

    def _raw_stream() -> Iterator[bytes]:
        yield prefix
        yield from chunk_iter

    byte_stream = (
        _iter_gzip_bytes(_raw_stream()) if prefix.startswith(_GZIP_MAGIC) else _raw_stream()
    )
    tail = b""
    for block in byte_stream:
        parts = (tail + block).split(b"\n")
        tail = parts.pop()
        for part in parts:
            yield part.removesuffix(b"\r").decode("utf-8", errors="replace")
    if tail:
        yield tail.removesuffix(b"\r").decode("utf-8", errors="replace")


def iter_text_source(
    local_path: pathlib.Path | None,
    url: str,
    *,
    timeout_s: float,
) -> Iterator[str]:
    """Streams lines from a local plain/gzip file or an HTTP(S) URL."""
    if local_path is not None:
        with local_path.open("rb") as raw_handle:
            is_gz = raw_handle.read(len(_GZIP_MAGIC)) == _GZIP_MAGIC
        if is_gz:
            with gzip.open(local_path, "rt", encoding="utf-8", errors="replace") as gz_handle:
                yield from gz_handle
        else:
            with local_path.open("r", encoding="utf-8", errors="replace") as text_handle:
                yield from text_handle
        return

    # Lazy import keeps the module importable without the optional data extra.
    import httpx  # noqa: PLC0415

    timeout = httpx.Timeout(connect=30.0, read=timeout_s, write=30.0, pool=30.0)
    # Binding outbound client sockets to 0.0.0.0 forces IPv4 and avoids EBI IPv6 stalls.
    transport = httpx.HTTPTransport(local_address="0.0.0.0", retries=3)  # noqa: S104
    with (
        httpx.Client(transport=transport, follow_redirects=True, timeout=timeout) as client,
        client.stream("GET", url) as resp,
    ):
        resp.raise_for_status()
        yield from iter_decompressed_lines(resp.iter_bytes(chunk_size=_HTTP_CHUNK_BYTES))


def _build_family_info(
    fields: Mapping[str, str],
    *,
    min_model_len: int,
    max_model_len: int,
) -> PfamFamilyInfo | None:
    acc = fields.get("AC", "").strip().split(".", 1)[0].strip()
    entry_type = fields.get("TP", "").strip()
    ml_raw = fields.get("ML", "").strip()
    if not acc or entry_type != "Domain" or not ml_raw:
        return None
    try:
        model_len = int(ml_raw)
    except ValueError:
        return None
    if not (min_model_len <= model_len <= max_model_len):
        return None
    identifier = fields.get("ID", "").strip()
    description = fields.get("DE", "").strip()
    haystack = f"{identifier} {description}".lower()
    if any(term in haystack for term in EXCLUDED_FAMILY_TERMS):
        return None
    return PfamFamilyInfo(
        accession=acc,
        identifier=identifier,
        description=description,
        entry_type=entry_type,
        model_length=model_len,
    )


def parse_pfam_hmm_dat(
    lines: Iterable[str],
    *,
    min_model_len: int,
    max_model_len: int,
) -> immutabledict.immutabledict[str, PfamFamilyInfo]:
    """Parses Pfam-A Stockholm metadata and returns eligible globular Domains."""
    if min_model_len < 1 or min_model_len > max_model_len:
        raise ValueError(f"Invalid model length bounds: {min_model_len}..{max_model_len}.")
    eligible: dict[str, PfamFamilyInfo] = {}
    fields: dict[str, str] = {}
    for raw_line in lines:
        line = raw_line.strip()
        if line == "//":
            info = _build_family_info(
                fields, min_model_len=min_model_len, max_model_len=max_model_len
            )
            if info is not None:
                eligible[info.accession] = info
            fields.clear()
        elif line.startswith("#=GF "):
            parts = line[5:].strip().split(None, 1)
            if len(parts) == 2:  # noqa: PLR2004
                fields[parts[0]] = parts[1].strip()
    if fields:
        info = _build_family_info(fields, min_model_len=min_model_len, max_model_len=max_model_len)
        if info is not None:
            eligible[info.accession] = info
    return immutabledict.immutabledict(eligible)


def parse_pfam_fasta_header(header_line: str) -> tuple[str, str] | None:
    """Extracts sequence accession and base Pfam accession from a FASTA header."""
    if not header_line.startswith(">"):
        return None
    tokens = header_line[1:].strip().split()
    if len(tokens) < 2:  # noqa: PLR2004
        return None
    for token in tokens[1:]:
        base = token.split(";", 1)[0].split(".", 1)[0]
        if base.startswith("PF") and len(base) > 2 and base[2:].isdigit():  # noqa: PLR2004
            return tokens[0], base
    return None


def iter_pfam_fasta_records(
    lines: Iterable[str],
    *,
    eligible_families: AbstractSet[str] | Mapping[str, PfamFamilyInfo] | None = None,
) -> Iterator[tuple[str, str, str]]:
    """Streams Pfam accession, sequence accession, and uppercase sequence tuples."""
    cur_pfam: str | None = None
    cur_acc: str | None = None
    seq_parts: list[str] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_pfam is not None and cur_acc is not None and seq_parts:
                yield cur_pfam, cur_acc, "".join(seq_parts).upper()
            parsed = parse_pfam_fasta_header(line)
            if parsed is not None and (eligible_families is None or parsed[1] in eligible_families):
                cur_acc, cur_pfam = parsed
            else:
                cur_acc, cur_pfam = None, None
            seq_parts = []
        elif cur_acc is not None:
            seq_parts.append(line)
    if cur_pfam is not None and cur_acc is not None and seq_parts:
        yield cur_pfam, cur_acc, "".join(seq_parts).upper()


def _update_family_reservoir(
    state: _FamilyAccumulator,
    acc: str,
    seq: str,
    *,
    max_per_family: int,
    seed: int,
) -> None:
    state.total_valid_count += 1
    prepare_common.update_minhash_reservoir(
        state.heap,
        state.in_heap_acc,
        neg_key=-prepare_common.hash_key(seed, seq),
        acc=acc,
        seq=seq,
        capacity=max_per_family,
    )


def _finalize_family_block(
    active: _FamilyAccumulator,
    top_heap: list[tuple[int, _ReverseStr, str]],
    in_top: dict[str, _FamilyAccumulator],
    num_families: int,
) -> None:
    if active.total_valid_count == 0 or not active.heap:
        return
    entry = (active.total_valid_count, _ReverseStr(active.pfam_acc), active.pfam_acc)
    if len(top_heap) < num_families:
        heapq.heappush(top_heap, entry)
        in_top[active.pfam_acc] = active
    elif entry > top_heap[0]:
        _, _, evicted_pfam = heapq.heapreplace(top_heap, entry)
        del in_top[evicted_pfam]
        in_top[active.pfam_acc] = active


def select_top_pfam_families(
    records: Iterable[tuple[str, str, str]],
    *,
    num_families: int,
    max_per_family: int,
    min_seq_len: int,
    max_seq_len: int,
    seed: int,
) -> tuple[SelectedFamily, ...]:
    """Selects top Pfam families in a single streaming pass with bounded memory."""
    if num_families < 1 or max_per_family < 1 or min_seq_len < 1 or min_seq_len > max_seq_len:
        raise ValueError("Invalid family selection bounds or quotas.")

    top_heap: list[tuple[int, _ReverseStr, str]] = []
    in_top: dict[str, _FamilyAccumulator] = {}
    finalized: set[str] = set()
    active: _FamilyAccumulator | None = None

    for pfam_acc, raw_acc, raw_seq in records:
        if active is None or active.pfam_acc != pfam_acc:
            if active is not None:
                _finalize_family_block(active, top_heap, in_top, num_families)
                finalized.add(active.pfam_acc)
            if pfam_acc in finalized:
                logger.warning("Non-contiguous Pfam family block encountered for %s.", pfam_acc)
                if pfam_acc in in_top:
                    active = in_top.pop(pfam_acc)
                    top_heap[:] = [item for item in top_heap if item[2] != pfam_acc]
                    heapq.heapify(top_heap)
                else:
                    active = _FamilyAccumulator(pfam_acc=pfam_acc)
            else:
                active = _FamilyAccumulator(pfam_acc=pfam_acc)

        acc = raw_acc.strip()
        seq = raw_seq.strip().upper()
        if acc and min_seq_len <= len(seq) <= max_seq_len and set(seq).issubset(_CANONICAL_AA_SET):
            _update_family_reservoir(active, acc, seq, max_per_family=max_per_family, seed=seed)

    if active is not None:
        _finalize_family_block(active, top_heap, in_top, num_families)

    ranked = sorted(in_top.values(), key=lambda state: (-state.total_valid_count, state.pfam_acc))
    return tuple(
        SelectedFamily(
            pfam_acc=state.pfam_acc,
            total_valid_count=state.total_valid_count,
            records=prepare_common.sorted_minhash_records(state.heap, state.in_heap_acc),
        )
        for state in ranked
    )


def dedupe_families_globally(families: Sequence[SelectedFamily]) -> tuple[SelectedFamily, ...]:
    """Removes exact duplicate sequences across families in deterministic order."""
    seen: set[str] = set()
    deduped: list[SelectedFamily] = []
    for family in families:
        kept: list[tuple[str, str]] = []
        for acc, seq in family.records:
            if seq not in seen:
                seen.add(seq)
                kept.append((acc, seq))
        if kept:
            deduped.append(
                SelectedFamily(
                    pfam_acc=family.pfam_acc,
                    total_valid_count=family.total_valid_count,
                    records=tuple(kept),
                )
            )
    return tuple(deduped)


def max_kd19_window(seq: str, *, window: int = 19) -> float:
    """Computes the maximum sliding-window Kyte-Doolittle hydropathy.

    Uses the full-sequence mean when the sequence length is at most window.
    Raises ValueError if window < 1, seq is empty, or seq is non-canonical.
    """
    if window < 1 or not seq:
        raise ValueError(f"Expected window >= 1 and non-empty sequence, got window={window}.")
    try:
        codes = np.frombuffer(seq.encode("ascii").upper(), dtype=np.uint8)
    except UnicodeEncodeError as exc:
        raise ValueError("Sequence contains non-canonical amino acids.") from exc
    kd = _KD_ASCII_LUT[codes]
    if np.isnan(kd).any():
        raise ValueError("Sequence contains non-canonical amino acids.")
    if kd.size <= window:
        return float(kd.mean())
    cumsum = np.empty(kd.size + 1, dtype=np.float64)
    cumsum[0] = 0.0
    np.cumsum(kd, out=cumsum[1:])
    return float((cumsum[window:] - cumsum[:-window]).max() / window)


def filter_tm_families(
    families: Sequence[SelectedFamily],
    *,
    num_families: int,
    tm_window: int = 19,
    tm_kd_threshold: float = 1.6,
    max_tm_family_frac: float = 0.25,
) -> tuple[tuple[SelectedFamily, ...], tuple[SelectedFamily, ...]]:
    """Filters transmembrane-helix families via Kyte-Doolittle windows.

    Rejects candidate families whose fraction of sequences with max hydropathy
    window meeting tm_kd_threshold exceeds max_tm_family_frac, stopping once
    num_families passing soluble families are collected. Returns (kept, rejected).
    """
    if (
        num_families < 1
        or tm_window < 1
        or not math.isfinite(tm_kd_threshold)
        or not math.isfinite(max_tm_family_frac)
        or not (0.0 <= max_tm_family_frac <= 1.0)
    ):
        raise ValueError(
            f"Invalid TM filter parameters: num_families={num_families}, "
            f"tm_window={tm_window}, tm_kd_threshold={tm_kd_threshold}, "
            f"max_tm_family_frac={max_tm_family_frac}."
        )

    kept: list[SelectedFamily] = []
    rejected: list[SelectedFamily] = []
    for family in families:
        if not family.records:
            continue
        tm_hits = sum(
            max_kd19_window(seq, window=tm_window) >= tm_kd_threshold for _, seq in family.records
        )
        tm_frac = tm_hits / len(family.records)
        if tm_frac > max_tm_family_frac:
            logger.info(
                "Rejected %s by TM-helix screen: %.1f%% (%d/%d) >= %.2f.",
                family.pfam_acc,
                100.0 * tm_frac,
                tm_hits,
                len(family.records),
                tm_kd_threshold,
            )
            rejected.append(family)
        else:
            kept.append(family)
            if len(kept) == num_families:
                break
    return tuple(kept), tuple(rejected)
