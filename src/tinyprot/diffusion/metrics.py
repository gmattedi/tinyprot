"""Pure-Python / NumPy / SciPy sequence-level evaluation metrics."""

import collections
from collections.abc import Mapping, Sequence
import itertools
import math
from typing import Final

import immutabledict
import numpy as np
from scipy import sparse, stats

from tinyprot.data import properties, vocab

FIDELITY_PROPERTY_NAMES: Final = properties.CONT_PROPERTY_NAMES[1:]
_NUM_FIDELITY_PROPERTIES: Final = len(FIDELITY_PROPERTY_NAMES)
_ASCII_LUT_SIZE: Final = 128
_MIN_HOMOPOLYMER_RUN: Final = 2
_MIN_CORRELATION_SAMPLES: Final = 2
_MATRIX_NDIM: Final = 2
_VARIANCE_EPS: Final = 1e-12


def _build_aa_lut() -> np.ndarray:
    lut = np.full(_ASCII_LUT_SIZE, -1, dtype=np.int16)
    for aa, idx in vocab.AA_TO_ID.items():
        lut[ord(aa)] = idx
    lut.setflags(write=False)
    return lut


_AA_ASCII_LUT: Final = _build_aa_lut()


def _encode_ascii_aa(seq: str) -> np.ndarray:
    if not seq:
        return np.empty(0, dtype=np.int16)
    return _AA_ASCII_LUT[np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)]


def _normalize_counts(counts: np.ndarray) -> np.ndarray:
    total = int(counts.sum())
    if total == 0:
        return np.zeros(counts.shape, dtype=np.float64)
    return counts.astype(np.float64) / float(total)


def aa_frequencies_1mer(seqs: Sequence[str]) -> np.ndarray:
    """Computes normalized 20-amino-acid frequencies across sequences.

    Args:
        seqs: Protein sequences to tabulate.

    Returns:
        Normalized 20-element amino-acid frequency vector, or all zeros when no
        canonical residues are present.
    """
    counts = np.zeros(vocab.NUM_AA, dtype=np.int64)
    for seq in seqs:
        ids = _encode_ascii_aa(seq)
        valid = ids[ids >= 0]
        if valid.size:
            counts += np.bincount(valid, minlength=vocab.NUM_AA)
    return _normalize_counts(counts)


def aa_frequencies_2mer(seqs: Sequence[str]) -> np.ndarray:
    """Computes normalized dipeptide frequencies within sequence boundaries.

    Args:
        seqs: Protein sequences to tabulate.

    Returns:
        Normalized 400-element dipeptide frequency vector flattened in row-major
        order, or all zeros when no valid residue pairs are present.
    """
    num_pairs = vocab.NUM_AA * vocab.NUM_AA
    counts = np.zeros(num_pairs, dtype=np.int64)
    for seq in seqs:
        ids = _encode_ascii_aa(seq)
        left, right = ids[:-1], ids[1:]
        valid = (left >= 0) & (right >= 0)
        if np.any(valid):
            pair_ids = left[valid].astype(np.int64) * vocab.NUM_AA + right[valid]
            counts += np.bincount(pair_ids, minlength=num_pairs)
    return _normalize_counts(counts)


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Computes base-2 Jensen-Shannon divergence in bits within [0, 1].

    Args:
        p: First non-negative 1D discrete distribution.
        q: Second non-negative 1D discrete distribution of the same shape.

    Returns:
        Symmetric base-2 Jensen-Shannon divergence in bits.

    Raises:
        ValueError: If shapes differ or values are negative or non-finite.
    """
    p_arr, q_arr = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Distribution shapes must match, got {p_arr.shape} vs {q_arr.shape}.")
    if not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(q_arr))):
        raise ValueError("Distributions must contain only finite values.")
    if np.any(p_arr < 0.0) or np.any(q_arr < 0.0):
        raise ValueError("Distributions must be non-negative.")

    p_sum, q_sum = float(p_arr.sum()), float(q_arr.sum())
    if p_sum == 0.0 and q_sum == 0.0:
        return 0.0
    if p_sum == 0.0 or q_sum == 0.0:
        return 1.0

    p_norm, q_norm = p_arr / p_sum, q_arr / q_sum
    midpoint = 0.5 * (p_norm + q_norm)
    p_pos, q_pos = p_norm > 0.0, q_norm > 0.0
    kl_p = float(np.sum(p_norm[p_pos] * np.log2(p_norm[p_pos] / midpoint[p_pos])))
    kl_q = float(np.sum(q_norm[q_pos] * np.log2(q_norm[q_pos] / midpoint[q_pos])))
    return max(0.0, 0.5 * (kl_p + kl_q))


def initiator_met_rate(seqs: Sequence[str]) -> float:
    """Computes the fraction of non-empty sequences starting with methionine.

    Args:
        seqs: Protein sequences to evaluate.

    Returns:
        Fraction of non-empty sequences beginning with M, or 0.0 if all
        sequences are empty.
    """
    non_empty = [seq for seq in seqs if seq]
    return sum(seq[0] == "M" for seq in non_empty) / float(len(non_empty)) if non_empty else 0.0


def homopolymer_rate(seqs: Sequence[str], min_run: int = 4) -> float:
    """Computes the fraction of residues in identical-residue homopolymer runs.

    Args:
        seqs: Protein sequences to evaluate.
        min_run: Minimum contiguous identical-residue run length counted as a
            homopolymer.

    Returns:
        Fraction of total residues belonging to qualifying homopolymer runs, or
        0.0 when no residues are present.

    Raises:
        ValueError: If the minimum run length is less than 2.
    """
    if min_run < _MIN_HOMOPOLYMER_RUN:
        raise ValueError(f"min_run must be >= {_MIN_HOMOPOLYMER_RUN}, got {min_run}.")

    total_residues = homopolymer_residues = 0
    for seq in seqs:
        total_residues += len(seq)
        for _, group in itertools.groupby(seq):
            run_len = sum(1 for _ in group)
            if run_len >= min_run:
                homopolymer_residues += run_len
    return homopolymer_residues / float(total_residues) if total_residues > 0 else 0.0


def _window_entropy_bits(seq: str) -> float:
    """Computes base-2 Shannon entropy of characters in a non-empty string."""
    n = float(len(seq))
    return 0.0 - sum(
        (count / n) * math.log2(count / n) for count in collections.Counter(seq).values()
    )


def _count_low_complexity_windows(
    seq: str,
    window: int,
    entropy_threshold: float,
    c_log2_c: Sequence[float],
    log2_w: float,
) -> tuple[int, int]:
    """Counts low-complexity and total sliding windows for a single sequence.

    Args:
        seq: Protein sequence to scan.
        window: Sliding window length in residues.
        entropy_threshold: Base-2 Shannon entropy cutoff in bits below which a
            window is classified as low complexity.
        c_log2_c: Precomputed table of c * log2(c) for counts from 0 through
            the window length.
        log2_w: Precomputed base-2 logarithm of the window length.

    Returns:
        Count of low-complexity windows and total evaluated windows for the
        sequence.
    """
    n = len(seq)
    if n == 0:
        return 0, 0
    if n < window:
        return int(_window_entropy_bits(seq) < entropy_threshold), 1

    inv_w = 1.0 / float(window)
    counts = collections.Counter(seq[:window])

    def _is_low() -> bool:
        # Recompute directly from active counts to avoid cumulative float drift.
        return log2_w - sum(c_log2_c[c] for c in counts.values()) * inv_w < entropy_threshold

    low_windows = int(_is_low())
    for idx in range(window, n):
        leaving, entering = seq[idx - window], seq[idx]
        if leaving != entering:
            counts[leaving] -= 1
            if counts[leaving] == 0:
                del counts[leaving]
            counts[entering] += 1
        low_windows += int(_is_low())
    return low_windows, n - window + 1


def low_complexity_rate(
    seqs: Sequence[str],
    window: int = 12,
    entropy_threshold: float = 2.0,
) -> float:
    """Computes the fraction of sliding windows below the entropy threshold.

    Non-empty sequences shorter than the window size are evaluated as a single
    window.

    Args:
        seqs: Protein sequences to evaluate.
        window: Sliding window length in residues.
        entropy_threshold: Base-2 Shannon entropy cutoff in bits below which a
            window is classified as low complexity.

    Returns:
        Fraction of evaluated windows falling below the entropy threshold, or
        0.0 when all sequences are empty.

    Raises:
        ValueError: If the window size is less than 1.
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}.")

    c_log2_c = [0.0] + [c * math.log2(c) for c in range(1, window + 1)]
    log2_w = math.log2(window)

    total_windows = low_windows = 0
    for seq in seqs:
        seq_low, seq_total = _count_low_complexity_windows(
            seq, window, entropy_threshold, c_log2_c, log2_w
        )
        low_windows += seq_low
        total_windows += seq_total
    return low_windows / float(total_windows) if total_windows > 0 else 0.0


def _compute_property_matrix(seqs: Sequence[str]) -> np.ndarray:
    """Computes a matrix of raw continuous physicochemical properties."""
    if not seqs:
        return np.empty((0, properties.NUM_CONT_PROPERTIES), dtype=np.float64)
    return np.stack([properties.compute_properties(seq).astype(np.float64) for seq in seqs], axis=0)


def _extract_fidelity_columns(arr: np.ndarray, name: str, expected_rows: int) -> np.ndarray:
    """Validates shape and extracts the five property-fidelity columns."""
    if arr.ndim != _MATRIX_NDIM:
        raise ValueError(f"{name} must be 2D, got shape {arr.shape}.")
    if arr.shape[0] != expected_rows:
        raise ValueError(
            f"{name} row count ({arr.shape[0]}) must match len(generated_seqs) ({expected_rows})."
        )
    if arr.shape[1] == properties.NUM_CONT_PROPERTIES:
        return arr[:, 1:]
    if arr.shape[1] == _NUM_FIDELITY_PROPERTIES:
        return arr
    raise ValueError(
        f"{name} must have {properties.NUM_CONT_PROPERTIES} or "
        f"{_NUM_FIDELITY_PROPERTIES} columns, got {arr.shape[1]}."
    )


def _regression_metrics_1d(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Computes R-squared, Pearson r, and MAE for a continuous property."""
    n = int(y_true.size)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mae = float(np.mean(np.abs(y_pred - y_true)))
    true_centered = y_true - np.mean(y_true)
    ss_tot = float(np.sum(true_centered**2))
    if n < _MIN_CORRELATION_SAMPLES or ss_tot <= _VARIANCE_EPS:
        return float("nan"), float("nan"), mae
    r2 = 1.0 - float(np.sum((y_pred - y_true) ** 2)) / ss_tot
    pred_centered = y_pred - np.mean(y_pred)
    denom = float(np.sqrt(np.sum(pred_centered**2) * ss_tot))
    pearson = (
        float(np.sum(pred_centered * true_centered) / denom)
        if denom > _VARIANCE_EPS
        else float("nan")
    )
    return r2, pearson, mae


def property_fidelity_metrics(
    target_props: np.ndarray,
    generated_seqs: Sequence[str],
    *,
    mask: np.ndarray | None = None,
) -> Mapping[str, float]:
    """Evaluates conditioning fidelity across non-length properties in raw units.

    Args:
        target_props: Target property matrix with five fidelity columns or all
            six continuous property columns.
        generated_seqs: Generated canonical protein sequences.
        mask: Optional boolean observation mask matching the target property
            shape.

    Returns:
        Immutable mapping with per-property r2, pearson, and mae scores keyed
        by metric and property name (for example, r2_gravy), plus r2_mean.

    Raises:
        ValueError: If array shapes do not match the sequence count or expected
            property column count.
    """
    n_seqs = len(generated_seqs)
    target_arr = _extract_fidelity_columns(
        np.asarray(target_props, dtype=np.float64), "target_props", n_seqs
    )
    mask_arr = (
        _extract_fidelity_columns(np.asarray(mask, dtype=bool), "mask", n_seqs)
        if mask is not None
        else np.ones_like(target_arr, dtype=bool)
    )
    pred_arr = _compute_property_matrix(generated_seqs)[:, 1:]

    results: dict[str, float] = {}
    for col_idx, prop_name in enumerate(FIDELITY_PROPERTY_NAMES):
        valid = mask_arr[:, col_idx]
        r2, pearson, mae = _regression_metrics_1d(
            target_arr[valid, col_idx], pred_arr[valid, col_idx]
        )
        results.update(
            {f"r2_{prop_name}": r2, f"pearson_{prop_name}": pearson, f"mae_{prop_name}": mae}
        )
    r2_values = [
        results[f"r2_{name}"]
        for name in FIDELITY_PROPERTY_NAMES
        if math.isfinite(results[f"r2_{name}"])
    ]
    results["r2_mean"] = float(np.mean(r2_values)) if r2_values else float("nan")
    return immutabledict.immutabledict(results)


def property_wasserstein_metrics(
    generated_seqs: Sequence[str],
    reference_seqs: Sequence[str],
) -> Mapping[str, float]:
    """Computes 1D Wasserstein distances across the fidelity properties.

    Args:
        generated_seqs: Generated canonical protein sequences.
        reference_seqs: Reference canonical protein sequences.

    Returns:
        Mapping from w1-prefixed property names to 1D Wasserstein distances, or
        NaN for each property when either sequence collection is empty.
    """
    if not generated_seqs or not reference_seqs:
        return immutabledict.immutabledict(
            {f"w1_{name}": float("nan") for name in FIDELITY_PROPERTY_NAMES}
        )

    gen_props = _compute_property_matrix(generated_seqs)[:, 1:]
    ref_props = _compute_property_matrix(reference_seqs)[:, 1:]
    return immutabledict.immutabledict(
        {
            f"w1_{name}": float(stats.wasserstein_distance(gen_props[:, idx], ref_props[:, idx]))
            for idx, name in enumerate(FIDELITY_PROPERTY_NAMES)
        }
    )


def distinct_kmer_ratio(seqs: Sequence[str], k: int = 3) -> float:
    """Computes mean per-sequence ratio of distinct k-mers to total k-mer slots.

    Invariant to pool size and bounded in [0, 1]: near 1.0 for natural proteins
    and near 0.0 for homopolymers or short-period repeats such as alternating
    two-residue sequences.

    Args:
        seqs: Protein sequences to evaluate.
        k: Substring length in residues.

    Returns:
        Mean distinct k-mer ratio across sequences, or 0.0 when no sequences are
        provided.

    Raises:
        ValueError: If k is less than 1.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    if not seqs:
        return 0.0
    ratios = [
        len({seq[i : i + k] for i in range(len(seq) - k + 1)}) / float(len(seq) - k + 1)
        if len(seq) >= k
        else 0.0
        for seq in seqs
    ]
    return float(np.mean(ratios))


def kmer_jaccard_diversity(seqs: Sequence[str], k: int = 3) -> Mapping[str, float]:
    """Computes uniqueness, pairwise k-mer Jaccard distance, and distinct ratio.

    Uses Jaccard distance (1 minus intersection over union) so higher values
    indicate greater diversity and the 5th percentile surfaces mode collapse or
    near-duplicate pairs. Also includes the distinct k-mer ratio as a
    frequency-aware guard against homopolymer and short-period repeat collapse
    that unweighted sets miss.

    Args:
        seqs: Protein sequences to evaluate.
        k: Substring length in residues.

    Returns:
        Mapping containing unique_frac, mean and 5th-percentile pairwise k-mer
        Jaccard distances, and the mean distinct k-mer ratio.

    Raises:
        ValueError: If k is less than 1.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")

    mean_key, p05_key = f"pw_{k}mer_jaccard_mean", f"pw_{k}mer_jaccard_p05"
    distinct_key = f"distinct_{k}mer_ratio"
    n = len(seqs)
    unique_frac = len(set(seqs)) / float(n) if n > 0 else 0.0
    if n <= 1:
        return immutabledict.immutabledict(
            {
                "unique_frac": unique_frac,
                mean_key: 0.0,
                p05_key: 0.0,
                distinct_key: distinct_kmer_ratio(seqs, k=k),
            }
        )

    kmer_to_col: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    distinct_ratios: list[float] = []
    for row_idx, seq in enumerate(seqs):
        if len(seq) >= k:
            total_kmers = len(seq) - k + 1
            kmers = {seq[i : i + k] for i in range(total_kmers)}
            distinct_ratios.append(len(kmers) / float(total_kmers))
        else:
            kmers = {seq} if seq else set()
            distinct_ratios.append(0.0)
        for kmer in kmers:
            rows.append(row_idx)
            cols.append(kmer_to_col.setdefault(kmer, len(kmer_to_col)))

    mat = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int32), (rows, cols)),
        shape=(n, max(len(kmer_to_col), 1)),
        dtype=np.int32,
    )
    inter = (mat @ mat.T).toarray()
    sizes = np.asarray(mat.sum(axis=1), dtype=np.int32).ravel()
    union = sizes[:, None] + sizes[None, :] - inter

    iu, ju = np.triu_indices(n, k=1)
    union_pairs = union[iu, ju]
    distances = 1.0 - np.where(union_pairs > 0, inter[iu, ju] / np.maximum(union_pairs, 1), 1.0)
    return immutabledict.immutabledict(
        {
            "unique_frac": unique_frac,
            mean_key: float(np.mean(distances)),
            p05_key: float(np.percentile(distances, 5)),
            distinct_key: float(np.mean(distinct_ratios)),
        }
    )


def positional_entropy(seqs: Sequence[str], active_indices: Sequence[int]) -> float:
    """Computes mean base-2 Shannon entropy across active sequence positions.

    Args:
        seqs: Equal-or-greater-length protein sequences to evaluate.
        active_indices: Zero-based residue positions to include in the entropy
            average.

    Returns:
        Mean base-2 Shannon entropy in bits across active positions, or 0.0 when
        sequences or active indices are empty.

    Raises:
        ValueError: If any active index is out of bounds for the shortest
            sequence.
    """
    if not seqs or not active_indices:
        return 0.0

    min_len = min(len(seq) for seq in seqs)
    entropies: list[float] = []
    for idx in active_indices:
        if idx < 0 or idx >= min_len:
            raise ValueError(
                f"Active index {idx} out of range for shortest sequence length {min_len}."
            )
        entropies.append(_window_entropy_bits("".join(seq[idx] for seq in seqs)))
    return float(np.mean(entropies))


def junction_2mer_jsd(
    completed_seqs: Sequence[str],
    reference_seqs: Sequence[str],
    splice_positions: Sequence[int] | Sequence[Sequence[int]],
) -> float:
    """Computes dipeptide JSD across residue pairs straddling splice seams.

    Accepts shared or per-sequence splice positions; boundary indices outside
    the interior of a sequence are ignored.

    Args:
        completed_seqs: Completed protein sequences containing edited regions.
        reference_seqs: Reference protein sequences providing the background
            dipeptide distribution.
        splice_positions: Zero-based seam indices shared across all sequences or
            provided individually per sequence.

    Returns:
        Base-2 Jensen-Shannon divergence in bits between seam dipeptides and
        reference dipeptides, or 0.0 when no interior seams exist.

    Raises:
        ValueError: If per-sequence splice positions do not match the sequence
            count.
    """
    if not completed_seqs:
        return 0.0

    per_seq_positions: Sequence[Sequence[int]]
    if splice_positions and isinstance(splice_positions[0], Sequence):
        if len(splice_positions) != len(completed_seqs):
            raise ValueError(
                f"Per-sequence splice_positions length ({len(splice_positions)}) must "
                f"match len(completed_seqs) ({len(completed_seqs)})."
            )
        per_seq_positions = splice_positions  # ty: ignore[invalid-assignment]
    else:
        shared: Sequence[int] = splice_positions  # ty: ignore[invalid-assignment]
        per_seq_positions = [shared] * len(completed_seqs)

    junction_dipeptides: list[str] = []
    for seq, positions in zip(completed_seqs, per_seq_positions, strict=True):
        seq_len = len(seq)
        junction_dipeptides.extend(seq[pos - 1 : pos + 1] for pos in positions if 0 < pos < seq_len)
    if not junction_dipeptides:
        return 0.0
    return jensen_shannon_divergence(
        aa_frequencies_2mer(junction_dipeptides), aa_frequencies_2mer(reference_seqs)
    )


def summarize_generation_metrics(
    generated_seqs: Sequence[str],
    reference_seqs: Sequence[str],
    target_props: np.ndarray | None = None,
    target_mask: np.ndarray | None = None,
) -> Mapping[str, float]:
    """Computes Tier 2 health, diversity, and optional fidelity metrics.

    Args:
        generated_seqs: Generated canonical protein sequences.
        reference_seqs: Reference canonical protein sequences for distribution
            comparisons.
        target_props: Optional target property matrix in raw units for
            conditioning fidelity evaluation.
        target_mask: Optional observation mask matching target_props.

    Returns:
        Mapping combining amino-acid and dipeptide JSDs, sequence-health rates,
        property Wasserstein distances, 3-mer diversity metrics, and optional
        property fidelity metrics.
    """
    summary: dict[str, float] = {
        "aa_jsd_1mer": jensen_shannon_divergence(
            aa_frequencies_1mer(generated_seqs), aa_frequencies_1mer(reference_seqs)
        ),
        "aa_jsd_2mer": jensen_shannon_divergence(
            aa_frequencies_2mer(generated_seqs), aa_frequencies_2mer(reference_seqs)
        ),
        "init_M_rate": initiator_met_rate(generated_seqs),
        "homopolymer_rate": homopolymer_rate(generated_seqs),
        "low_complexity_rate": low_complexity_rate(generated_seqs),
        **property_wasserstein_metrics(generated_seqs, reference_seqs),
        **kmer_jaccard_diversity(generated_seqs, k=3),
    }
    if target_props is not None:
        summary.update(property_fidelity_metrics(target_props, generated_seqs, mask=target_mask))
    return immutabledict.immutabledict(summary)
