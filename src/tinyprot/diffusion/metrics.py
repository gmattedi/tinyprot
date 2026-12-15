"""Pure-Python / NumPy / SciPy sequence-level evaluation metrics."""

import collections
from collections.abc import Sequence
import math
from typing import Final

import numpy as np
from scipy import sparse, stats

from tinyprot.data import properties, vocab

FIDELITY_PROPERTY_NAMES: Final[tuple[str, ...]] = properties.CONT_PROPERTY_NAMES[1:]
_NUM_FIDELITY_PROPERTIES: Final[int] = len(FIDELITY_PROPERTY_NAMES)
_ASCII_LUT_SIZE: Final[int] = 128
_MIN_DIPEPTIDE_LEN: Final[int] = 2
_MIN_HOMOPOLYMER_RUN: Final[int] = 2
_MIN_CORRELATION_SAMPLES: Final[int] = 2
_MATRIX_NDIM: Final[int] = 2
_VARIANCE_EPS: Final[float] = 1e-12


def _build_aa_lut() -> np.ndarray:
    lut = np.full(_ASCII_LUT_SIZE, -1, dtype=np.int16)
    for aa, idx in vocab.AA_TO_ID.items():
        lut[ord(aa)] = idx
    return lut


_AA_ASCII_LUT: Final[np.ndarray] = _build_aa_lut()


def _encode_ascii_aa(seq: str) -> np.ndarray:
    """Encodes a sequence into canonical AA IDs ``0..19`` (``-1`` for non-canonical)."""
    if not seq:
        return np.empty(0, dtype=np.int16)
    raw = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    clipped = np.where(raw < _ASCII_LUT_SIZE, raw, np.uint8(0))
    ids = _AA_ASCII_LUT[clipped]
    return np.where(raw < _ASCII_LUT_SIZE, ids, np.int16(-1))


def aa_frequencies_1mer(seqs: Sequence[str]) -> np.ndarray:
    """Computes normalized canonical 20-AA frequencies across ``seqs``.

    Args:
        seqs: Collection of protein sequences.

    Returns:
        1D ``float64`` array of shape ``(20,)`` summing to ``1.0`` (or all zeros
        if no canonical residues are present).
    """
    counts = np.zeros(vocab.NUM_AA, dtype=np.int64)
    for seq in seqs:
        ids = _encode_ascii_aa(seq)
        valid = ids[ids >= 0]
        if valid.size:
            counts += np.bincount(valid, minlength=vocab.NUM_AA)
    total = int(counts.sum())
    if total == 0:
        return np.zeros(vocab.NUM_AA, dtype=np.float64)
    return counts.astype(np.float64) / float(total)


def aa_frequencies_2mer(seqs: Sequence[str]) -> np.ndarray:
    """Computes normalized canonical 400-dipeptide frequencies across ``seqs``.

    Adjacent pairs never cross sequence boundaries.

    Args:
        seqs: Collection of protein sequences.

    Returns:
        1D ``float64`` array of shape ``(400,)`` summing to ``1.0`` (or all zeros
        if no canonical dipeptides are present).
    """
    num_pairs = vocab.NUM_AA * vocab.NUM_AA
    counts = np.zeros(num_pairs, dtype=np.int64)
    for seq in seqs:
        if len(seq) < _MIN_DIPEPTIDE_LEN:
            continue
        ids = _encode_ascii_aa(seq)
        left = ids[:-1]
        right = ids[1:]
        valid = (left >= 0) & (right >= 0)
        if np.any(valid):
            pair_ids = left[valid].astype(np.int64) * vocab.NUM_AA + right[valid].astype(np.int64)
            counts += np.bincount(pair_ids, minlength=num_pairs)
    total = int(counts.sum())
    if total == 0:
        return np.zeros(num_pairs, dtype=np.float64)
    return counts.astype(np.float64) / float(total)


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Computes base-2 Jensen-Shannon divergence in bits (bounded in ``[0, 1]``).

    Inputs are normalized to sum to ``1.0`` when non-empty. Zero bins are handled
    cleanly using the convention ``0 * log2(0 / m) = 0``.

    Args:
        p: First non-negative 1D discrete distribution.
        q: Second non-negative 1D discrete distribution of the same shape.

    Returns:
        Base-2 Jensen-Shannon divergence ``0.5 * KL_2(p || m) + 0.5 * KL_2(q || m)``.

    Raises:
        ValueError: If shapes differ or either distribution contains negative or
            non-finite values.
    """
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape:
        raise ValueError(f"Distribution shapes must match, got {p_arr.shape} vs {q_arr.shape}.")
    if not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(q_arr))):
        raise ValueError("Distributions must contain only finite values.")
    if np.any(p_arr < 0.0) or np.any(q_arr < 0.0):
        raise ValueError("Distributions must be non-negative.")

    p_sum = float(p_arr.sum())
    q_sum = float(q_arr.sum())
    if p_sum == 0.0 and q_sum == 0.0:
        return 0.0
    if p_sum == 0.0 or q_sum == 0.0:
        return 1.0

    p_norm = p_arr / p_sum
    q_norm = q_arr / q_sum
    midpoint = 0.5 * (p_norm + q_norm)

    p_pos = p_norm > 0.0
    q_pos = q_norm > 0.0
    kl_p = float(np.sum(p_norm[p_pos] * np.log2(p_norm[p_pos] / midpoint[p_pos])))
    kl_q = float(np.sum(q_norm[q_pos] * np.log2(q_norm[q_pos] / midpoint[q_pos])))
    return max(0.0, 0.5 * (kl_p + kl_q))


def initiator_met_rate(seqs: Sequence[str]) -> float:
    """Computes the fraction of non-empty sequences starting with methionine ``'M'``."""
    non_empty = [seq for seq in seqs if seq]
    if not non_empty:
        return 0.0
    return sum(1 for seq in non_empty if seq[0] == "M") / float(len(non_empty))


def homopolymer_rate(seqs: Sequence[str], min_run: int = 4) -> float:
    """Computes the fraction of residues inside identical-AA runs of length ``>= min_run``.

    Args:
        seqs: Collection of protein sequences.
        min_run: Minimum contiguous run length counted as a homopolymer (``>= 2``).

    Returns:
        Fraction of total residues belonging to homopolymer runs.

    Raises:
        ValueError: If ``min_run < 2``.
    """
    if min_run < _MIN_HOMOPOLYMER_RUN:
        raise ValueError(f"min_run must be >= {_MIN_HOMOPOLYMER_RUN}, got {min_run}.")

    total_residues = 0
    homopolymer_residues = 0
    for seq in seqs:
        n = len(seq)
        if n == 0:
            continue
        total_residues += n
        run_len = 1
        prev = seq[0]
        for ch in seq[1:]:
            if ch == prev:
                run_len += 1
            else:
                if run_len >= min_run:
                    homopolymer_residues += run_len
                prev = ch
                run_len = 1
        if run_len >= min_run:
            homopolymer_residues += run_len

    if total_residues == 0:
        return 0.0
    return homopolymer_residues / float(total_residues)


def _window_entropy_bits(seq: str) -> float:
    """Computes base-2 Shannon entropy of characters in a non-empty string."""
    n = len(seq)
    counts = collections.Counter(seq)
    entropy = 0.0
    for count in counts.values():
        prob = count / float(n)
        entropy -= prob * math.log2(prob)
    return entropy


def _count_low_complexity_windows(
    seq: str,
    window: int,
    entropy_threshold: float,
    c_log2_c: Sequence[float],
    log2_w: float,
) -> tuple[int, int]:
    """Counts ``(low_windows, total_windows)`` for a single sequence."""
    n = len(seq)
    if n == 0:
        return 0, 0
    if n < window:
        return int(_window_entropy_bits(seq) < entropy_threshold), 1

    counts: dict[str, int] = {}
    sum_c_log_c = 0.0
    for ch in seq[:window]:
        old = counts.get(ch, 0)
        new = old + 1
        counts[ch] = new
        sum_c_log_c += c_log2_c[new] - c_log2_c[old]

    low_windows = int(log2_w - (sum_c_log_c / float(window)) < entropy_threshold)
    total_windows = 1

    for idx in range(window, n):
        leaving = seq[idx - window]
        entering = seq[idx]
        if leaving != entering:
            old_leave = counts[leaving]
            counts[leaving] = old_leave - 1
            sum_c_log_c += c_log2_c[old_leave - 1] - c_log2_c[old_leave]

            old_enter = counts.get(entering, 0)
            counts[entering] = old_enter + 1
            sum_c_log_c += c_log2_c[old_enter + 1] - c_log2_c[old_enter]

        total_windows += 1
        if log2_w - (sum_c_log_c / float(window)) < entropy_threshold:
            low_windows += 1

    return low_windows, total_windows


def low_complexity_rate(
    seqs: Sequence[str],
    window: int = 12,
    entropy_threshold: float = 2.0,
) -> float:
    """Computes the fraction of sliding windows with Shannon entropy below threshold.

    Non-empty sequences shorter than ``window`` are evaluated as a single window
    covering the full sequence.

    Args:
        seqs: Collection of protein sequences.
        window: Sliding window size in residues (``>= 1``).
        entropy_threshold: Base-2 Shannon entropy cutoff in bits.

    Returns:
        Fraction of evaluated windows with entropy strictly below ``entropy_threshold``.

    Raises:
        ValueError: If ``window < 1``.
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}.")

    c_log2_c = [0.0] + [c * math.log2(c) for c in range(1, window + 1)]
    log2_w = math.log2(window)

    total_windows = 0
    low_windows = 0
    for seq in seqs:
        seq_low, seq_total = _count_low_complexity_windows(
            seq, window, entropy_threshold, c_log2_c, log2_w
        )
        low_windows += seq_low
        total_windows += seq_total

    if total_windows == 0:
        return 0.0
    return low_windows / float(total_windows)


def _compute_property_matrix(seqs: Sequence[str]) -> np.ndarray:
    """Computes an ``(N, 6)`` matrix of raw continuous physicochemical properties."""
    if not seqs:
        return np.empty((0, properties.NUM_CONT_PROPERTIES), dtype=np.float64)
    rows = [properties.compute_properties(seq).astype(np.float64) for seq in seqs]
    return np.stack(rows, axis=0)


def _extract_fidelity_columns(arr: np.ndarray, name: str) -> np.ndarray:
    """Extracts the 5 sequence-computable property columns from ``(N, 6)`` or ``(N, 5)``."""
    if arr.ndim != _MATRIX_NDIM:
        raise ValueError(f"{name} must be 2D, got shape {arr.shape}.")
    if arr.shape[1] == properties.NUM_CONT_PROPERTIES:
        return arr[:, 1:]
    if arr.shape[1] == _NUM_FIDELITY_PROPERTIES:
        return arr
    raise ValueError(
        f"{name} must have {properties.NUM_CONT_PROPERTIES} or "
        f"{_NUM_FIDELITY_PROPERTIES} columns, got {arr.shape[1]}."
    )


def _regression_metrics_1d(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Computes ``(r2, pearson, mae)`` for a single continuous property vector."""
    n = int(y_true.size)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mae = float(np.mean(np.abs(y_pred - y_true)))
    ss_res = float(np.sum((y_pred - y_true) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if n < _MIN_CORRELATION_SAMPLES or ss_tot <= _VARIANCE_EPS:
        return float("nan"), float("nan"), mae
    r2 = 1.0 - (ss_res / ss_tot)
    pred_centered = y_pred - np.mean(y_pred)
    true_centered = y_true - np.mean(y_true)
    denom = float(np.sqrt(np.sum(pred_centered**2) * np.sum(true_centered**2)))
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
) -> dict[str, float]:
    """Evaluates conditioning fidelity across the 5 sequence-computable properties.

    Evaluates ``net_charge_per_res``, ``gravy``, ``isoelectric_point``,
    ``aromaticity``, and ``frac_charged`` (skipping ``log_length``, which is fixed
    by sampling length). ``target_props`` must be in raw physical units (not z-scored).

    Args:
        target_props: Target property array of shape ``(N, 6)`` (matching
            ``CONT_PROPERTY_NAMES``) or ``(N, 5)`` (matching ``FIDELITY_PROPERTY_NAMES``).
        generated_seqs: ``N`` generated canonical protein sequences.
        mask: Optional boolean mask of shape ``(N, 6)`` or ``(N, 5)`` marking
            conditioned properties to include in evaluation.

    Returns:
        Dictionary with ``r2_<prop>``, ``pearson_<prop>``, ``mae_<prop>``, and
        ``r2_mean`` (mean over finite per-property ``r2`` values).

    Raises:
        ValueError: If array shapes are incompatible with ``len(generated_seqs)``.
    """
    target_arr = _extract_fidelity_columns(
        np.asarray(target_props, dtype=np.float64), "target_props"
    )
    if target_arr.shape[0] != len(generated_seqs):
        raise ValueError(
            f"target_props row count ({target_arr.shape[0]}) must match "
            f"len(generated_seqs) ({len(generated_seqs)})."
        )

    if mask is not None:
        mask_arr = _extract_fidelity_columns(np.asarray(mask, dtype=bool), "mask")
        if mask_arr.shape[0] != len(generated_seqs):
            raise ValueError(
                f"mask row count ({mask_arr.shape[0]}) must match "
                f"len(generated_seqs) ({len(generated_seqs)})."
            )
    else:
        mask_arr = np.ones_like(target_arr, dtype=bool)

    pred_arr = _compute_property_matrix(generated_seqs)[:, 1:]

    results: dict[str, float] = {}
    r2_values: list[float] = []
    for col_idx, prop_name in enumerate(FIDELITY_PROPERTY_NAMES):
        valid = mask_arr[:, col_idx]
        r2, pearson, mae = _regression_metrics_1d(
            target_arr[valid, col_idx], pred_arr[valid, col_idx]
        )
        results[f"r2_{prop_name}"] = r2
        results[f"pearson_{prop_name}"] = pearson
        results[f"mae_{prop_name}"] = mae
        if math.isfinite(r2):
            r2_values.append(r2)

    results["r2_mean"] = float(np.mean(r2_values)) if r2_values else float("nan")
    return results


def property_wasserstein_metrics(
    generated_seqs: Sequence[str],
    reference_seqs: Sequence[str],
) -> dict[str, float]:
    """Computes 1D Wasserstein distances ``w1_<prop>`` against reference sequences.

    Evaluates the 5 sequence-computable physicochemical properties in
    ``FIDELITY_PROPERTY_NAMES``.

    Args:
        generated_seqs: Generated canonical protein sequences.
        reference_seqs: Reference canonical protein sequences (e.g., validation split).

    Returns:
        Dictionary mapping ``w1_<prop>`` to its 1D Wasserstein distance.
    """
    if not generated_seqs or not reference_seqs:
        return {f"w1_{name}": float("nan") for name in FIDELITY_PROPERTY_NAMES}

    gen_props = _compute_property_matrix(generated_seqs)[:, 1:]
    ref_props = _compute_property_matrix(reference_seqs)[:, 1:]
    return {
        f"w1_{name}": float(stats.wasserstein_distance(gen_props[:, idx], ref_props[:, idx]))
        for idx, name in enumerate(FIDELITY_PROPERTY_NAMES)
    }


def kmer_jaccard_diversity(seqs: Sequence[str], k: int = 3) -> dict[str, float]:
    """Computes sequence uniqueness and pairwise k-mer Jaccard distance diversity.

    Uses Jaccard *distance* ``1 - |A & B| / |A | B|`` so higher values indicate
    greater diversity and the 5th percentile (``p05``) surfaces mode collapse or
    near-duplicate pairs.

    Args:
        seqs: Collection of protein sequences.
        k: k-mer length (``>= 1``, defaults to ``3``).

    Returns:
        Dictionary containing ``unique_frac``, ``pw_{k}mer_jaccard_mean``, and
        ``pw_{k}mer_jaccard_p05``.

    Raises:
        ValueError: If ``k < 1``.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")

    mean_key = f"pw_{k}mer_jaccard_mean"
    p05_key = f"pw_{k}mer_jaccard_p05"
    n = len(seqs)
    if n == 0:
        return {"unique_frac": 0.0, mean_key: 0.0, p05_key: 0.0}

    unique_frac = len(set(seqs)) / float(n)
    if n == 1:
        return {"unique_frac": unique_frac, mean_key: 0.0, p05_key: 0.0}

    kmer_to_col: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    for row_idx, seq in enumerate(seqs):
        if len(seq) >= k:
            kmers = {seq[i : i + k] for i in range(len(seq) - k + 1)}
        elif seq:
            kmers = {seq}
        else:
            kmers = set()
        for kmer in kmers:
            col = kmer_to_col.get(kmer)
            if col is None:
                col = len(kmer_to_col)
                kmer_to_col[kmer] = col
            rows.append(row_idx)
            cols.append(col)

    num_cols = max(len(kmer_to_col), 1)
    data = np.ones(len(rows), dtype=np.int32)
    mat = sparse.csr_matrix((data, (rows, cols)), shape=(n, num_cols), dtype=np.int32)
    inter = (mat @ mat.T).toarray()
    sizes = np.asarray(mat.sum(axis=1), dtype=np.int32).ravel()
    union = sizes[:, None] + sizes[None, :] - inter

    iu, ju = np.triu_indices(n, k=1)
    inter_pairs = inter[iu, ju]
    union_pairs = union[iu, ju]
    similarity = np.where(
        union_pairs > 0,
        inter_pairs / np.maximum(union_pairs, 1),
        1.0,
    )
    distances = 1.0 - similarity
    return {
        "unique_frac": unique_frac,
        mean_key: float(np.mean(distances)),
        p05_key: float(np.percentile(distances, 5)),
    }


def positional_entropy(seqs: Sequence[str], active_indices: Sequence[int]) -> float:
    """Computes mean base-2 Shannon entropy per active position across samples.

    Measures completion diversity across repeated samples generated for the same
    inpainting or outpainting prompt.

    Args:
        seqs: Repeated completion sequences of compatible lengths.
        active_indices: 0-based residue indices belonging to the generated region.

    Returns:
        Mean per-position base-2 Shannon entropy in bits (``0.0`` if either input
        is empty).

    Raises:
        ValueError: If any active index is out of bounds for any sequence in ``seqs``.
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
        column = "".join(seq[idx] for seq in seqs)
        entropies.append(_window_entropy_bits(column))
    return float(np.mean(entropies))


def junction_2mer_jsd(
    completed_seqs: Sequence[str],
    reference_seqs: Sequence[str],
    splice_positions: Sequence[int] | Sequence[Sequence[int]],
) -> float:
    """Computes 2-mer JSD for dipeptides straddling inpaint/outpaint splice seams.

    Each splice boundary index ``p`` marks the seam between residue ``p - 1`` and
    residue ``p``, contributing the dipeptide ``seq[p - 1 : p + 1]``. Boundary
    positions with ``p <= 0`` or ``p >= len(seq)`` (no straddling pair) are ignored.

    Args:
        completed_seqs: Completed sequences from inpainting/outpainting.
        reference_seqs: Reference sequences providing the background 2-mer distribution.
        splice_positions: Either a shared sequence of boundary indices applied to all
            ``completed_seqs`` or one sequence of boundary indices per completed sequence.

    Returns:
        Base-2 Jensen-Shannon divergence between junction dipeptides and reference 2-mers.

    Raises:
        ValueError: If per-sequence ``splice_positions`` does not match
            ``len(completed_seqs)``.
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

    junction_freq = aa_frequencies_2mer(junction_dipeptides)
    ref_freq = aa_frequencies_2mer(reference_seqs)
    return jensen_shannon_divergence(junction_freq, ref_freq)


def summarize_generation_metrics(
    generated_seqs: Sequence[str],
    reference_seqs: Sequence[str],
    target_props: np.ndarray | None = None,
    target_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Computes a flat summary dict of Tier 2 generation health and fidelity metrics.

    Args:
        generated_seqs: Generated canonical protein sequences.
        reference_seqs: Reference canonical protein sequences (e.g., validation split).
        target_props: Optional target physical properties of shape ``(N, 6)`` or
            ``(N, 5)`` for conditioning fidelity evaluation.
        target_mask: Optional boolean mask matching ``target_props``.

    Returns:
        Flat ``dict[str, float]`` combining composition JSDs, biophysical health,
        Wasserstein property distances, k-mer diversity, and (if provided)
        conditioning fidelity.
    """
    metrics: dict[str, float] = {
        "aa_jsd_1mer": jensen_shannon_divergence(
            aa_frequencies_1mer(generated_seqs),
            aa_frequencies_1mer(reference_seqs),
        ),
        "aa_jsd_2mer": jensen_shannon_divergence(
            aa_frequencies_2mer(generated_seqs),
            aa_frequencies_2mer(reference_seqs),
        ),
        "init_M_rate": initiator_met_rate(generated_seqs),
        "homopolymer_rate": homopolymer_rate(generated_seqs),
        "low_complexity_rate": low_complexity_rate(generated_seqs),
    }
    metrics.update(property_wasserstein_metrics(generated_seqs, reference_seqs))
    metrics.update(kmer_jaccard_diversity(generated_seqs, k=3))
    if target_props is not None:
        metrics.update(property_fidelity_metrics(target_props, generated_seqs, mask=target_mask))
    return metrics
