"""Homology retrieval, novelty, and SIMD pairwise-identity evaluation."""

from collections.abc import Mapping, Sequence
import dataclasses
from typing import Any, Final

import numpy as np

try:
    import pyhmmer
except ImportError:
    pyhmmer = None

try:
    import pyopal
except ImportError:
    pyopal = None

_SW_SCORING_MATRIX: Final[str] = "BLOSUM62"
_SW_GAP_OPEN: Final[int] = 11
_SW_GAP_EXTEND: Final[int] = 1
_NOVELTY_ID_50: Final[float] = 0.50
_NOVELTY_ID_40: Final[float] = 0.40
_HIGH_ID_80: Final[float] = 0.80
_MIN_PAIRWISE_SEQS: Final[int] = 2
_FAMILY_METRIC_KEYS: Final[tuple[str, ...]] = (
    "family_top1_acc",
    "family_top5_acc",
    "novel_family_top1_acc",
    "novel_family_top1_acc_40",
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceDatabase:
    """In-memory reference protein database for homology search and retrieval.

    Attributes:
        accessions: Reference protein accessions (length ``N``).
        sequences: Reference canonical amino acid sequences (length ``N``).
        fold_family_ids: Primary fold-family integer IDs (length ``N``).
        all_pfam_ids: Full set of annotated Pfam accessions per reference protein
            (length ``N``), avoiding multi-domain false negatives.
        superkingdom_ids: Superkingdom integer IDs (length ``N``).
        digital_targets: Optional pre-digitized ``pyhmmer.easel.DigitalSequenceBlock``
            populated by ``digitize_reference_database`` to reuse across searches.
    """

    accessions: tuple[str, ...]
    sequences: tuple[str, ...]
    fold_family_ids: tuple[int, ...]
    all_pfam_ids: tuple[frozenset[str], ...]
    superkingdom_ids: tuple[int, ...]
    digital_targets: object | None = dataclasses.field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        lengths = {
            "accessions": len(self.accessions),
            "sequences": len(self.sequences),
            "fold_family_ids": len(self.fold_family_ids),
            "all_pfam_ids": len(self.all_pfam_ids),
            "superkingdom_ids": len(self.superkingdom_ids),
        }
        if len(set(lengths.values())) != 1:
            raise ValueError(f"All ReferenceDatabase fields must have equal length, got {lengths}.")

    def __len__(self) -> int:
        return len(self.sequences)


def _require_optional_dep(module: object, name: str, purpose: str) -> None:
    if module is None:
        raise ImportError(
            f"{name} is required for {purpose}. "
            "Install optional eval dependencies with `uv sync --extra eval`."
        )


def _alignment_identity_min_len(
    hmm_seq: str,
    target_seq: str,
    query_len: int,
    target_len: int,
) -> float:
    """Computes alignment identity normalized by ``min(query_len, target_len)``."""
    denom = min(query_len, target_len)
    if denom <= 0:
        return 0.0
    matches = sum(
        q_ch.isalpha() and q_ch == t_ch
        for q_ch, t_ch in zip(hmm_seq.upper(), target_seq.upper(), strict=True)
    )
    return min(1.0, matches / float(denom))


def _decode_ref_index(name: str | bytes) -> int:
    text = name.decode("ascii") if isinstance(name, bytes) else name
    return int(text.removeprefix("ref_"))


def _empty_retrieval_results(
    *,
    include_pfam: bool,
    include_superkingdom: bool,
) -> dict[str, float]:
    out: dict[str, float] = {
        "exact_match_rate": 0.0,
        "median_nn_id": 0.0,
        "p95_nn_id": 0.0,
        "max_nn_id": 0.0,
        "frac_nn_id_gt_50": 0.0,
        "frac_nn_id_gt_80": 0.0,
        "hit_rate_e1e3": 0.0,
    }
    if include_pfam:
        out.update(dict.fromkeys(_FAMILY_METRIC_KEYS, 0.0))
    if include_superkingdom:
        out["superkingdom_top1_acc"] = 0.0
    return out


def _digitize_sequences(sequences: Sequence[str], *, prefix: str) -> list[Any]:
    """Digitizes non-empty sequences with indexed ``{prefix}_{idx}`` names."""
    assert pyhmmer is not None
    alphabet = pyhmmer.easel.Alphabet.amino()
    return [
        pyhmmer.easel.TextSequence(name=f"{prefix}_{idx}", sequence=seq).digitize(alphabet)
        for idx, seq in enumerate(sequences)
        if seq
    ]


def digitize_reference_database(ref_db: ReferenceDatabase) -> ReferenceDatabase:
    """Returns a copy of ``ref_db`` with ``digital_targets`` pre-digitized for ``phmmer``.

    Returns ``ref_db`` unchanged if ``digital_targets`` is already populated.

    Args:
        ref_db: Reference database whose non-empty sequences will be digitized once.

    Returns:
        ``ReferenceDatabase`` with ``digital_targets`` populated for reuse across searches.

    Raises:
        ImportError: If ``pyhmmer`` is not installed.
    """
    _require_optional_dep(pyhmmer, "pyhmmer", "pre-digitizing reference databases for phmmer")
    assert pyhmmer is not None
    if ref_db.digital_targets is not None:
        return ref_db
    alphabet = pyhmmer.easel.Alphabet.amino()
    targets = _digitize_sequences(ref_db.sequences, prefix="ref")
    target_block = pyhmmer.easel.DigitalSequenceBlock(alphabet, targets)
    return dataclasses.replace(ref_db, digital_targets=target_block)


def _run_phmmer_search(
    generated_seqs: Sequence[str],
    ref_db: ReferenceDatabase,
    exact_matches: np.ndarray,
    evalue_threshold: float,
    cpus: int,
) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """Runs ``phmmer`` and collects nearest-neighbor IDs and significant hits."""
    assert pyhmmer is not None
    n_queries = len(generated_seqs)
    nn_ids = np.where(exact_matches, 1.0, 0.0).astype(np.float64)
    has_sig_hit = np.zeros(n_queries, dtype=bool)
    sig_hit_ref_indices: list[list[int]] = [[] for _ in range(n_queries)]
    non_empty_query_indices = [idx for idx, seq in enumerate(generated_seqs) if seq]
    if not non_empty_query_indices or not any(ref_db.sequences):
        return nn_ids, has_sig_hit, sig_hit_ref_indices

    queries = _digitize_sequences(generated_seqs, prefix="q")
    if ref_db.digital_targets is not None:
        target_block = ref_db.digital_targets
    else:
        targets = _digitize_sequences(ref_db.sequences, prefix="ref")
        target_block = pyhmmer.easel.DigitalSequenceBlock(pyhmmer.easel.Alphabet.amino(), targets)
    search_e = max(evalue_threshold, 10.0)
    all_top_hits = list(
        pyhmmer.hmmer.phmmer(
            queries,
            target_block,  # ty: ignore[invalid-argument-type]
            cpus=cpus,
            E=search_e,
            domE=search_e,
        )
    )

    for q_idx, top_hits in zip(non_empty_query_indices, all_top_hits, strict=True):
        max_id = float(nn_ids[q_idx])
        sig_candidates: list[tuple[float, float, int]] = []
        for hit in top_hits:
            hit_id = max(
                (
                    _alignment_identity_min_len(
                        dom.alignment.hmm_sequence,
                        dom.alignment.target_sequence,
                        dom.alignment.hmm_length,
                        dom.alignment.target_length,
                    )
                    for dom in hit.domains
                ),
                default=0.0,
            )
            max_id = max(max_id, hit_id)
            if hit.evalue < evalue_threshold:
                sig_candidates.append(
                    (float(hit.evalue), -float(hit.score), _decode_ref_index(hit.name))
                )

        nn_ids[q_idx] = max_id
        if sig_candidates:
            sig_candidates.sort()
            has_sig_hit[q_idx] = True
            sig_hit_ref_indices[q_idx] = [ref_idx for _, _, ref_idx in sig_candidates]

    return nn_ids, has_sig_hit, sig_hit_ref_indices


def _family_retrieval_metrics(
    target_pfams: Sequence[str | None],
    ref_db: ReferenceDatabase,
    sig_hit_ref_indices: Sequence[Sequence[int]],
    nn_ids: np.ndarray,
) -> dict[str, float]:
    """Computes top-1, top-5, and novel (<50% / <40% ID) Pfam retrieval accuracy."""
    eval_count = top1_hits = top5_hits = novel_50_hits = novel_40_hits = 0
    for q_idx, target_pfam in enumerate(target_pfams):
        if target_pfam is None:
            continue
        eval_count += 1
        hit_refs = sig_hit_ref_indices[q_idx]
        if not hit_refs:
            continue
        if target_pfam in ref_db.all_pfam_ids[hit_refs[0]]:
            top1_hits += 1
            if nn_ids[q_idx] < _NOVELTY_ID_50:
                novel_50_hits += 1
            if nn_ids[q_idx] < _NOVELTY_ID_40:
                novel_40_hits += 1
        if any(target_pfam in ref_db.all_pfam_ids[ref_idx] for ref_idx in hit_refs[:5]):
            top5_hits += 1

    if eval_count == 0:
        return dict.fromkeys(_FAMILY_METRIC_KEYS, 0.0)
    denom = float(eval_count)
    return {
        "family_top1_acc": top1_hits / denom,
        "family_top5_acc": top5_hits / denom,
        "novel_family_top1_acc": novel_50_hits / denom,
        "novel_family_top1_acc_40": novel_40_hits / denom,
    }


def _superkingdom_retrieval_metrics(
    target_superkingdoms: Sequence[int | None],
    ref_db: ReferenceDatabase,
    sig_hit_ref_indices: Sequence[Sequence[int]],
) -> dict[str, float]:
    """Computes top-1 superkingdom retrieval accuracy over non-null targets."""
    eval_count = top1_hits = 0
    for q_idx, target_sk in enumerate(target_superkingdoms):
        if target_sk is None:
            continue
        eval_count += 1
        hit_refs = sig_hit_ref_indices[q_idx]
        if hit_refs and ref_db.superkingdom_ids[hit_refs[0]] == target_sk:
            top1_hits += 1
    return {"superkingdom_top1_acc": top1_hits / float(eval_count) if eval_count > 0 else 0.0}


def _summarize_novelty(
    exact_matches: np.ndarray,
    nn_ids: np.ndarray,
    has_sig_hit: np.ndarray,
) -> dict[str, float]:
    """Aggregates per-query novelty arrays into summary metrics."""
    if exact_matches.size == 0:
        return _empty_retrieval_results(include_pfam=False, include_superkingdom=False)
    return {
        "exact_match_rate": float(np.mean(exact_matches)),
        "median_nn_id": float(np.median(nn_ids)),
        "p95_nn_id": float(np.percentile(nn_ids, 95)),
        "max_nn_id": float(np.max(nn_ids)),
        "frac_nn_id_gt_50": float(np.mean(nn_ids > _NOVELTY_ID_50)),
        "frac_nn_id_gt_80": float(np.mean(nn_ids > _HIGH_ID_80)),
        "hit_rate_e1e3": float(np.mean(has_sig_hit)),
    }


def _validate_phmmer_args(evalue_threshold: float, cpus: int) -> None:
    _require_optional_dep(pyhmmer, "pyhmmer", "homology novelty and retrieval evaluation")
    if evalue_threshold <= 0.0:
        raise ValueError(f"evalue_threshold must be positive, got {evalue_threshold}.")
    if cpus <= 0:
        raise ValueError(f"cpus must be positive, got {cpus}.")


def _exact_match_flags(seqs: Sequence[str], ref_db: ReferenceDatabase) -> np.ndarray:
    ref_seq_set = frozenset(seq for seq in ref_db.sequences if seq)
    return np.array([bool(seq) and seq in ref_seq_set for seq in seqs], dtype=bool)


def phmmer_novelty_by_group(
    groups: Mapping[str, Sequence[str]],
    ref_db: ReferenceDatabase,
    *,
    evalue_threshold: float = 1e-3,
    cpus: int = 1,
    combined_key: str | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluates ``phmmer`` novelty across named sequence groups in a single DB search.

    Concatenates all non-empty groups into one ``phmmer`` pass so ``ref_db`` is
    digitized only once, then slices per-query hits to summarize each non-empty
    group and (when ``combined_key`` is set) the union of all groups.

    Args:
        groups: Mapping from group prefix to sequences to score against ``ref_db``.
        ref_db: Reference database (typically the training split).
        evalue_threshold: Maximum full-sequence E-value for significant hits.
        cpus: Number of worker threads passed to ``pyhmmer.hmmer.phmmer``.
        combined_key: Optional output key for combined metrics over all sequences.

    Returns:
        Mapping from non-empty group name (plus ``combined_key``) to novelty dicts.

    Raises:
        ImportError: If ``pyhmmer`` is not installed.
        ValueError: If ``evalue_threshold <= 0`` or ``cpus <= 0``.
    """
    _validate_phmmer_args(evalue_threshold, cpus)

    all_seqs: list[str] = []
    slices: list[tuple[str, int, int]] = []
    for name, seqs in groups.items():
        if seqs:
            start = len(all_seqs)
            all_seqs.extend(seqs)
            slices.append((name, start, len(all_seqs)))
    if not all_seqs:
        return {}

    exact_matches = _exact_match_flags(all_seqs, ref_db)
    nn_ids, has_sig_hit, _ = _run_phmmer_search(
        all_seqs, ref_db, exact_matches, evalue_threshold, cpus
    )

    summaries = {
        name: _summarize_novelty(
            exact_matches[start:end], nn_ids[start:end], has_sig_hit[start:end]
        )
        for name, start, end in slices
    }
    if combined_key is not None:
        summaries[combined_key] = _summarize_novelty(exact_matches, nn_ids, has_sig_hit)
    return summaries


def phmmer_novelty_and_retrieval(
    generated_seqs: Sequence[str],
    ref_db: ReferenceDatabase,
    *,
    target_pfams: Sequence[str | None] | None = None,
    target_superkingdoms: Sequence[int | None] | None = None,
    evalue_threshold: float = 1e-3,
    cpus: int = 1,
) -> dict[str, float]:
    """Evaluates memorization, novelty, and conditioned retrieval via ``phmmer``.

    Alignment identity for each hit is ``matches / min(query_length, target_length)``
    maximized over domains. ``nn_id`` is the maximum hit identity (or ``1.0`` for
    exact matches in ``ref_db.sequences``).

    Args:
        generated_seqs: Generated protein sequences to search against ``ref_db``.
        ref_db: Reference database (typically the training split).
        target_pfams: Optional per-query target Pfam accession (``None`` excluded).
        target_superkingdoms: Optional per-query superkingdom ID (``None`` excluded).
        evalue_threshold: Maximum full-sequence E-value for significant hits.
        cpus: Number of worker threads passed to ``pyhmmer.hmmer.phmmer``.

    Returns:
        Flat dictionary of novelty/memorization and optional retrieval accuracies.

    Raises:
        ImportError: If ``pyhmmer`` is not installed.
        ValueError: If arguments have invalid lengths or non-positive thresholds.
    """
    _validate_phmmer_args(evalue_threshold, cpus)

    n_queries = len(generated_seqs)
    if target_pfams is not None and len(target_pfams) != n_queries:
        raise ValueError(
            f"target_pfams length ({len(target_pfams)}) must match "
            f"len(generated_seqs) ({n_queries})."
        )
    if target_superkingdoms is not None and len(target_superkingdoms) != n_queries:
        raise ValueError(
            f"target_superkingdoms length ({len(target_superkingdoms)}) must match "
            f"len(generated_seqs) ({n_queries})."
        )

    if n_queries == 0:
        return _empty_retrieval_results(
            include_pfam=target_pfams is not None,
            include_superkingdom=target_superkingdoms is not None,
        )

    exact_matches = _exact_match_flags(generated_seqs, ref_db)
    nn_ids, has_sig_hit, sig_hit_ref_indices = _run_phmmer_search(
        generated_seqs, ref_db, exact_matches, evalue_threshold, cpus
    )

    results = _summarize_novelty(exact_matches, nn_ids, has_sig_hit)
    if target_pfams is not None:
        results.update(_family_retrieval_metrics(target_pfams, ref_db, sig_hit_ref_indices, nn_ids))
    if target_superkingdoms is not None:
        results.update(
            _superkingdom_retrieval_metrics(target_superkingdoms, ref_db, sig_hit_ref_indices)
        )
    return results


def pairwise_identity_diversity(
    seqs: Sequence[str],
    *,
    max_seqs: int = 256,
    cluster_threshold: float = 0.50,
) -> dict[str, float]:
    """Computes pairwise Smith-Waterman identity diversity using ``pyopal`` SIMD.

    Aligns up to ``max_seqs`` leading sequences with BLOSUM62 Smith-Waterman
    (gap open ``11``, gap extend ``1``) using ``exact_matches / min(len_a, len_b)``,
    then applies greedy CD-HIT-style clustering ordered by descending length.

    Args:
        seqs: Protein sequences to evaluate.
        max_seqs: Maximum number of sequences to include (leading prefix slice).
        cluster_threshold: Identity threshold in ``(0, 1]`` for greedy clustering.

    Returns:
        Dictionary with ``pw_id_mean``, ``pw_id_p95``, and
        ``effective_50id_cluster_ratio``.

    Raises:
        ImportError: If ``pyopal`` is not installed.
        ValueError: If ``max_seqs <= 0`` or ``cluster_threshold`` is outside ``(0, 1]``.
    """
    _require_optional_dep(pyopal, "pyopal", "SIMD pairwise identity diversity evaluation")
    assert pyopal is not None

    if max_seqs <= 0:
        raise ValueError(f"max_seqs must be positive, got {max_seqs}.")
    if not 0.0 < cluster_threshold <= 1.0:
        raise ValueError(f"cluster_threshold must lie in (0, 1], got {cluster_threshold}.")

    subset = list(seqs[:max_seqs])
    n = len(subset)
    if n < _MIN_PAIRWISE_SEQS:
        return {
            "pw_id_mean": 0.0,
            "pw_id_p95": 0.0,
            "effective_50id_cluster_ratio": 1.0 if n == 1 else 0.0,
        }

    db = pyopal.Database(subset)
    aligner = pyopal.Aligner(
        scoring_matrix=_SW_SCORING_MATRIX,
        gap_open=_SW_GAP_OPEN,
        gap_extend=_SW_GAP_EXTEND,
    )
    id_matrix = np.eye(n, dtype=np.float64)
    for q_idx, query in enumerate(subset[:-1]):
        for res in aligner.align(query, db, mode="full", algorithm="sw", start=q_idx + 1):
            t_idx = int(res.target_index)
            min_len = min(int(res.query_length), int(res.target_length))
            identity = min(1.0, res.alignment.count("M") / float(min_len)) if min_len > 0 else 0.0
            id_matrix[q_idx, t_idx] = identity
            id_matrix[t_idx, q_idx] = identity

    iu, ju = np.triu_indices(n, k=1)
    pw_ids = id_matrix[iu, ju]

    # Greedy clustering ordered by descending sequence length (CD-HIT convention).
    order = sorted(range(n), key=lambda idx: len(subset[idx]), reverse=True)
    representatives: list[int] = []
    for idx in order:
        if all(id_matrix[idx, rep] < cluster_threshold for rep in representatives):
            representatives.append(idx)

    return {
        "pw_id_mean": float(np.mean(pw_ids)),
        "pw_id_p95": float(np.percentile(pw_ids, 95)),
        "effective_50id_cluster_ratio": len(representatives) / float(n),
    }
