"""Unified online checkpoint selection metric for validation runs."""

from collections.abc import Mapping
import json
import logging
import math
import pathlib
from typing import Final

from tinyprot import config as config_lib

_LOGGER: Final = logging.getLogger(__name__)

SELECTION_SCORE_KEY: Final[str] = "selection_score"

NLL_COND_WEIGHT: Final[float] = 0.50
NLL_UNCOND_WEIGHT: Final[float] = 0.30
SPAN_NLL_WEIGHT: Final[float] = 0.20

R2_PENALTY_WEIGHT: Final[float] = 0.25
JSD_2MER_PENALTY_WEIGHT: Final[float] = 0.20
LOW_COMPLEXITY_PENALTY_WEIGHT: Final[float] = 0.20

SPAN_NLL_KEYS: Final[tuple[str, ...]] = (
    "inpaint_nll",
    "outpaint_n_nll",
    "outpaint_c_nll",
)
R2_MEAN_KEY: Final[str] = "gen/r2_mean"
JSD_2MER_KEYS: Final[tuple[str, ...]] = (
    "gen/aa_jsd_2mer",
    "gen_cond/aa_jsd_2mer",
)
LOW_COMPLEXITY_KEYS: Final[tuple[str, ...]] = (
    "gen/low_complexity_rate",
    "gen_cond/low_complexity_rate",
)


def _finite_float(metrics: Mapping[str, object], key: str) -> float | None:
    """Returns ``metrics[key]`` as a finite float, or ``None`` if absent/invalid."""
    raw = metrics.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    return value if math.isfinite(value) else None


def _finite_mean(metrics: Mapping[str, object], keys: tuple[str, ...]) -> float | None:
    """Returns the mean of all finite values present in ``metrics`` for ``keys``."""
    values = [val for key in keys if (val := _finite_float(metrics, key)) is not None]
    if not values:
        return None
    return sum(values) / len(values)


def compute_selection_score(metrics: Mapping[str, object]) -> float | None:
    """Computes the unified lower-is-better checkpoint selection score.

    Combines available likelihood terms (``nll_cond``, ``nll_uncond``, and mean
    span NLL across inpaint/outpaint tasks) using renormalized weights, then adds
    calibrated nat-equivalent penalties for conditioning fidelity (``gen/r2_mean``),
    2-mer distributional realism, and low-complexity collapse when present.

    Args:
        metrics: Flat mapping of validation metric names to scalar values.

    Returns:
        Finite selection score (lower is better), or ``None`` if required
        likelihood metrics are missing/non-finite or the combined score is
        non-finite.
    """
    has_nll_cond = metrics.get("nll_cond") is not None
    nll_cond = _finite_float(metrics, "nll_cond")
    if has_nll_cond and nll_cond is None:
        return None
    has_nll_uncond = metrics.get("nll_uncond") is not None
    nll_uncond = _finite_float(metrics, "nll_uncond")
    if has_nll_uncond and nll_uncond is None:
        return None
    if nll_cond is None and nll_uncond is None:
        return None

    span_nll_mean = _finite_mean(metrics, SPAN_NLL_KEYS)
    core_terms = (
        (NLL_COND_WEIGHT, nll_cond),
        (NLL_UNCOND_WEIGHT, nll_uncond),
        (SPAN_NLL_WEIGHT, span_nll_mean),
    )
    weighted_sum = 0.0
    total_weight = 0.0
    for weight, value in core_terms:
        if value is not None:
            weighted_sum += weight * value
            total_weight += weight
    score = weighted_sum / total_weight

    r2_mean = _finite_float(metrics, R2_MEAN_KEY)
    if r2_mean is not None:
        clamped_r2 = min(max(r2_mean, 0.0), 1.0)
        score += R2_PENALTY_WEIGHT * (1.0 - clamped_r2)

    jsd_2mer = _finite_mean(metrics, JSD_2MER_KEYS)
    if jsd_2mer is not None:
        score += JSD_2MER_PENALTY_WEIGHT * jsd_2mer

    low_complexity = _finite_mean(metrics, LOW_COMPLEXITY_KEYS)
    if low_complexity is not None:
        score += LOW_COMPLEXITY_PENALTY_WEIGHT * low_complexity

    return float(score) if math.isfinite(score) else None


def extract_selection_score(record: Mapping[str, object]) -> float | None:
    """Extracts a logged ``selection_score`` or computes it for legacy records.

    Args:
        record: Parsed validation record from ``metrics.jsonl``.

    Returns:
        Finite selection score if available, otherwise ``None``.
    """
    logged = _finite_float(record, SELECTION_SCORE_KEY)
    if logged is not None:
        return logged
    return compute_selection_score(record)


def load_best_selection_score(metrics_path: pathlib.Path, best_ckpt_path: pathlib.Path) -> float:
    """Recovers the best logged validation selection score when ``best.msgpack`` exists.

    Args:
        metrics_path: Path to the run's ``metrics.jsonl`` log.
        best_ckpt_path: Path to ``checkpoints/best.msgpack``.

    Returns:
        Lowest finite validation selection score, or ``math.inf`` if unavailable.
    """
    if not best_ckpt_path.is_file() or not metrics_path.is_file():
        return math.inf
    best = math.inf
    with metrics_path.open("r", encoding="utf-8") as handle:
        for line_num, line in enumerate(handle, start=1):
            if not (stripped := line.strip()):
                continue
            try:
                parsed: object = json.loads(stripped)
            except json.JSONDecodeError:
                _LOGGER.warning("Skipping malformed JSONL line %d in %s.", line_num, metrics_path)
                continue
            if (
                isinstance(parsed, Mapping)
                and parsed.get("split") == str(config_lib.Split.VAL)
                and (val := extract_selection_score(parsed)) is not None
            ):
                best = min(best, val)
    return best
