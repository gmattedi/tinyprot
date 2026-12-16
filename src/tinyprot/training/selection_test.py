"""Tests for unified online checkpoint selection scoring."""

import json
import math
import pathlib

import pytest

from tinyprot.training import selection


@pytest.mark.parametrize(
    ("metrics", "expected"),
    (
        # Full composite: likelihood core + R2, 2-mer JSD, and low-complexity penalties.
        (
            {
                "nll_cond": 2.0,
                "nll_uncond": 2.5,
                "inpaint_nll": 2.7,
                "outpaint_n_nll": 3.0,
                "outpaint_c_nll": 3.3,
                "gen/r2_mean": 0.6,
                "gen/aa_jsd_2mer": 0.10,
                "gen_cond/aa_jsd_2mer": 0.20,
                "gen/low_complexity_rate": 0.05,
                "gen_cond/low_complexity_rate": 0.15,
            },
            (0.5 * 2.0 + 0.3 * 2.5 + 0.2 * 3.0) + 0.25 * (1.0 - 0.6) + 0.20 * 0.15 + 0.20 * 0.10,
        ),
        # Likelihood-only: cond + uncond without span or generation keys.
        (
            {"nll_cond": 2.0, "nll_uncond": 2.8},
            (0.5 * 2.0 + 0.3 * 2.8) / 0.8,
        ),
        # Cond-only fallback (absent or None nll_uncond).
        ({"nll_cond": 2.15}, 2.15),
        ({"nll_cond": 2.15, "nll_uncond": None}, 2.15),
        # Uncond-only fallback (missing or None nll_cond).
        ({"nll_uncond": 2.75}, 2.75),
        ({"nll_cond": None, "nll_uncond": 2.25}, 2.25),
        # Partial span and single-branch generation metrics with NaN entries ignored.
        (
            {
                "nll_cond": 2.0,
                "inpaint_nll": 3.0,
                "outpaint_n_nll": float("nan"),
                "gen/r2_mean": -0.5,  # Clamped to 0.0 -> full 0.25 penalty.
                "gen/aa_jsd_2mer": 0.25,
                "gen_cond/aa_jsd_2mer": float("inf"),
                "gen_cond/low_complexity_rate": 0.10,
            },
            (0.5 * 2.0 + 0.2 * 3.0) / 0.7 + 0.25 * 1.0 + 0.20 * 0.25 + 0.20 * 0.10,
        ),
        # R2 above 1.0 is clamped to 1.0 (zero penalty).
        ({"nll_cond": 2.0, "gen/r2_mean": 1.2}, 2.0),
    ),
)
def test_compute_selection_score_valid_cases(metrics: dict[str, object], expected: float):
    score = selection.compute_selection_score(metrics)
    assert score is not None
    assert math.isclose(score, expected, rel_tol=1e-9, abs_tol=1e-12)


@pytest.mark.parametrize(
    "metrics",
    (
        {},
        {"inpaint_nll": 2.0, "gen/r2_mean": 0.8},
        {"nll_cond": float("nan")},
        {"nll_cond": float("inf"), "nll_uncond": 2.0},
        {"nll_cond": float("-inf"), "nll_uncond": 1.0},
        {"nll_cond": True, "nll_uncond": 2.0},
        {"nll_cond": "2.0"},
        {"nll_cond": 2.0, "nll_uncond": float("nan")},
        {"nll_cond": 2.0, "nll_uncond": float("inf")},
        {"nll_cond": 2.0, "nll_uncond": float("-inf")},
        {"nll_cond": 2.0, "nll_uncond": True},
        {"nll_cond": 2.0, "nll_uncond": "2.5"},
        {"nll_uncond": float("nan")},
        {"nll_uncond": False},
        {"nll_cond": 1.7e308, "gen/aa_jsd_2mer": 1e308},  # Overflow -> non-finite.
    ),
)
def test_compute_selection_score_returns_none_on_missing_or_invalid_nll(
    metrics: dict[str, object],
):
    assert selection.compute_selection_score(metrics) is None


def test_collapse_penalties_disqualify_good_nll_collapsed_checkpoint():
    healthy = {
        "nll_cond": 2.10,
        "nll_uncond": 2.30,
        "inpaint_nll": 2.20,
        "gen/r2_mean": 0.75,
        "gen/aa_jsd_2mer": 0.05,
        "gen_cond/aa_jsd_2mer": 0.05,
        "gen/low_complexity_rate": 0.02,
        "gen_cond/low_complexity_rate": 0.02,
    }
    collapsed = {
        "nll_cond": 2.00,  # Slightly lower NLL, but collapsed generation.
        "nll_uncond": 2.20,
        "inpaint_nll": 2.10,
        "gen/r2_mean": 0.0,
        "gen/aa_jsd_2mer": 0.65,
        "gen_cond/aa_jsd_2mer": 0.70,
        "gen/low_complexity_rate": 0.85,
        "gen_cond/low_complexity_rate": 0.80,
    }
    healthy_score = selection.compute_selection_score(healthy)
    collapsed_score = selection.compute_selection_score(collapsed)
    assert healthy_score is not None
    assert collapsed_score is not None
    assert healthy_score < collapsed_score


@pytest.mark.parametrize(
    ("record", "expected"),
    (
        # Prefers already-logged finite selection_score over recomputation.
        ({"selection_score": 1.75, "nll_cond": 2.5}, 1.75),
        # Falls back to computing score on legacy records without selection_score.
        ({"nll_cond": 2.0, "nll_uncond": 2.8}, (0.5 * 2.0 + 0.3 * 2.8) / 0.8),
        # Falls back when selection_score is None, NaN, or boolean.
        ({"selection_score": None, "nll_uncond": 2.25}, 2.25),
        ({"selection_score": float("nan"), "nll_cond": 2.1}, 2.1),
        ({"selection_score": True, "nll_cond": 2.1}, 2.1),
        # Returns None when neither logged score nor NLL core is valid.
        ({"selection_score": float("inf"), "nll_cond": float("nan")}, None),
    ),
)
def test_extract_selection_score(record: dict[str, object], expected: float | None):
    actual = selection.extract_selection_score(record)
    if expected is None:
        assert actual is None
    else:
        assert actual is not None
        assert math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12)


def test_load_best_selection_score_handles_logged_legacy_and_corrupt_lines(
    tmp_path: pathlib.Path,
):
    metrics_path = tmp_path / "metrics.jsonl"
    best_ckpt = tmp_path / "best.msgpack"
    metrics_path.write_text(
        "\n".join(
            [
                json.dumps({"step": 1, "split": "val", "nll_cond": True}),
                json.dumps({"step": 2, "split": "val", "nll_uncond": 2.75}),
                json.dumps({"step": 3, "split": "val", "nll_cond": None, "nll_uncond": 2.25}),
                json.dumps({"step": 4, "split": "val", "nll_cond": float("nan")}),
                json.dumps({"step": 5, "split": "val", "nll_cond": 3.0, "selection_score": 1.9}),
                '{"step": 6, "split": "val", "nll_cond": ',  # Truncated JSONL line.
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert math.isinf(selection.load_best_selection_score(metrics_path, best_ckpt))
    best_ckpt.write_bytes(b"placeholder")
    assert math.isclose(
        selection.load_best_selection_score(metrics_path, best_ckpt), 1.9, rel_tol=1e-6
    )
