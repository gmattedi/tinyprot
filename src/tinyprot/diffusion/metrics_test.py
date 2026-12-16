"""Unit tests for pure-Python / NumPy / SciPy sequence-level evaluation metrics."""

import math

import numpy as np
import pytest

from tinyprot.data import properties, vocab
from tinyprot.diffusion import metrics


def test_aa_frequencies_1mer_and_2mer():
    seqs = ["ACD", "DA"]
    f1 = metrics.aa_frequencies_1mer(seqs)
    assert f1.shape == (vocab.NUM_AA,)
    assert math.isclose(float(f1.sum()), 1.0, abs_tol=1e-12)
    for aa, expected in (("A", 2.0 / 5.0), ("C", 1.0 / 5.0), ("D", 2.0 / 5.0)):
        assert math.isclose(float(f1[vocab.AA_TO_ID[aa]]), expected)

    # Adjacent dipeptides are AC, CD, DA (never DD across sequence boundary).
    f2 = metrics.aa_frequencies_2mer(seqs)
    assert f2.shape == (vocab.NUM_AA * vocab.NUM_AA,)
    assert math.isclose(float(f2.sum()), 1.0, abs_tol=1e-12)
    for left, right in (("A", "C"), ("C", "D"), ("D", "A")):
        assert math.isclose(
            float(f2[vocab.AA_TO_ID[left] * vocab.NUM_AA + vocab.AA_TO_ID[right]]), 1.0 / 3.0
        )
    assert float(f2[vocab.AA_TO_ID["D"] * vocab.NUM_AA + vocab.AA_TO_ID["D"]]) == 0.0

    assert np.all(metrics.aa_frequencies_1mer([]) == 0.0)
    assert np.all(metrics.aa_frequencies_2mer(["A"]) == 0.0)


def test_jensen_shannon_divergence_properties_and_edge_cases():
    p = np.array([0.5, 0.5, 0.0, 0.0])
    q = np.array([0.0, 0.0, 0.5, 0.5])
    r = np.array([0.25, 0.25, 0.5, 0.0])

    assert math.isclose(metrics.jensen_shannon_divergence(p, p), 0.0, abs_tol=1e-12)
    assert math.isclose(metrics.jensen_shannon_divergence(p, q), 1.0, abs_tol=1e-12)
    assert math.isclose(
        metrics.jensen_shannon_divergence(p, r),
        metrics.jensen_shannon_divergence(r, p),
        abs_tol=1e-12,
    )
    assert 0.0 < metrics.jensen_shannon_divergence(p, r) < 1.0
    assert metrics.jensen_shannon_divergence(np.zeros(4), np.zeros(4)) == 0.0
    assert metrics.jensen_shannon_divergence(p, np.zeros(4)) == 1.0

    with pytest.raises(ValueError, match="shapes must match"):
        metrics.jensen_shannon_divergence(np.ones(3), np.ones(4))
    with pytest.raises(ValueError, match="non-negative"):
        metrics.jensen_shannon_divergence(np.array([-0.1, 1.1]), np.array([0.5, 0.5]))


def test_initiator_met_homopolymer_and_low_complexity():
    assert math.isclose(metrics.initiator_met_rate(["MKT", "ACDE", "M", ""]), 2.0 / 3.0)
    assert metrics.initiator_met_rate([]) == 0.0

    assert math.isclose(metrics.homopolymer_rate(["AAAAACDEFG", "CCCDE"], min_run=4), 5.0 / 15.0)
    assert metrics.homopolymer_rate(["AAAA"], min_run=4) == 1.0
    assert metrics.homopolymer_rate([]) == 0.0
    with pytest.raises(ValueError, match="min_run"):
        metrics.homopolymer_rate(["AAAA"], min_run=1)

    for seqs, expected in (
        (["A" * 20], 1.0),
        ([vocab.AMINO_ACIDS], 0.0),
        (["AAAAA"], 1.0),
        (["ACDEFGH"], 0.0),
        (["AAACCCDDDEEE"], 0.0),
    ):
        assert metrics.low_complexity_rate(seqs, window=12, entropy_threshold=2.0) == expected

    # Verify O(L) sliding-window matches brute-force calculation on a mixed sequence.
    mixed, window, thresh = "AAAAAAAAAAAAACDEFGHIKLMNPQ", 6, 1.5
    brute = [mixed[i : i + window] for i in range(len(mixed) - window + 1)]
    expected_mixed = sum(metrics._window_entropy_bits(w) < thresh for w in brute) / float(
        len(brute)
    )
    assert math.isclose(
        metrics.low_complexity_rate([mixed], window=window, entropy_threshold=thresh),
        expected_mixed,
        abs_tol=1e-12,
    )
    for const_len in (1, 49):
        ent = metrics._window_entropy_bits("A" * const_len)
        assert ent == 0.0
        assert math.copysign(1.0, ent) == 1.0

    with pytest.raises(ValueError, match="window"):
        metrics.low_complexity_rate(["ACDE"], window=0)


@pytest.mark.parametrize(
    "prefix",
    ("", "MKTLLVAGKLPA", "WWWWWWWWWWWW", "ACDEFGHIKLMNPQRSTVWY" * 3),
)
def test_low_complexity_exact_2bit_window_no_float_drift(prefix: str):
    # Regression: exact 2.0-bit window ("AAACCCDDDEEE") must never drift below 2.0 after prefixes.
    seq = prefix + "AAACCCDDDEEE"
    windows = [seq[i : i + 12] for i in range(len(seq) - 11)]
    expected_rate = sum(metrics._window_entropy_bits(w) < 2.0 for w in windows) / float(
        len(windows)
    )
    assert math.isclose(
        metrics.low_complexity_rate([seq], window=12, entropy_threshold=2.0),
        expected_rate,
        abs_tol=1e-12,
    )


def test_property_fidelity_and_wasserstein_metrics():
    seqs = [
        "DDDDDDDDDDAAAA",
        "KKKKKKKKKKAAAA",
        "FWYFWYFWYAAAAA",
        "MKTLLVAGKLPADE",
        "IIIIIIIIIIVVVV",
    ]
    raw_props = np.stack([properties.compute_properties(seq) for seq in seqs], axis=0)

    fid = metrics.property_fidelity_metrics(raw_props, seqs)
    assert math.isclose(fid["r2_mean"], 1.0, abs_tol=1e-6)
    for name in metrics.FIDELITY_PROPERTY_NAMES:
        assert math.isclose(fid[f"r2_{name}"], 1.0, abs_tol=1e-6)
        assert math.isclose(fid[f"pearson_{name}"], 1.0, abs_tol=1e-6)
        assert math.isclose(fid[f"mae_{name}"], 0.0, abs_tol=1e-6)

    noisy_props_5 = raw_props[:, 1:].copy()
    noisy_props_5[0, :] += 100.0
    mask_5 = np.ones_like(noisy_props_5, dtype=bool)
    mask_5[0, :] = False
    assert math.isclose(
        metrics.property_fidelity_metrics(noisy_props_5, seqs, mask=mask_5)["r2_mean"],
        1.0,
        abs_tol=1e-6,
    )

    w1_self = metrics.property_wasserstein_metrics(seqs, seqs)
    assert all(
        math.isclose(w1_self[f"w1_{n}"], 0.0, abs_tol=1e-7) for n in metrics.FIDELITY_PROPERTY_NAMES
    )
    w1_diff = metrics.property_wasserstein_metrics(["DDDDDDDDDD"] * 4, ["KKKKKKKKKK"] * 4)
    assert w1_diff["w1_net_charge_per_res"] > 1.5
    assert w1_diff["w1_isoelectric_point"] > 5.0


def test_kmer_jaccard_diversity_and_positional_entropy():
    div_id = metrics.kmer_jaccard_diversity(["ACDEFGHIKL"] * 4, k=3)
    assert math.isclose(div_id["unique_frac"], 0.25)
    assert math.isclose(div_id["pw_3mer_jaccard_mean"], 0.0, abs_tol=1e-12)
    assert math.isclose(div_id["pw_3mer_jaccard_p05"], 0.0, abs_tol=1e-12)

    div_dis = metrics.kmer_jaccard_diversity(["AAAAA", "CCCCC", "DDDDD", "EEEEE"], k=3)
    assert math.isclose(div_dis["unique_frac"], 1.0)
    assert math.isclose(div_dis["pw_3mer_jaccard_mean"], 1.0, abs_tol=1e-12)
    assert math.isclose(div_dis["pw_3mer_jaccard_p05"], 1.0, abs_tol=1e-12)
    assert math.isclose(div_dis["distinct_3mer_ratio"], 1.0 / 3.0, abs_tol=1e-12)

    div_col = metrics.kmer_jaccard_diversity(
        ["AAAAA", "AAAAA", "CCCCC", "DDDDD", "EEEEE", "FFFFF"], k=3
    )
    assert div_col["pw_3mer_jaccard_p05"] < div_col["pw_3mer_jaccard_mean"]

    samples = ["MACG", "MCCK", "MDCV", "MECL"]
    assert math.isclose(metrics.positional_entropy(samples, [0, 2]), 0.0, abs_tol=1e-12)
    assert math.isclose(metrics.positional_entropy(samples, [1, 3]), 2.0, abs_tol=1e-12)
    with pytest.raises(ValueError, match="out of range"):
        metrics.positional_entropy(samples, [4])


@pytest.mark.parametrize(
    ("seqs", "expected_ratio", "expected_homopolymer"),
    (
        (["A" * 60, "C" * 60, "D" * 60, "E" * 60], 1.0 / 58.0, 1.0),
        (["EA" * 30, "KD" * 30, "LV" * 30, "FW" * 30], 2.0 / 58.0, 0.0),
        (["MKTLLVAGKDEFWYHRPCNS", "ACDEFGHIKLMNPQRSTVWY"], 1.0, 0.0),
        ([], 0.0, 0.0),
        (["AB"], 0.0, 0.0),
    ),
)
def test_distinct_3mer_ratio_catches_homopolymer_and_alternating_collapse(
    seqs: list[str],
    expected_ratio: float,
    expected_homopolymer: float,
):
    assert math.isclose(metrics.distinct_kmer_ratio(seqs, k=3), expected_ratio, abs_tol=1e-12)
    assert math.isclose(metrics.homopolymer_rate(seqs), expected_homopolymer, abs_tol=1e-12)
    div = metrics.kmer_jaccard_diversity(seqs, k=3)
    assert math.isclose(div["distinct_3mer_ratio"], expected_ratio, abs_tol=1e-12)
    if len(seqs) == 4:
        # Unweighted pairwise Jaccard is fooled (1.0) on both homopolymers and 2-AA repeats,
        # while distinct_3mer_ratio flags severe collapse (< 0.05).
        assert math.isclose(div["pw_3mer_jaccard_mean"], 1.0, abs_tol=1e-12)
        assert div["distinct_3mer_ratio"] < 0.05

    with pytest.raises(ValueError, match="k must be >= 1"):
        metrics.distinct_kmer_ratio(["ACDE"], k=0)


@pytest.mark.parametrize(
    ("completed", "splice", "expected"),
    (
        (["ACDE", "KCDF"], [2], 0.0),
        (["ACDE", "KKCDF"], [[0, 2, 4], [3, 5]], 0.0),
        (["AWWE"], [2], 1.0),
        (["ACDE"], [], 0.0),
        (["ACDE"], [0, 4], 0.0),
    ),
)
def test_junction_2mer_jsd(
    completed: list[str], splice: list[int] | list[list[int]], expected: float
):
    assert math.isclose(
        metrics.junction_2mer_jsd(completed, ["CD"], splice_positions=splice),
        expected,
        abs_tol=1e-12,
    )


def test_summarize_generation_metrics_keys():
    gen = ["MKTLLVAGKLPA", "MDEFGHIKLMNP", "MQRSTVWYACDE", "MFWYFWYACDEF"]
    targets = np.stack([properties.compute_properties(seq) for seq in gen], axis=0)

    summary_uncond = metrics.summarize_generation_metrics(gen, gen)
    expected_keys = {
        "aa_jsd_1mer",
        "aa_jsd_2mer",
        "init_M_rate",
        "homopolymer_rate",
        "low_complexity_rate",
        "unique_frac",
        "pw_3mer_jaccard_mean",
        "pw_3mer_jaccard_p05",
        "distinct_3mer_ratio",
    }
    assert expected_keys <= summary_uncond.keys()
    assert "r2_mean" not in summary_uncond
    assert math.isclose(summary_uncond["aa_jsd_1mer"], 0.0, abs_tol=1e-12)

    summary_cond = metrics.summarize_generation_metrics(gen, gen, target_props=targets)
    assert math.isclose(summary_cond["r2_mean"], 1.0, abs_tol=1e-6)
    for name in metrics.FIDELITY_PROPERTY_NAMES:
        assert {f"w1_{name}", f"r2_{name}", f"pearson_{name}", f"mae_{name}"} <= summary_cond.keys()
