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
    assert math.isclose(float(f1[vocab.AA_TO_ID["A"]]), 2.0 / 5.0)
    assert math.isclose(float(f1[vocab.AA_TO_ID["C"]]), 1.0 / 5.0)
    assert math.isclose(float(f1[vocab.AA_TO_ID["D"]]), 2.0 / 5.0)

    # Adjacent dipeptides are AC, CD, DA (never DD across sequence boundary).
    f2 = metrics.aa_frequencies_2mer(seqs)
    assert f2.shape == (vocab.NUM_AA * vocab.NUM_AA,)
    assert math.isclose(float(f2.sum()), 1.0, abs_tol=1e-12)
    for left, right in (("A", "C"), ("C", "D"), ("D", "A")):
        idx = vocab.AA_TO_ID[left] * vocab.NUM_AA + vocab.AA_TO_ID[right]
        assert math.isclose(float(f2[idx]), 1.0 / 3.0)
    boundary_idx = vocab.AA_TO_ID["D"] * vocab.NUM_AA + vocab.AA_TO_ID["D"]
    assert float(f2[boundary_idx]) == 0.0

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

    # "AAAAACDEFG" has 5/10 residues in run >= 4; "CCCDE" has 0/5.
    assert math.isclose(metrics.homopolymer_rate(["AAAAACDEFG", "CCCDE"], min_run=4), 5.0 / 15.0)
    assert metrics.homopolymer_rate(["AAAA"], min_run=4) == 1.0
    assert metrics.homopolymer_rate([]) == 0.0
    with pytest.raises(ValueError, match="min_run"):
        metrics.homopolymer_rate(["AAAA"], min_run=1)

    # Low-complexity checks: homopolymer -> 1.0, 20 distinct AAs -> 0.0.
    assert metrics.low_complexity_rate(["A" * 20], window=12, entropy_threshold=2.0) == 1.0
    assert metrics.low_complexity_rate([vocab.AMINO_ACIDS], window=12, entropy_threshold=2.0) == 0.0
    # Short sequence (< window) is evaluated as a single window.
    assert metrics.low_complexity_rate(["AAAAA"], window=12, entropy_threshold=2.0) == 1.0
    assert metrics.low_complexity_rate(["ACDEFGH"], window=12, entropy_threshold=2.0) == 0.0

    # Verify sliding-window O(L) implementation matches brute-force calculation on a mixed seq.
    mixed = "AAAAAAAAAAAAACDEFGHIKLMNPQ"
    window = 6
    thresh = 1.5
    brute_windows = [mixed[i : i + window] for i in range(len(mixed) - window + 1)]
    expected = sum(1 for w in brute_windows if metrics._window_entropy_bits(w) < thresh) / float(
        len(brute_windows)
    )
    assert math.isclose(
        metrics.low_complexity_rate([mixed], window=window, entropy_threshold=thresh),
        expected,
        abs_tol=1e-12,
    )

    # Regression: exact 2.0-bit window ("AAACCCDDDEEE") must never drift below 2.0 after prefixes.
    exact_2bit_window = "AAACCCDDDEEE"
    for prefix in (
        "",
        "MKTLLVAGKLPA",
        "WWWWWWWWWWWW",
        "ACDEFGHIKLMNPQRSTVWY" * 3,
    ):
        seq = prefix + exact_2bit_window
        windows = [seq[i : i + 12] for i in range(len(seq) - 11)]
        expected_rate = sum(1 for w in windows if metrics._window_entropy_bits(w) < 2.0) / float(
            len(windows)
        )
        assert math.isclose(
            metrics.low_complexity_rate([seq], window=12, entropy_threshold=2.0),
            expected_rate,
            abs_tol=1e-12,
        )
    assert metrics.low_complexity_rate([exact_2bit_window], window=12, entropy_threshold=2.0) == 0.0

    with pytest.raises(ValueError, match="window"):
        metrics.low_complexity_rate(["ACDE"], window=0)


def test_property_fidelity_and_wasserstein_metrics():
    seqs = [
        "DDDDDDDDDDAAAA",
        "KKKKKKKKKKAAAA",
        "FWYFWYFWYAAAAA",
        "MKTLLVAGKLPADE",
        "IIIIIIIIIIVVVV",
    ]
    raw_props = np.stack([properties.compute_properties(seq) for seq in seqs], axis=0)

    # Exact self-match should yield R2=1, Pearson=1, MAE=0 across all 5 properties.
    fid = metrics.property_fidelity_metrics(raw_props, seqs)
    assert math.isclose(fid["r2_mean"], 1.0, abs_tol=1e-6)
    for name in metrics.FIDELITY_PROPERTY_NAMES:
        assert math.isclose(fid[f"r2_{name}"], 1.0, abs_tol=1e-6)
        assert math.isclose(fid[f"pearson_{name}"], 1.0, abs_tol=1e-6)
        assert math.isclose(fid[f"mae_{name}"], 0.0, abs_tol=1e-6)

    # Also accepts 5-column target_props and masks out corrupted rows cleanly.
    noisy_props_5 = raw_props[:, 1:].copy()
    noisy_props_5[0, :] += 100.0
    mask_5 = np.ones_like(noisy_props_5, dtype=bool)
    mask_5[0, :] = False
    fid_masked = metrics.property_fidelity_metrics(noisy_props_5, seqs, mask=mask_5)
    assert math.isclose(fid_masked["r2_mean"], 1.0, abs_tol=1e-6)

    # Wasserstein distance: 0 against self, strictly positive against shifted set.
    w1_self = metrics.property_wasserstein_metrics(seqs, seqs)
    for name in metrics.FIDELITY_PROPERTY_NAMES:
        assert math.isclose(w1_self[f"w1_{name}"], 0.0, abs_tol=1e-7)

    w1_diff = metrics.property_wasserstein_metrics(["DDDDDDDDDD"] * 4, ["KKKKKKKKKK"] * 4)
    assert w1_diff["w1_net_charge_per_res"] > 1.5
    assert w1_diff["w1_isoelectric_point"] > 5.0


def test_kmer_jaccard_diversity_positional_entropy_and_junction_jsd():
    identical = ["ACDEFGHIKL"] * 4
    div_id = metrics.kmer_jaccard_diversity(identical, k=3)
    assert math.isclose(div_id["unique_frac"], 0.25)
    assert math.isclose(div_id["pw_3mer_jaccard_mean"], 0.0, abs_tol=1e-12)
    assert math.isclose(div_id["pw_3mer_jaccard_p05"], 0.0, abs_tol=1e-12)

    disjoint = ["AAAAA", "CCCCC", "DDDDD", "EEEEE"]
    div_dis = metrics.kmer_jaccard_diversity(disjoint, k=3)
    assert math.isclose(div_dis["unique_frac"], 1.0)
    assert math.isclose(div_dis["pw_3mer_jaccard_mean"], 1.0, abs_tol=1e-12)
    assert math.isclose(div_dis["pw_3mer_jaccard_p05"], 1.0, abs_tol=1e-12)

    # Mode collapse check: 2 identical seqs among 6 pulls p05 down below mean.
    collapsed = ["AAAAA", "AAAAA", "CCCCC", "DDDDD", "EEEEE", "FFFFF"]
    div_col = metrics.kmer_jaccard_diversity(collapsed, k=3)
    assert div_col["pw_3mer_jaccard_p05"] < div_col["pw_3mer_jaccard_mean"]

    # Positional entropy: uniform over 4 AAs => log2(4) = 2.0 bits; fixed column => 0.0 bits.
    samples = ["MACG", "MCCK", "MDCV", "MECL"]
    assert math.isclose(metrics.positional_entropy(samples, [0, 2]), 0.0, abs_tol=1e-12)
    assert math.isclose(metrics.positional_entropy(samples, [1, 3]), 2.0, abs_tol=1e-12)
    with pytest.raises(ValueError, match="out of range"):
        metrics.positional_entropy(samples, [4])

    # Junction 2-mer JSD: shared and per-sequence splice positions.
    # Seam at index 2 extracts seq[1:3] = "CD"; reference has only "CD" -> JSD = 0.
    assert math.isclose(
        metrics.junction_2mer_jsd(["ACDE", "KCDF"], ["CD"], splice_positions=[2]),
        0.0,
        abs_tol=1e-12,
    )
    # Boundary positions 0 and len(seq) are ignored; per-sequence seams work.
    assert math.isclose(
        metrics.junction_2mer_jsd(
            ["ACDE", "KKCDF"],
            ["CD"],
            splice_positions=[[0, 2, 4], [3, 5]],
        ),
        0.0,
        abs_tol=1e-12,
    )
    # Disjoint junction dipeptide ("WW") vs reference ("CD") => JSD = 1.0.
    assert math.isclose(
        metrics.junction_2mer_jsd(["AWWE"], ["CD"], splice_positions=[2]),
        1.0,
        abs_tol=1e-12,
    )
    # Empty or boundary-only splice positions yield 0.0 (consistent with empty completed_seqs).
    assert metrics.junction_2mer_jsd(["ACDE"], ["CD"], splice_positions=[]) == 0.0
    assert metrics.junction_2mer_jsd(["ACDE"], ["CD"], splice_positions=[0, 4]) == 0.0


def test_summarize_generation_metrics_keys():
    gen = ["MKTLLVAGKLPA", "MDEFGHIKLMNP", "MQRSTVWYACDE", "MFWYFWYACDEF"]
    ref = ["MKTLLVAGKLPA", "MDEFGHIKLMNP", "MQRSTVWYACDE", "MFWYFWYACDEF"]
    targets = np.stack([properties.compute_properties(seq) for seq in gen], axis=0)

    summary_uncond = metrics.summarize_generation_metrics(gen, ref)
    assert "aa_jsd_1mer" in summary_uncond
    assert "aa_jsd_2mer" in summary_uncond
    assert "init_M_rate" in summary_uncond
    assert "homopolymer_rate" in summary_uncond
    assert "low_complexity_rate" in summary_uncond
    assert "unique_frac" in summary_uncond
    assert "pw_3mer_jaccard_mean" in summary_uncond
    assert "pw_3mer_jaccard_p05" in summary_uncond
    assert "r2_mean" not in summary_uncond
    assert math.isclose(summary_uncond["aa_jsd_1mer"], 0.0, abs_tol=1e-12)

    summary_cond = metrics.summarize_generation_metrics(gen, ref, target_props=targets)
    assert math.isclose(summary_cond["r2_mean"], 1.0, abs_tol=1e-6)
    for name in metrics.FIDELITY_PROPERTY_NAMES:
        assert f"w1_{name}" in summary_cond
        assert f"r2_{name}" in summary_cond
        assert f"pearson_{name}" in summary_cond
        assert f"mae_{name}" in summary_cond
