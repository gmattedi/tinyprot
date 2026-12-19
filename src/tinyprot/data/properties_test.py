"""Unit tests for exact physicochemical property calculators and normalization."""

import math

import numpy as np
import pydantic
import pytest

from tinyprot.data import properties


def test_known_poly_alanine_properties():
    seq = "AAAAAAAAAA"
    props = properties.compute_properties_dict(seq)

    assert math.isclose(props["log_length"], math.log(10), rel_tol=1e-7)
    assert math.isclose(props["gravy"], 1.8, abs_tol=1e-7)
    assert props["aromaticity"] == 0.0
    assert props["frac_charged"] == 0.0
    # Neutral side chains: pI is exactly the midpoint of N-term (8.6) and C-term (3.6).
    assert math.isclose(props["isoelectric_point"], 6.1, abs_tol=2e-4)
    # Charge at pH 7.4 matches analytical Henderson-Hasselbalch on termini only.
    expected_charge = (1.0 / (1.0 + 10.0 ** (7.4 - 8.6)) - 1.0 / (1.0 + 10.0 ** (3.6 - 7.4))) / len(
        seq
    )
    assert math.isclose(props["net_charge_per_res"], expected_charge, abs_tol=1e-7)


def test_acidic_vs_basic_peptides_charge_and_pi():
    acidic = "DDDDDDDDDD"
    basic = "KKKKKKKKKK"
    acidic_props = properties.compute_properties_dict(acidic)
    basic_props = properties.compute_properties_dict(basic)

    assert acidic_props["net_charge_per_res"] < -0.9
    assert acidic_props["isoelectric_point"] < 3.5
    assert acidic_props["frac_charged"] == 1.0
    assert math.isclose(acidic_props["gravy"], -3.5, abs_tol=1e-7)

    assert basic_props["net_charge_per_res"] > 0.85
    assert basic_props["isoelectric_point"] > 10.5
    assert basic_props["frac_charged"] == 1.0
    assert math.isclose(basic_props["gravy"], -3.9, abs_tol=1e-7)


@pytest.mark.parametrize("seq", ("MKTLLVAGKDEFWYHR", "DDDDDDDDDD", "KKKKKKKKKK", "CCCCYYYY"))
def test_isoelectric_point_zeroes_net_charge(seq: str):
    pi = properties.compute_properties_dict(seq)["isoelectric_point"]
    assert abs(properties.net_charge(seq, ph=pi)) < 1e-2


def test_aromaticity_and_vector_order():
    seq = "FWYAADEKR"  # 3 aromatic (F,W,Y), 4 charged (D,E,K,R), length 9
    props_dict = properties.compute_properties_dict(seq)
    props_vec = properties.compute_properties(seq)

    assert props_vec.dtype == np.float32
    assert props_vec.shape == (6,)
    assert math.isclose(props_dict["aromaticity"], 3.0 / 9.0, abs_tol=1e-7)
    assert math.isclose(props_dict["frac_charged"], 4.0 / 9.0, abs_tol=1e-7)

    expected_vec = np.array(
        [props_dict[name] for name in properties.CONT_PROPERTY_NAMES],
        dtype=np.float32,
    )
    assert np.allclose(props_vec, expected_vec)

    chunk = properties.compute_properties_chunk((seq, "AAAAAAAAAA"))
    assert chunk.dtype == np.float32
    assert chunk.shape == (2, 6)
    assert np.allclose(chunk[0], props_vec)
    assert properties.compute_properties_chunk(()).shape == (0, 6)


@pytest.mark.parametrize("bad_seq", ("MKTX", ""))
def test_compute_properties_rejects_invalid_sequence(bad_seq: str):
    with pytest.raises(ValueError, match="canonical uppercase"):
        properties.compute_properties(bad_seq)


def test_property_stats_normalize_and_denormalize():
    stats = properties.PropertyStats(
        mean=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
        std=(0.5, 1.0, 2.0, 4.0, 0.25, 2.0),
    )
    values = np.array([[1.5, 2.0, 5.0, 0.0, 5.5, 8.0]], dtype=np.float32)
    mask = np.array([[True, True, False, True, True, False]], dtype=bool)

    normed = stats.normalize(values, mask=mask)
    assert normed.dtype == np.float32
    assert np.allclose(normed, np.array([[1.0, 0.0, 0.0, -1.0, 2.0, 0.0]], dtype=np.float32))

    unmasked_normed = stats.normalize(values)
    restored = stats.denormalize(unmasked_normed)
    assert restored.dtype == np.float32
    assert np.allclose(restored, values)


@pytest.mark.parametrize(
    ("mean", "std"),
    (
        ((0.0,) * 5, (1.0,) * 6),
        ((0.0,) * 6, (1.0, 0.0, 1.0, 1.0, 1.0, 1.0)),
        ((0.0,) * 6, (1.0, -1.0, 1.0, 1.0, 1.0, 1.0)),
        ((float("nan"),) + (0.0,) * 5, (1.0,) * 6),
    ),
)
def test_property_stats_validation(mean: tuple[float, ...], std: tuple[float, ...]):
    with pytest.raises(pydantic.ValidationError):
        properties.PropertyStats(mean=mean, std=std)


@pytest.mark.parametrize(
    ("label", "expected"),
    (
        (None, properties.Superkingdom.NULL),
        ("", properties.Superkingdom.NULL),
        ("  ", properties.Superkingdom.NULL),
        ("Bacteria", properties.Superkingdom.BACTERIA),
        ("  bacteria ", properties.Superkingdom.BACTERIA),
        ("ARCHAEA", properties.Superkingdom.ARCHAEA),
        ("Eukaryota", properties.Superkingdom.EUKARYOTA),
        ("Viruses", properties.Superkingdom.VIRUSES),
        ("Unclassified", properties.Superkingdom.NULL),
    ),
)
def test_parse_superkingdom(label: str | None, expected: properties.Superkingdom):
    assert properties.parse_superkingdom(label) == int(expected)
