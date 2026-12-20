"""Deterministic physicochemical property calculators and taxonomy enums."""

import collections
from collections.abc import Sequence
import enum
import math
from typing import Final, Self

import immutabledict
import numpy as np
import pydantic

from tinyprot.data import vocab

CONT_PROPERTY_NAMES: Final = (
    "log_length",
    "net_charge_per_res",
    "gravy",
    "isoelectric_point",
    "aromaticity",
    "frac_charged",
)
NUM_CONT_PROPERTIES: Final = len(CONT_PROPERTY_NAMES)

# Standard side-chain and terminal pKa constants for Henderson-Hasselbalch charge.
N_TERM_PKA: Final = 8.6
C_TERM_PKA: Final = 3.6
ACIDIC_PKAS: Final = immutabledict.immutabledict(
    {
        "D": 3.9,
        "E": 4.1,
        "C": 8.5,
        "Y": 10.1,
    }
)
BASIC_PKAS: Final = immutabledict.immutabledict(
    {
        "H": 6.0,
        "K": 10.8,
        "R": 12.5,
    }
)

# Kyte & Doolittle (1982) hydropathy index for the 20 canonical amino acids.
KYTE_DOOLITTLE: Final = immutabledict.immutabledict(
    {
        "A": 1.8,
        "C": 2.5,
        "D": -3.5,
        "E": -3.5,
        "F": 2.8,
        "G": -0.4,
        "H": -3.2,
        "I": 4.5,
        "K": -3.9,
        "L": 3.8,
        "M": 1.9,
        "N": -3.5,
        "P": -1.6,
        "Q": -3.5,
        "R": -4.5,
        "S": -0.8,
        "T": -0.7,
        "V": 4.2,
        "W": -0.9,
        "Y": -1.3,
    }
)

AROMATIC_AAS: Final = frozenset({"F", "W", "Y"})
CHARGED_AAS: Final = frozenset({"D", "E", "K", "R"})
PHYSIOLOGICAL_PH: Final = 7.4
_PI_MIN_PH: Final = 0.0
_PI_MAX_PH: Final = 14.0
_PI_TOL: Final = 1e-4


class Superkingdom(enum.IntEnum):
    """Categorical superkingdom IDs (0 is the CFG null token)."""

    NULL = 0
    BACTERIA = 1
    ARCHAEA = 2
    EUKARYOTA = 3
    VIRUSES = 4


_SUPERKINGDOM_BY_NAME: Final = immutabledict.immutabledict(
    {
        "bacteria": Superkingdom.BACTERIA,
        "archaea": Superkingdom.ARCHAEA,
        "eukaryota": Superkingdom.EUKARYOTA,
        "viruses": Superkingdom.VIRUSES,
    }
)


def parse_superkingdom(label: str | None) -> int:
    """Maps a superkingdom name to its ID, defaulting unknown values to NULL.

    Args:
        label: Optional superkingdom label matched case-insensitively.

    Returns:
        Integer superkingdom ID, or 0 for missing or unrecognized labels.
    """
    if label is None:
        return int(Superkingdom.NULL)
    normalized = label.strip().lower()
    return int(_SUPERKINGDOM_BY_NAME.get(normalized, Superkingdom.NULL))


def _validate_sequence(seq: str) -> None:
    if not vocab.is_canonical_sequence(seq):
        raise ValueError(
            "Expected a non-empty sequence of canonical uppercase amino acids "
            f"({vocab.AMINO_ACIDS!r})."
        )


def _net_charge_from_counts(counts: collections.Counter[str], ph: float) -> float:
    """Computes Henderson-Hasselbalch net charge from residue counts."""
    positive = 1.0 / (1.0 + math.pow(10.0, ph - N_TERM_PKA))
    for aa, pka in BASIC_PKAS.items():
        count = counts[aa]
        if count > 0:
            positive += count / (1.0 + math.pow(10.0, ph - pka))

    negative = 1.0 / (1.0 + math.pow(10.0, C_TERM_PKA - ph))
    for aa, pka in ACIDIC_PKAS.items():
        count = counts[aa]
        if count > 0:
            negative += count / (1.0 + math.pow(10.0, pka - ph))

    return positive - negative


def net_charge(seq: str, ph: float = PHYSIOLOGICAL_PH) -> float:
    """Computes total Henderson-Hasselbalch net charge of a sequence at a pH.

    Uses standard pKa values: N-term 8.6, C-term 3.6, D 3.9, E 4.1, H 6.0,
    C 8.5, Y 10.1, K 10.8, and R 12.5.

    Args:
        seq: Canonical uppercase protein sequence.
        ph: Solution pH (defaults to physiological pH 7.4).

    Returns:
        Net electrical charge at the specified pH.

    Raises:
        ValueError: If the sequence is empty or contains non-canonical amino
            acids.
    """
    _validate_sequence(seq)
    return _net_charge_from_counts(collections.Counter(seq), ph)


def _isoelectric_point_from_counts(counts: collections.Counter[str]) -> float:
    """Finds the zero-charge pH in [0.0, 14.0] via bisection."""
    lo = _PI_MIN_PH
    hi = _PI_MAX_PH
    while hi - lo > _PI_TOL:
        mid = 0.5 * (lo + hi)
        if _net_charge_from_counts(counts, mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_properties_dict(seq: str) -> immutabledict.immutabledict[str, float]:
    """Computes all six continuous physicochemical properties as a mapping.

    Args:
        seq: Canonical uppercase protein sequence.

    Returns:
        Immutable mapping from each canonical continuous property name to its
        computed value.

    Raises:
        ValueError: If the sequence is empty or contains non-canonical amino
            acids.
    """
    _validate_sequence(seq)
    length = len(seq)
    counts = collections.Counter(seq)

    charge_at_74 = _net_charge_from_counts(counts, PHYSIOLOGICAL_PH)
    gravy = sum(KYTE_DOOLITTLE[aa] * count for aa, count in counts.items()) / length
    pi = _isoelectric_point_from_counts(counts)
    aromaticity = sum(counts[aa] for aa in AROMATIC_AAS) / length
    frac_charged = sum(counts[aa] for aa in CHARGED_AAS) / length

    return immutabledict.immutabledict(
        {
            "log_length": math.log(length),
            "net_charge_per_res": charge_at_74 / length,
            "gravy": gravy,
            "isoelectric_point": pi,
            "aromaticity": aromaticity,
            "frac_charged": frac_charged,
        }
    )


def compute_properties(seq: str) -> np.ndarray:
    """Computes the six continuous properties in canonical order as float32.

    Args:
        seq: Canonical uppercase protein sequence.

    Returns:
        1D float32 array of length 6 ordered by the canonical property names.

    Raises:
        ValueError: If the sequence is empty or contains non-canonical amino
            acids.
    """
    values = compute_properties_dict(seq)
    return np.array([values[name] for name in CONT_PROPERTY_NAMES], dtype=np.float32)


def compute_properties_chunk(seqs: Sequence[str]) -> np.ndarray:
    """Computes the six continuous properties for a sequence batch as float32.

    Args:
        seqs: Canonical uppercase protein sequences.

    Returns:
        2D float32 array of shape (len(seqs), 6) containing raw properties.

    Raises:
        ValueError: If any sequence is empty or contains non-canonical amino
            acids.
    """
    if not seqs:
        return np.empty((0, NUM_CONT_PROPERTIES), dtype=np.float32)
    return np.stack([compute_properties(seq) for seq in seqs], axis=0)


def _as_property_array(values: np.ndarray) -> np.ndarray:
    """Converts property values to float32 and validates the trailing dimension."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 0 or arr.shape[-1] != NUM_CONT_PROPERTIES:
        raise ValueError(
            f"Expected trailing dimension {NUM_CONT_PROPERTIES}, got shape {arr.shape}."
        )
    return arr


class PropertyStats(pydantic.BaseModel):
    """Per-property mean and standard deviation for z-score normalization."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    mean: tuple[float, ...]
    std: tuple[float, ...]

    @pydantic.model_validator(mode="after")
    def _validate_stats(self) -> Self:
        if len(self.mean) != NUM_CONT_PROPERTIES:
            raise ValueError(f"Expected {NUM_CONT_PROPERTIES} mean values, got {len(self.mean)}.")
        if len(self.std) != NUM_CONT_PROPERTIES:
            raise ValueError(f"Expected {NUM_CONT_PROPERTIES} std values, got {len(self.std)}.")
        if any(not math.isfinite(val) for val in self.mean):
            raise ValueError("All property means must be finite.")
        if any(not math.isfinite(val) or val <= 0.0 for val in self.std):
            raise ValueError("All property standard deviations must be finite and strictly > 0.")
        return self

    def normalize(
        self,
        values: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Z-scores property values along the last axis and zeroes masked entries.

        Args:
            values: Property array with trailing dimension 6.
            mask: Optional boolean mask broadcastable to the values array where
                True marks observed entries and False zeroes the output.

        Returns:
            Normalized float32 array with the same shape as the input.

        Raises:
            ValueError: If the trailing dimension is not 6.
        """
        arr = _as_property_array(values)
        mean = np.asarray(self.mean, dtype=np.float32)
        std = np.asarray(self.std, dtype=np.float32)
        normalized = (arr - mean) / std
        if mask is not None:
            mask_arr = np.asarray(mask, dtype=bool)
            normalized = np.where(mask_arr, normalized, np.float32(0.0))
        return normalized.astype(np.float32, copy=False)

    def denormalize(self, values: np.ndarray) -> np.ndarray:
        """Inverts z-score normalization along the last axis.

        Args:
            values: Z-scored property array with trailing dimension 6.

        Returns:
            Denormalized float32 array in raw property units.

        Raises:
            ValueError: If the trailing dimension is not 6.
        """
        arr = _as_property_array(values)
        mean = np.asarray(self.mean, dtype=np.float32)
        std = np.asarray(self.std, dtype=np.float32)
        return (arr * std + mean).astype(np.float32, copy=False)
