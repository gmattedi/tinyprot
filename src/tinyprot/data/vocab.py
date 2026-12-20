"""Canonical 20-amino-acid tokenizer with diffusion special tokens."""

from typing import Final

import immutabledict
import numpy as np

AMINO_ACIDS: Final = "ACDEFGHIKLMNPQRSTVWY"
NUM_AA: Final = len(AMINO_ACIDS)
MASK_ID: Final = 20
PAD_ID: Final = 21
BOS_ID: Final = 22
EOS_ID: Final = 23
VOCAB_SIZE: Final = 24

AA_TO_ID: Final = immutabledict.immutabledict({aa: idx for idx, aa in enumerate(AMINO_ACIDS)})
ID_TO_AA: Final = tuple(AMINO_ACIDS)
_SPECIAL_SKIP_IDS: Final = frozenset({PAD_ID, BOS_ID, EOS_ID})


def is_canonical_sequence(seq: str) -> bool:
    """Returns whether a sequence is non-empty and uses only canonical 20 AAs.

    Args:
        seq: Candidate uppercase protein sequence.

    Returns:
        True if the sequence is non-empty and every character is one of the 20
        canonical amino acids.
    """
    return bool(seq) and all(ch in AA_TO_ID for ch in seq)


def encode_sequence(seq: str) -> np.ndarray:
    """Encodes a canonical protein sequence with [BOS] and [EOS] boundary tokens.

    Args:
        seq: Uppercase sequence of canonical 20 amino acids.

    Returns:
        1D int32 NumPy array of length equal to the sequence length plus 2.

    Raises:
        ValueError: If the sequence is empty or contains non-canonical
            characters.
    """
    if not seq:
        raise ValueError("Protein sequence must be non-empty.")

    tokens = np.empty(len(seq) + 2, dtype=np.int32)
    tokens[0] = BOS_ID
    for idx, ch in enumerate(seq, start=1):
        aa_id = AA_TO_ID.get(ch)
        if aa_id is None:
            raise ValueError(
                f"Non-canonical amino acid {ch!r} at position {idx - 1}; "
                f"expected characters in {AMINO_ACIDS!r}."
            )
        tokens[idx] = aa_id
    tokens[-1] = EOS_ID
    return tokens


def decode_tokens(tokens: np.ndarray) -> str:
    """Decodes a 1D token ID array to a protein sequence string.

    Special [BOS], [EOS], and [PAD] tokens are stripped; [MASK] is rendered as
    X.

    Args:
        tokens: 1D integer array of vocabulary token IDs.

    Returns:
        Decoded sequence string.

    Raises:
        ValueError: If the input array is not 1D or contains out-of-range token
            IDs.
    """
    arr = np.asarray(tokens)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D token array, got shape {arr.shape}.")

    chars: list[str] = []
    for raw_id in arr.tolist():
        token_id = int(raw_id)
        if token_id in _SPECIAL_SKIP_IDS:
            continue
        if token_id == MASK_ID:
            chars.append("X")
        elif 0 <= token_id < NUM_AA:
            chars.append(ID_TO_AA[token_id])
        else:
            raise ValueError(f"Token ID {token_id} out of range [0, {VOCAB_SIZE - 1}].")
    return "".join(chars)
