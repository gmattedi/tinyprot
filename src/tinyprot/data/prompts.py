"""Prompt DSL parser for de novo, inpainting, outpainting, and motif tasks."""

from collections.abc import Sequence
import dataclasses
from typing import Final

import numpy as np

from tinyprot.data import vocab

WILDCARD_CHARS: Final = frozenset({"_", "X"})


@dataclasses.dataclass(frozen=True, slots=True)
class PromptSpec:
    """Parsed generation prompt with [BOS] and [EOS] boundary tokens.

    Attributes:
        tokens: 1D int32 token array of length seq_len + 2 with BOS at index 0,
            EOS at the final index, canonical amino acid IDs at clamped
            positions, and MASK elsewhere.
        clamp_mask: 1D boolean array of length seq_len + 2 that is True on
            clamped amino acid residues as well as [BOS] and [EOS].
        seq_len: Number of amino acid positions excluding [BOS] and [EOS].
    """

    tokens: np.ndarray
    clamp_mask: np.ndarray
    seq_len: int


def _validate_length(seq_len: int, max_seq_len: int) -> None:
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}.")
    if seq_len <= 0:
        raise ValueError(f"Prompt length must be positive, got {seq_len}.")
    if seq_len > max_seq_len:
        raise ValueError(f"Prompt length {seq_len} exceeds max_seq_len ({max_seq_len}).")


def _build_prompt_spec(
    residue_tokens: Sequence[int],
    residue_clamped: Sequence[bool],
    max_seq_len: int,
) -> PromptSpec:
    """Wraps residue tokens and clamp flags with [BOS] and [EOS] boundaries.

    Args:
        residue_tokens: Token IDs for each internal amino acid position.
        residue_clamped: Flags indicating which internal positions are clamped.
        max_seq_len: Maximum permitted amino acid sequence length.

    Returns:
        Prompt specification with boundary tokens prepended and appended.

    Raises:
        ValueError: If the sequence length or maximum length is out of bounds.
    """
    seq_len = len(residue_tokens)
    _validate_length(seq_len, max_seq_len)

    tokens = np.empty(seq_len + 2, dtype=np.int32)
    tokens[0] = vocab.BOS_ID
    tokens[1:-1] = residue_tokens
    tokens[-1] = vocab.EOS_ID

    clamp_mask = np.empty(seq_len + 2, dtype=bool)
    clamp_mask[0] = True
    clamp_mask[1:-1] = residue_clamped
    clamp_mask[-1] = True

    return PromptSpec(tokens=tokens, clamp_mask=clamp_mask, seq_len=seq_len)


def de_novo_prompt(length: int, max_seq_len: int = 510) -> PromptSpec:
    """Creates a fully masked de novo prompt of the requested residue length.

    Args:
        length: Number of amino acid residues to generate.
        max_seq_len: Maximum allowed amino acid sequence length.

    Returns:
        Prompt specification with [BOS] and [EOS] clamped and all internal
        residue positions masked.

    Raises:
        ValueError: If the requested length or maximum length is out of bounds.
    """
    _validate_length(length, max_seq_len)

    tokens = np.full(length + 2, vocab.MASK_ID, dtype=np.int32)
    tokens[0] = vocab.BOS_ID
    tokens[-1] = vocab.EOS_ID

    clamp_mask = np.zeros(length + 2, dtype=bool)
    clamp_mask[0] = True
    clamp_mask[-1] = True

    return PromptSpec(tokens=tokens, clamp_mask=clamp_mask, seq_len=length)


def _parse_bracket_span(prompt: str, start: int) -> tuple[int, int]:
    """Parses a bracketed [N] mask span starting at an opening bracket.

    Args:
        prompt: Trimmed prompt string being parsed.
        start: Index of the opening bracket character.

    Returns:
        Two-tuple of parsed mask span length and next parser cursor position.

    Raises:
        ValueError: If the closing bracket is missing or the span value is not
            a positive ASCII integer.
    """
    close_idx = prompt.find("]", start + 1)
    if close_idx == -1:
        raise ValueError(f"Unclosed '[' at position {start} in prompt {prompt!r}.")

    span_text = prompt[start + 1 : close_idx]
    if not span_text or not (span_text.isascii() and span_text.isdigit()):
        raise ValueError(
            f"Expected a positive integer inside brackets at position {start}, got '[{span_text}]'."
        )

    span_len = int(span_text)
    if span_len <= 0:
        raise ValueError(
            f"Bracketed mask span must be >= 1 at position {start}, got '[{span_text}]'."
        )
    return span_len, close_idx + 1


def parse_prompt(prompt: str, max_seq_len: int = 510) -> PromptSpec:
    """Parses a sequence prompt into clamped tokens and masked spans.

    Supported syntax:
      - Uppercase canonical amino acids (ACDEFGHIKLMNPQRSTVWY): clamped.
      - Single-position wildcards _ or X: masked.
      - Bracketed integer spans [N] with N >= 1: N masked positions.

    Examples:
      - Inpainting: "MKTLLV[30]GKLPA"
      - Outpainting: "[40]MKTLLVAGK[40]"
      - Motif scaffolding: "[25]HE__H[40]E[20]"
      - De novo: "[150]"

    Args:
        prompt: Prompt specification string.
        max_seq_len: Maximum allowed amino acid sequence length.

    Returns:
        Parsed prompt specification.

    Raises:
        ValueError: If the prompt is empty, malformed, contains invalid symbols,
            or exceeds the maximum allowed sequence length.
    """
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}.")
    cleaned = prompt.strip()
    if not cleaned:
        raise ValueError("Prompt must be non-empty.")

    residue_tokens: list[int] = []
    residue_clamped: list[bool] = []
    pos = 0
    while pos < len(cleaned):
        ch = cleaned[pos]
        if ch == "[":
            span_len, pos = _parse_bracket_span(cleaned, pos)
            if len(residue_tokens) + span_len > max_seq_len:
                raise ValueError(f"Prompt length exceeds max_seq_len ({max_seq_len}).")
            residue_tokens.extend([vocab.MASK_ID] * span_len)
            residue_clamped.extend([False] * span_len)
        elif ch == "]":
            raise ValueError(f"Unexpected ']' at position {pos} in prompt {prompt!r}.")
        elif ch in WILDCARD_CHARS:
            residue_tokens.append(vocab.MASK_ID)
            residue_clamped.append(False)
            pos += 1
        elif ch in vocab.AA_TO_ID:
            residue_tokens.append(vocab.AA_TO_ID[ch])
            residue_clamped.append(True)
            pos += 1
        else:
            raise ValueError(
                f"Invalid prompt character {ch!r} at position {pos}; expected canonical "
                f"uppercase amino acids ({vocab.AMINO_ACIDS!r}), '_', 'X', or '[N]' spans."
            )

    return _build_prompt_spec(residue_tokens, residue_clamped, max_seq_len=max_seq_len)
