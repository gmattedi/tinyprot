"""Unit tests for prompt DSL parsing and de novo prompt construction."""

import numpy as np
import pytest

from tinyprot.data import prompts, vocab


@pytest.mark.parametrize(
    ("prompt_str", "expected_decoded"),
    (
        ("MKTLLV[30]GKLPA", f"MKTLLV{'X' * 30}GKLPA"),
        ("[40]MKTLLVAGK[40]", f"{'X' * 40}MKTLLVAGK{'X' * 40}"),
        ("[25]HE__H[40]E[20]", f"{'X' * 25}HEXXH{'X' * 40}E{'X' * 20}"),
        ("AX_C", "AXXC"),
    ),
)
def test_parse_prompt_variants(prompt_str: str, expected_decoded: str):
    spec = prompts.parse_prompt(prompt_str)
    expected_len = len(expected_decoded)
    expected_clamp = np.array([True, *(ch != "X" for ch in expected_decoded), True], dtype=bool)

    assert spec.seq_len == expected_len
    assert spec.tokens.dtype == np.int32
    assert spec.clamp_mask.dtype == bool
    assert spec.tokens.shape == (expected_len + 2,)
    assert int(spec.tokens[0]) == vocab.BOS_ID
    assert int(spec.tokens[-1]) == vocab.EOS_ID
    assert vocab.decode_tokens(spec.tokens) == expected_decoded
    assert np.array_equal(spec.clamp_mask, expected_clamp)
    assert np.all(spec.tokens[~spec.clamp_mask] == vocab.MASK_ID)


def test_parse_de_novo_matches_helper():
    parsed = prompts.parse_prompt("[150]")
    helper = prompts.de_novo_prompt(150)

    assert parsed.seq_len == helper.seq_len == 150
    assert np.array_equal(parsed.tokens, helper.tokens)
    assert np.array_equal(parsed.clamp_mask, helper.clamp_mask)
    assert int(helper.clamp_mask.sum()) == 2
    assert np.all(helper.tokens[1:-1] == vocab.MASK_ID)


@pytest.mark.parametrize(
    ("bad_prompt", "max_seq_len", "match"),
    (
        ("", 510, "non-empty"),
        ("   ", 510, "non-empty"),
        ("MKT[10", 510, "Unclosed"),
        ("MKT]A", 510, "Unexpected ']'"),
        ("MKT[]A", 510, "positive integer"),
        ("MKT[abc]A", 510, "positive integer"),
        ("MKT[-5]A", 510, "positive integer"),
        ("MKT[0]A", 510, "must be >= 1"),
        ("mkt", 510, "Invalid prompt character"),
        ("MKTU", 510, "Invalid prompt character"),
        ("[511]", 510, "exceeds max_seq_len"),
        ("MKTLLV", 5, "exceeds max_seq_len"),
        ("MKT", 0, "max_seq_len must be positive"),
    ),
)
def test_parse_prompt_rejects_invalid_inputs(bad_prompt: str, max_seq_len: int, match: str):
    with pytest.raises(ValueError, match=match):
        prompts.parse_prompt(bad_prompt, max_seq_len=max_seq_len)


@pytest.mark.parametrize(
    ("length", "max_seq_len", "match"),
    (
        (0, 510, "Prompt length must be positive"),
        (101, 100, "exceeds max_seq_len"),
        (10, 0, "max_seq_len must be positive"),
    ),
)
def test_de_novo_prompt_validation(length: int, max_seq_len: int, match: str):
    with pytest.raises(ValueError, match=match):
        prompts.de_novo_prompt(length, max_seq_len=max_seq_len)
