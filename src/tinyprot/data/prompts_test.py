"""Unit tests for prompt DSL parsing and de novo prompt construction."""

import numpy as np
import pytest

from tinyprot.data import prompts, vocab


def test_parse_inpainting_prompt():
    spec = prompts.parse_prompt("MKTLLV[30]GKLPA")
    assert spec.seq_len == 41
    assert spec.tokens.dtype == np.int32
    assert spec.clamp_mask.dtype == bool
    assert spec.tokens.shape == (43,)
    assert spec.clamp_mask.shape == (43,)
    assert int(spec.tokens[0]) == vocab.BOS_ID
    assert int(spec.tokens[-1]) == vocab.EOS_ID
    assert bool(spec.clamp_mask[0]) is True
    assert bool(spec.clamp_mask[-1]) is True

    assert vocab.decode_tokens(spec.tokens) == f"MKTLLV{'X' * 30}GKLPA"
    assert np.all(spec.clamp_mask[1:7])
    assert not np.any(spec.clamp_mask[7:37])
    assert np.all(spec.tokens[7:37] == vocab.MASK_ID)
    assert np.all(spec.clamp_mask[37:42])


def test_parse_outpainting_and_motif_scaffolding():
    outpaint = prompts.parse_prompt("[40]MKTLLVAGK[40]")
    assert outpaint.seq_len == 89
    assert vocab.decode_tokens(outpaint.tokens) == f"{'X' * 40}MKTLLVAGK{'X' * 40}"
    assert int(outpaint.clamp_mask.sum()) == 9 + 2

    motif = prompts.parse_prompt("[25]HE__H[40]E[20]")
    assert motif.seq_len == 91
    assert vocab.decode_tokens(motif.tokens) == f"{'X' * 25}HEXXH{'X' * 40}E{'X' * 20}"
    # Clamped residues: H, E, H, E + [BOS] + [EOS].
    assert int(motif.clamp_mask.sum()) == 6

    wildcard_x = prompts.parse_prompt("AX_C")
    assert wildcard_x.seq_len == 4
    assert vocab.decode_tokens(wildcard_x.tokens) == "AXXC"
    assert np.array_equal(wildcard_x.clamp_mask, np.array([True, True, False, False, True, True]))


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


def test_de_novo_prompt_validation():
    with pytest.raises(ValueError, match="Prompt length must be positive"):
        prompts.de_novo_prompt(0)
    with pytest.raises(ValueError, match="exceeds max_seq_len"):
        prompts.de_novo_prompt(101, max_seq_len=100)
    with pytest.raises(ValueError, match="max_seq_len must be positive"):
        prompts.de_novo_prompt(10, max_seq_len=0)
