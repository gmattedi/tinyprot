"""Unit tests for forward absorbing-state masking and active-region helpers."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tinyprot import config as config_lib
from tinyprot.data import batch as batch_lib
from tinyprot.data import vocab
from tinyprot.diffusion import masking, schedule


def _make_batch(seqs: list[str], pad_len: int) -> batch_lib.ProteinBatch:
    examples = [
        batch_lib.ProteinExample(
            tokens=vocab.encode_sequence(seq),
            cond_cont=np.zeros(6, dtype=np.float32),
            cond_cont_mask=np.ones(6, dtype=bool),
            cond_cat=np.array([1, 1], dtype=np.int32),
        )
        for seq in seqs
    ]
    return batch_lib.collate_examples(examples, pad_len=pad_len)


def test_corrupt_batch_never_masks_special_tokens_or_inactive_positions():
    seqs = ["A", "MK", "MKT", "MKTLLVAGKLPA", "ACDEFGHIKLMNPQRSTVWY" * 2]
    b = _make_batch(seqs, pad_len=48)
    # eps=0.0 and t=1.0 forces 100% masking probability across every active position.
    noise_cfg = config_lib.NoiseConfig(eps=0.0, t_min=1e-3)
    mask_cfg = config_lib.MaskingConfig(p_active_region=0.5)
    tokens_np, res_np = np.asarray(b.tokens), np.asarray(b.residue_mask)
    special_mask = (
        (tokens_np == vocab.BOS_ID) | (tokens_np == vocab.EOS_ID) | (tokens_np == vocab.PAD_ID)
    )

    for seed in range(5):
        out = masking.corrupt_batch(
            jax.random.PRNGKey(seed),
            b,
            noise_cfg,
            mask_cfg,
            use_active_region=True,
            t=jnp.ones((len(seqs),), dtype=jnp.float32),
        )
        noisy_np = np.asarray(out.noisy_tokens)
        masked_np = np.asarray(out.masked_positions)
        active_np = np.asarray(out.active_mask)

        assert np.all(active_np <= res_np)
        assert np.all(masked_np <= active_np)
        assert not np.any(masked_np & special_mask)
        assert np.array_equal(noisy_np[special_mask], tokens_np[special_mask])
        assert np.all(noisy_np[masked_np] == vocab.MASK_ID)
        assert np.array_equal(noisy_np[~masked_np], tokens_np[~masked_np])


def test_sample_active_region_pure_mdlm_jit():
    b = _make_batch(["ACDEFGHIKLMNPQRSTVWY"] * 64, pad_len=24)
    pure_cfg = config_lib.MaskingConfig(p_active_region=0.0)
    active, is_active = jax.jit(masking.sample_active_region, static_argnums=(3,))(
        jax.random.PRNGKey(0), b.residue_mask, b.lengths, pure_cfg
    )
    assert not np.any(np.asarray(is_active))
    assert np.array_equal(np.asarray(active), np.asarray(b.residue_mask))


@pytest.mark.parametrize(
    ("mode", "probs", "seed"),
    (
        ("inpaint", (1.0, 0.0, 0.0), 1),
        ("outpaint_n", (0.0, 1.0, 0.0), 2),
        ("outpaint_c", (0.0, 0.0, 1.0), 3),
    ),
)
def test_sample_active_region_structured_modes(
    mode: str, probs: tuple[float, float, float], seed: int
):
    b = _make_batch(["ACDEFGHIKLMNPQRSTVWY"] * 64, pad_len=24)
    cfg = config_lib.MaskingConfig(
        p_active_region=1.0,
        p_inpaint=probs[0],
        p_outpaint_n=probs[1],
        p_outpaint_c=probs[2],
        min_span_frac=0.10,
        max_span_frac=0.50,
    )
    active, is_active = masking.sample_active_region(
        jax.random.PRNGKey(seed), b.residue_mask, b.lengths, cfg
    )
    assert np.all(np.asarray(is_active))
    for row in np.asarray(active):
        indices = np.flatnonzero(row)
        assert indices.size >= 1
        assert np.array_equal(indices, np.arange(indices[0], indices[-1] + 1))
        if mode == "inpaint":
            assert indices[0] >= 2
            assert indices[-1] <= 19
        elif mode == "outpaint_n":
            assert indices[0] == 1
        else:
            assert indices[-1] == 20


def test_corrupt_batch_empirical_mask_rate_and_pytree():
    b = _make_batch(["ACDEFGHIKLMNPQRSTVWY"] * 256, pad_len=24)
    noise_cfg = config_lib.NoiseConfig(schedule=config_lib.ScheduleType.LOG_LINEAR, eps=1e-3)
    mask_cfg = config_lib.MaskingConfig(p_active_region=0.2)
    fixed_t = jnp.full((256,), 0.4, dtype=jnp.float32)

    corrupt_jit = jax.jit(
        lambda key, batch: masking.corrupt_batch(
            key, batch, noise_cfg, mask_cfg, use_active_region=False, t=fixed_t
        )
    )
    out = corrupt_jit(jax.random.PRNGKey(7), b)
    assert isinstance(out, masking.MaskedInputs)
    assert not np.any(np.asarray(out.is_active_region))

    expected_rate = float(schedule.mask_prob(0.4, noise_cfg))
    empirical_rate = float(np.sum(np.asarray(out.masked_positions))) / float(
        np.sum(np.asarray(out.active_mask))
    )
    assert abs(empirical_rate - expected_rate) < 0.03


def test_deterministic_eval_mask_helpers():
    b = _make_batch(["A", "MK", "MKT", "ACDEFGHIKLMNPQRSTVWY"], pad_len=24)

    inp = np.asarray(masking.make_inpaint_span_mask(b.residue_mask, b.lengths, frac=0.25))
    pre = np.asarray(masking.make_outpaint_prefix_mask(b.residue_mask, b.lengths, frac=0.25))
    suf = np.asarray(masking.make_outpaint_suffix_mask(b.residue_mask, b.lengths, frac=0.25))

    assert np.array_equal(
        inp, np.asarray(masking.make_inpaint_span_mask(b.residue_mask, b.lengths, frac=0.25))
    )
    assert np.array_equal(np.flatnonzero(inp[2]), np.array([2]))
    assert np.array_equal(np.flatnonzero(inp[3]), np.array([8, 9, 10, 11, 12]))
    assert np.array_equal(np.flatnonzero(pre[3]), np.array([1, 2, 3, 4, 5]))
    assert np.array_equal(np.flatnonzero(suf[3]), np.array([16, 17, 18, 19, 20]))
    for mask_arr in (inp, pre, suf):
        assert np.array_equal(np.flatnonzero(mask_arr[0]), np.array([1]))


@pytest.mark.parametrize(
    ("fn", "bad_frac"),
    (
        (masking.make_inpaint_span_mask, 0.0),
        (masking.make_outpaint_prefix_mask, 1.5),
        (masking.make_outpaint_suffix_mask, -0.1),
    ),
)
def test_eval_mask_helpers_reject_invalid_frac(fn: Callable[..., jax.Array], bad_frac: float):
    b = _make_batch(["MKT"], pad_len=8)
    with pytest.raises(ValueError, match="frac must lie in"):
        fn(b.residue_mask, b.lengths, frac=bad_frac)
