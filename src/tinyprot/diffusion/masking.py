"""Forward absorbing-state masking and structured active-region conditioning."""

import dataclasses

import jax
import jax.numpy as jnp

from tinyprot import config as config_lib
from tinyprot import jaxtypes as jt
from tinyprot.data import batch as batch_lib
from tinyprot.data import vocab
from tinyprot.diffusion import schedule


@jax.tree_util.register_dataclass
@jt.typed
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class MaskedInputs:
    """Corrupted diffusion batch produced by the forward absorbing-state process.

    Attributes:
        noisy_tokens: Token IDs with masked positions replaced by the mask
            token.
        masked_positions: Boolean mask that is true where a token was replaced
            by the mask token.
        active_mask: Boolean mask that is true where a token was eligible for
            noising.
        is_active_region: Boolean indicator that is true for examples using
            structured active-region inpainting or outpainting and false for
            pure i.i.d. MDLM.
        t: Per-example noise level within the configured schedule range.
    """

    noisy_tokens: jt.Int[jt.Array, "batch seq"]
    masked_positions: jt.Bool[jt.Array, "batch seq"]
    active_mask: jt.Bool[jt.Array, "batch seq"]
    is_active_region: jt.Bool[jt.Array, "batch"]  # noqa: F821
    t: jt.Float[jt.Array, "batch"]  # noqa: F821


def _residue_counts(lengths: jt.Int[jt.Array, "batch"]) -> jt.Int[jt.Array, "batch"]:  # noqa: F821
    """Returns canonical residue counts excluding BOS and EOS tokens."""
    return jnp.maximum(lengths - jnp.int32(2), jnp.int32(0))


def _span_lengths_from_frac(
    num_residues: jt.Int[jt.Array, "batch"],  # noqa: F821
    frac: jt.Float[jt.Array, "batch"] | float,  # noqa: F821
) -> jt.Int[jt.Array, "batch"]:  # noqa: F821
    """Computes rounded span lengths clamped between 1 and the residue count."""
    raw = jnp.rint(jnp.asarray(frac, dtype=jnp.float32) * num_residues.astype(jnp.float32))
    return jnp.clip(
        raw.astype(jnp.int32),
        jnp.int32(1),
        jnp.maximum(num_residues, jnp.int32(1)),
    )


def _inpaint_span_length(
    num_residues: jt.Int[jt.Array, "batch"],  # noqa: F821
    span_len: jt.Int[jt.Array, "batch"],  # noqa: F821
) -> tuple[jt.Bool[jt.Array, "batch"], jt.Int[jt.Array, "batch"]]:  # noqa: F821
    """Computes flank availability and span length preserving terminal flanks."""
    has_flanks = num_residues >= jnp.int32(3)
    inpaint_max_len = jnp.maximum(num_residues - jnp.int32(2), jnp.int32(1))
    inpaint_len = jnp.where(
        has_flanks,
        jnp.clip(span_len, jnp.int32(1), inpaint_max_len),
        span_len,
    )
    return has_flanks, inpaint_len


def _span_mask(
    residue_mask: jt.Bool[jt.Array, "batch seq"],
    start: jt.Int[jt.Array, "batch"] | jt.Int[jt.Array, ""],  # noqa: F821
    end: jt.Int[jt.Array, "batch"],  # noqa: F821
) -> jt.Bool[jt.Array, "batch seq"]:
    """Builds a half-open boolean span mask restricted to residue positions."""
    positions = jnp.arange(residue_mask.shape[1], dtype=jnp.int32)[None, :]
    start_col = start[:, None] if start.ndim > 0 else start
    return (positions >= start_col) & (positions < end[:, None]) & residue_mask


def _eval_span_setup(
    lengths: jt.Int[jt.Array, "batch"],  # noqa: F821
    frac: float,
) -> tuple[jt.Int[jt.Array, "batch"], jt.Int[jt.Array, "batch"]]:  # noqa: F821
    """Validates the span fraction and returns residue and span lengths."""
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"frac must lie in (0, 1], got {frac}.")
    num_residues = _residue_counts(lengths)
    return num_residues, _span_lengths_from_frac(num_residues, frac)


@jt.typed
def sample_active_region(
    rng: jt.Array,
    residue_mask: jt.Bool[jt.Array, "batch seq"],
    lengths: jt.Int[jt.Array, "batch"],  # noqa: F821
    masking_config: config_lib.MaskingConfig,
) -> tuple[jt.Bool[jt.Array, "batch seq"], jt.Bool[jt.Array, "batch"]]:  # noqa: F821
    """Samples the pure-MDLM versus structured active-region mask.

    For each sequence, selects pure i.i.d. masking over all canonical residues
    with complement probability, or a structured active region with the
    configured active-region probability. Structured regions are drawn from an
    internal inpainting span (preserving at least one flanking residue on each
    terminus when the sequence has at least three residues), an N-terminal
    prefix outpainting span, or a C-terminal suffix outpainting span according
    to the configured mixture weights.

    Args:
        rng: JAX PRNG key.
        residue_mask: Mask that is true on canonical residue positions only.
        lengths: Unpadded token lengths including BOS and EOS tokens.
        masking_config: Mixture probabilities and span-length fraction bounds.

    Returns:
        Active-position mask and per-example indicator of whether structured
        active-region masking was applied.
    """
    batch_size = residue_mask.shape[0]
    k_use, k_kind, k_frac, k_start = jax.random.split(rng, 4)

    is_active_region = jax.random.uniform(
        k_use, shape=(batch_size,), dtype=jnp.float32
    ) < jnp.float32(masking_config.p_active_region)
    u_kind = jax.random.uniform(k_kind, shape=(batch_size,), dtype=jnp.float32)
    frac = jax.random.uniform(
        k_frac,
        shape=(batch_size,),
        minval=masking_config.min_span_frac,
        maxval=masking_config.max_span_frac,
        dtype=jnp.float32,
    )
    u_start = jax.random.uniform(k_start, shape=(batch_size,), dtype=jnp.float32)

    num_residues = _residue_counts(lengths)
    span_len = _span_lengths_from_frac(num_residues, frac)

    # Internal span leaves >= 1 N-term and >= 1 C-term residue when L_aa >= 3.
    has_flanks, inpaint_len = _inpaint_span_length(num_residues, span_len)
    num_valid_starts = jnp.maximum(num_residues - inpaint_len - jnp.int32(1), jnp.int32(1))
    start_offset = jnp.minimum(
        jnp.floor(u_start * num_valid_starts.astype(jnp.float32)).astype(jnp.int32),
        num_valid_starts - jnp.int32(1),
    )
    inpaint_start = jnp.where(has_flanks, jnp.int32(2) + start_offset, jnp.int32(1))
    inpaint_mask = _span_mask(residue_mask, inpaint_start, inpaint_start + inpaint_len)

    # N-terminal prefix covers token indices [1, 1 + span_len).
    outpaint_n_mask = _span_mask(residue_mask, jnp.int32(1), jnp.int32(1) + span_len)

    # C-terminal suffix covers token indices [1 + L_aa - span_len, 1 + L_aa).
    c_end = jnp.int32(1) + num_residues
    outpaint_c_mask = _span_mask(residue_mask, c_end - span_len, c_end)

    is_inpaint = u_kind < jnp.float32(masking_config.p_inpaint)
    is_outpaint_n = (~is_inpaint) & (
        u_kind < jnp.float32(masking_config.p_inpaint + masking_config.p_outpaint_n)
    )
    structured_mask = jnp.where(
        is_inpaint[:, None],
        inpaint_mask,
        jnp.where(is_outpaint_n[:, None], outpaint_n_mask, outpaint_c_mask),
    )
    active_mask = jnp.where(is_active_region[:, None], structured_mask, residue_mask)
    return active_mask & residue_mask, is_active_region


@jt.typed
def corrupt_batch(
    rng: jt.Array,
    batch: batch_lib.ProteinBatch,
    noise_config: config_lib.NoiseConfig,
    masking_config: config_lib.MaskingConfig,
    *,
    use_active_region: bool = True,
    t: jt.Float[jt.Array, "batch"] | None = None,  # noqa: F821
) -> MaskedInputs:
    """Applies forward absorbing-state masking to a protein batch.

    Never masks BOS, EOS, PAD, or positions outside the active region.

    Args:
        rng: JAX PRNG key.
        batch: Clean padded protein batch.
        noise_config: Diffusion noise schedule configuration.
        masking_config: Structured active-region mixture configuration.
        use_active_region: Whether to apply the structured active-region
            mixture instead of pure i.i.d. MDLM over all residues.
        t: Optional explicit per-example noise levels. When omitted, stratified
            timesteps are sampled from the noise schedule.

    Returns:
        Corrupted tokens, masking indicators, and noise levels for the batch.
    """
    batch_size = batch.tokens.shape[0]
    k_region, k_t, k_mask = jax.random.split(rng, 3)

    if use_active_region:
        active_mask, is_active_region = sample_active_region(
            k_region, batch.residue_mask, batch.lengths, masking_config
        )
    else:
        active_mask = batch.residue_mask
        is_active_region = jnp.zeros((batch_size,), dtype=jnp.bool_)

    # Guarantee special tokens can never become eligible for noising.
    active_mask = active_mask & batch.residue_mask

    t_vals = (
        schedule.sample_stratified_t(k_t, batch_size, noise_config)
        if t is None
        else jnp.asarray(t, dtype=jnp.float32)
    )
    p_mask = schedule.mask_prob(t_vals, noise_config)
    u_mask = jax.random.uniform(k_mask, shape=batch.tokens.shape, dtype=jnp.float32)
    masked_positions = active_mask & (u_mask < p_mask[:, None])
    noisy_tokens = jnp.where(masked_positions, jnp.int32(vocab.MASK_ID), batch.tokens)

    return MaskedInputs(
        noisy_tokens=noisy_tokens,
        masked_positions=masked_positions,
        active_mask=active_mask,
        is_active_region=is_active_region,
        t=t_vals,
    )


@jt.typed
def make_inpaint_span_mask(
    residue_mask: jt.Bool[jt.Array, "batch seq"],
    lengths: jt.Int[jt.Array, "batch"],  # noqa: F821
    frac: float = 0.25,
) -> jt.Bool[jt.Array, "batch seq"]:
    """Creates a centered internal inpainting mask for evaluation.

    Leaves at least one N-terminal and one C-terminal flanking residue unmasked
    whenever a sequence has at least three residues.

    Args:
        residue_mask: Mask that is true on canonical residue positions only.
        lengths: Unpadded token lengths including BOS and EOS tokens.
        frac: Target fraction of residues to mark active, in the interval
            (0, 1].

    Returns:
        Active-position mask matching the batch sequence shape.

    Raises:
        ValueError: If frac is outside (0, 1].
    """
    num_residues, span_len = _eval_span_setup(lengths, frac)
    has_flanks, inpaint_len = _inpaint_span_length(num_residues, span_len)
    start = jnp.where(
        has_flanks,
        jnp.int32(1) + (num_residues - inpaint_len) // jnp.int32(2),
        jnp.int32(1),
    )
    return _span_mask(residue_mask, start, start + inpaint_len)


@jt.typed
def make_outpaint_prefix_mask(
    residue_mask: jt.Bool[jt.Array, "batch seq"],
    lengths: jt.Int[jt.Array, "batch"],  # noqa: F821
    frac: float = 0.25,
) -> jt.Bool[jt.Array, "batch seq"]:
    """Creates an N-terminal prefix outpainting mask for evaluation.

    Args:
        residue_mask: Mask that is true on canonical residue positions only.
        lengths: Unpadded token lengths including BOS and EOS tokens.
        frac: Target fraction of leading residues to mark active, in the
            interval (0, 1].

    Returns:
        Active-position mask matching the batch sequence shape.

    Raises:
        ValueError: If frac is outside (0, 1].
    """
    _, span_len = _eval_span_setup(lengths, frac)
    return _span_mask(residue_mask, jnp.int32(1), jnp.int32(1) + span_len)


@jt.typed
def make_outpaint_suffix_mask(
    residue_mask: jt.Bool[jt.Array, "batch seq"],
    lengths: jt.Int[jt.Array, "batch"],  # noqa: F821
    frac: float = 0.25,
) -> jt.Bool[jt.Array, "batch seq"]:
    """Creates a C-terminal suffix outpainting mask for evaluation.

    Args:
        residue_mask: Mask that is true on canonical residue positions only.
        lengths: Unpadded token lengths including BOS and EOS tokens.
        frac: Target fraction of trailing residues to mark active, in the
            interval (0, 1].

    Returns:
        Active-position mask matching the batch sequence shape.

    Raises:
        ValueError: If frac is outside (0, 1].
    """
    num_residues, span_len = _eval_span_setup(lengths, frac)
    c_end = jnp.int32(1) + num_residues
    return _span_mask(residue_mask, c_end - span_len, c_end)
