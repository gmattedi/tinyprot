# Architecture & Diffusion Formulation

`tinyprot` models protein sequences using continuous-time absorbing-state discrete diffusion (**MDLM** with exact **SUBS** parameterization) paired with a modular **Featurizer → Trunk → Head** Flax architecture.

## Continuous-Time MDLM (SUBS)

### Forward Absorbing Process & Noise Schedules

Each residue position $i$ transitions independently from its clean canonical amino acid $x_0^{(i)} \in \{0, \dots, 19\}$ to the absorbing `[MASK]` token (`MASK_ID = 20`) with survival probability $\alpha(t) \in [\varepsilon, 1]$ for $t \in [t_{\min}, 1]$ (default $t_{\min} = \varepsilon = 10^{-3}$):

$$
q(z_t^{(i)} \mid x_0^{(i)}) = \alpha(t)\,\delta_{z_t^{(i)}, x_0^{(i)}} + \bigl(1 - \alpha(t)\bigr)\,\delta_{z_t^{(i)}, \text{[MASK]}}
$$

Two schedules are implemented in [`tinyprot.diffusion.schedule`](api/diffusion.md#tinyprot.diffusion.schedule):

| Schedule | $\alpha(t)$ | $1 - \alpha(t)$ | $\alpha'(t)$ |
| :--- | :--- | :--- | :--- |
| `log_linear` (default) | $1 - (1 - \varepsilon)t$ | $(1 - \varepsilon)t$ | $-(1 - \varepsilon)$ |
| `cosine` | $\varepsilon + (1 - \varepsilon)\cos^2\!\bigl(\tfrac{\pi}{2}t\bigr)$ | $(1 - \varepsilon)\sin^2\!\bigl(\tfrac{\pi}{2}t\bigr)$ | $-\tfrac{\pi}{2}(1 - \varepsilon)\sin(\pi t)$ |

`mask_prob(t)` computes $1 - \alpha(t)$ directly to avoid `float32` catastrophic cancellation near $t = 0$. Boundary and padding tokens (`[BOS]`, `[EOS]`, `[PAD]`) are never masked.

### Exact Continuous-Time NELBO Loss

Because the denoiser head projects directly onto the 20 canonical amino acids (never assigning probability mass to `[MASK]`, `[BOS]`, `[EOS]`, or `[PAD]`), the SUBS parameterization is exact by construction. In [`mdlm_nelbo_loss`](api/diffusion.md#tinyprot.diffusion.losses.mdlm_nelbo_loss), each example $b$ with active region $A_b$ and masked subset $M_b \subseteq A_b$ incurs:

$$
\mathcal{L}_b = w(t_b) \cdot \frac{1}{\max(|A_b|, 1)} \sum_{i \in M_b} \mathrm{CE}\!\left(\operatorname{logits}_\theta(z_t, t)_{b, i},\, x_{0, b}^{(i)}\right),
\qquad
w(t) = \frac{-\alpha'(t)}{1 - \alpha(t)}
$$

- **Stratified Timesteps:** Training batches draw stratified $t_b = \operatorname{clip}((b + u_b)/B, t_{\min}, 1)$ permuted across the batch (`sample_stratified_t`) to reduce Monte Carlo variance.
- **Weight Clipping:** Training caps $w(t)$ at `noise.max_loss_weight` (default `100.0`) for gradient stability, whereas validation/test NELBO uses unclipped exact weights (`clip_weight=False`).

### 80/20 i.i.d. + Active-Region Masking

To support de novo generation, internal inpainting, and N-/C-terminal outpainting with one model, [`sample_active_region`](api/diffusion.md#tinyprot.diffusion.masking.sample_active_region) applies a JIT-compatible mixture during training:

- **80% (`1 - p_active_region`):** Pure i.i.d. MDLM across all canonical residues (`active_mask = residue_mask`).
- **20% (`p_active_region = 0.20`):** Structured active-region conditioning with span length sampled uniformly from `[min_span_frac, max_span_frac]` (`[0.10, 0.50]` of residue length):
  - **50% (`p_inpaint`):** Internal span leaving at least one flanking residue on both N- and C-terminal sides whenever $L_{\text{aa}} \ge 3$.
  - **25% (`p_outpaint_n`):** N-terminal prefix span `[1, 1 + span_len)`.
  - **25% (`p_outpaint_c`):** C-terminal suffix span `[1 + L_aa - span_len, 1 + L_aa)`.

Forward masking (`corrupt_batch`) then noises only positions inside `active_mask`, keeping clamped flanking context intact.

## Reverse Sampling & Classifier-Free Guidance

Reverse diffusion runs on a strictly descending grid `ts` of length `num_steps + 1` from `1.0` to `0.0` (`sampling_timesteps`), so the final transition lands at $s = 0$ with $\alpha(0) = 1$ and guarantees every free `[MASK]` position is decoded to a canonical amino acid. Clamped motif residues and `[BOS]`/`[EOS]`/`[PAD]` are never modified or remasked.

### Log-Probability-Space CFG

[`guided_log_probs`](api/diffusion.md#tinyprot.diffusion.sampling.guided_log_probs) combines conditional and unconditional predictions in normalized log-probability space before temperature scaling:

$$
\log \tilde{p}(x_0 \mid z_t, c) = \operatorname{log\_softmax}\!\left(\frac{\log p_\theta(x_0 \mid z_t, \varnothing) + s_{\text{cfg}}\bigl(\log p_\theta(x_0 \mid z_t, c) - \log p_\theta(x_0 \mid z_t, \varnothing)\bigr)}{T}\right)
$$

Fast paths execute a single forward pass when `cfg_scale == 0.0` (unconditional) or `cfg_scale == 1.0` (conditional).

### Ancestral MDLM vs. Confidence-Guided ReMDM

- **Ancestral MDLM (`sampler="ancestral"`):** Each masked free position independently unmasks with probability $p_{\text{unmask}} = \frac{\alpha(s) - \alpha(t)}{1 - \alpha(t)}$ (and $1.0$ on the final step $s = 0$).
- **Confidence-Guided ReMDM (`sampler="remdm"`, default):** Allows low-confidence unmasked tokens to be reconsidered while preserving the marginal unmasked schedule $\alpha(s)$:
  1. Caps the per-step remask rate at $\sigma_t = \min\!\bigl(r_{\text{remask}},\, \frac{1 - \alpha(s)}{\alpha(t)}\bigr)$ (annealing cleanly to $0$ at $s = 0$).
  2. Compensates the unmasking probability to $p_{\text{unmask}} = \operatorname{clip}\!\bigl(\frac{\alpha(s) - \alpha(t) + \sigma_t \alpha(t)}{1 - \alpha(t)}, 0, 1\bigr)$.
  3. Ranks currently unmasked free tokens by their model-assigned probability $p_\theta(z_t^{(i)} \mid z_t)$ (with $10^{-6}$ uniform tie-breaking jitter) and remasks the lowest $k = \lfloor \sigma_t N_{\text{unmasked}} \rfloor$ positions.

## Modular Model (`Featurizer` / `Trunk` / `Head`)

[`ProteinDenoiser`](api/model.md#tinyprot.model.denoiser.ProteinDenoiser) composes three cleanly separated Flax modules:

### 1. `ProteinFeaturizer`

- Embeds the 24-token vocabulary into `hidden_dim` (default `512`) and zeroes `[PAD]` positions using `seq_mask`.
- Encodes scalar diffusion time $t \in [0, 1]$ with sinusoidal Fourier features (`time_embed_dim = 128`, scaled by `1000.0`) followed by a 2-layer SiLU MLP.
- Concatenates the 6 z-scored continuous properties (zeroed where unobserved) with their 6-bit binary observation mask (`[values, mask]`, dim `12`) and projects through a 2-layer SiLU MLP.
- Embeds categorical `superkingdom_id` (`5` classes) and `fold_family_id` (`258` classes: `NULL`, `OTHER`, Top-256 Pfam).
- Sums `time_emb + cont_emb + sk_emb + fam_emb` in `float32` to produce the global conditioning vector `c`, returning a [`TrunkInputs`](api/model.md#tinyprot.model.featurizer.TrunkInputs) PyTree.
- During training, `apply_cfg_dropout` drops all conditions jointly with probability `p_uncond = 0.10` and independently drops each continuous/categorical property with probability `p_prop_drop = 0.30`.

### 2. `DiT1DTrunk`

A domain-agnostic stack of `num_layers = 12` [`DiTBlock`](api/model.md#tinyprot.model.trunk.DiTBlock) modules (`hidden_dim = 512`, `num_heads = 8`, `mlp_dim = 1408`):

- **AdaLN-Single:** One shared zero-initialized projection maps `silu(c)` to 6 modulation vectors `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)` added to a small per-block learnable `(6, hidden_dim)` bias table.
- **Attention:** Pre-RMSNorm (`float32`), fused bias-free QKV projection, per-head **QK-RMSNorm** (`float32`), **1D RoPE** (`rope_base = 10000.0`, applied in `float32`), and length-masked `jax.nn.dot_product_attention` using `query_seq_lengths` / `key_value_seq_lengths` (`cudnn` Flash Attention automatically on bf16 GPU, `xla` on CPU or float32).
- **SwiGLU FFN:** Pre-RMSNorm (`float32`), fused bias-free `gate_up` projection to `2 * mlp_dim`, `silu(gate) * up`, and bias-free `down` projection.
- **Mixed Precision & Masking:** Residual stream, norms, RoPE, and AdaLN stay in `float32`; matmuls and attention execute in `bfloat16` when `use_bf16=True`. `[PAD]` slots are explicitly re-zeroed after every sub-block.

### 3. `ProteinDiffusionHead`

[`ProteinDiffusionHead`](api/model.md#tinyprot.model.head.ProteinDiffusionHead) applies a final zero-initialized AdaLN (`shift`, `scale`) over `RMSNorm(h)` and projects directly to `20` canonical amino-acid logits in `float32`.
