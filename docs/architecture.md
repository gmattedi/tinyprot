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
| `cosine` (default) | $\varepsilon + (1 - \varepsilon)\cos^2\!\bigl(\tfrac{\pi}{2}t\bigr)$ | $(1 - \varepsilon)\sin^2\!\bigl(\tfrac{\pi}{2}t\bigr)$ | $-\tfrac{\pi}{2}(1 - \varepsilon)\sin(\pi t)$ |
| `log_linear` | $1 - (1 - \varepsilon)t$ | $(1 - \varepsilon)t$ | $-(1 - \varepsilon)$ |

`mask_prob(t)` computes $1 - \alpha(t)$ directly to avoid `float32` catastrophic cancellation near $t = 0$. Boundary and padding tokens (`[BOS]`, `[EOS]`, `[PAD]`) are never masked.

### Exact Continuous-Time NELBO Loss

Because the denoiser head projects directly onto the 20 canonical amino acids (never assigning probability mass to `[MASK]`, `[BOS]`, `[EOS]`, or `[PAD]`), the SUBS parameterization is exact by construction. In [`mdlm_nelbo_loss`](api/diffusion.md#tinyprot.diffusion.losses.mdlm_nelbo_loss), each example $b$ with active region $A_b$ and masked subset $M_b \subseteq A_b$ incurs:

$$
\mathcal{L}_b = w(t_b) \cdot \frac{1}{\max(|A_b|, 1)} \sum_{i \in M_b} \mathrm{CE}\!\left(\operatorname{logits}_\theta(z_t, t)_{b, i},\, x_{0, b}^{(i)}\right),
\qquad
w(t) = \frac{-\alpha'(t)}{1 - \alpha(t)}
$$

- **Stratified Timesteps:** Training batches draw stratified $t_b = \operatorname{clip}((b + u_b)/B, t_{\min}, 1)$ permuted across the batch (`sample_stratified_t`) to reduce Monte Carlo variance.
- **Weight Clipping & Active-Token Floor:** Training caps $w(t)$ at `noise.max_loss_weight` (default `20.0`) and floors the active-region denominator at $\max(|A_b|, \texttt{min\_active\_tokens})$ (default `noise.min_active_tokens = 16.0`) to prevent short-span gradient spikes, whereas validation/test NELBO uses exact unclipped weights and exact $\max(|A_b|, 1)$ (`clip_weight=False`).
- **Logit Z-Loss Regularization:** When `train.logit_z_loss_weight > 0` (default `1e-4`), `mdlm_nelbo_loss(..., compute_z_loss=True)` computes the mean squared $\operatorname{logsumexp}(\text{logits})$ over evaluated masked positions into `LossOutput.z_loss`, and `train_step` adds `logit_z_loss_weight * z_loss` to the optimization objective without altering pure NELBO metrics.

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

### Ancestral MDLM, ReMDM & Max-Probability Confidence Unmasking

Default sampling uses `sampler="ancestral"`, `num_steps=64`, `temperature=1.0`, and `cfg_scale=1.5` (with `remask_rate=0.05` pre-configured for `remdm` / `remdm_cap` and `gumbel_noise_scale=0.5` for `maxprob_conf`):

- **Ancestral MDLM (`sampler="ancestral"`, default):** Each masked free position independently unmasks with probability $p_{\text{unmask}} = \frac{\alpha(s) - \alpha(t)}{1 - \alpha(t)}$ (and $1.0$ on the final step $s = 0$).
- **Confidence-Guided ReMDM (`sampler="remdm"`):** Reconsiders low-confidence unmasked tokens while preserving the marginal unmasked schedule $\alpha(s)$:
  1. Caps the per-step remask rate at $\sigma_t = \min\!\bigl(r_{\text{remask}},\, \frac{1 - \alpha(s)}{\alpha(t)}\bigr)$ (annealing cleanly to $0$ at $s = 0$).
  2. Compensates the unmasking probability to $p_{\text{unmask}} = \operatorname{clip}\!\bigl(\frac{\alpha(s) - \alpha(t) + \sigma_t \alpha(t)}{1 - \alpha(t)}, 0, 1\bigr)$.
  3. Whenever a masked token unmasks, stores its un-tempered ($T = 1.0$) **guided** masked-time confidence (`guided_log_probs(..., temperature=1.0)`, the only logits supervised under SUBS MDLM—logits at already-unmasked positions are never read). Ranks **already-unmasked** free tokens from prior steps (not tokens unmasked in the current step) by their stored confidence (with $10^{-6}$ uniform tie-breaking jitter) and remasks the lowest $k = \lfloor \sigma_t N_{\text{unmasked}} \rfloor$ positions.
- **ReMDM-cap (`sampler="remdm_cap"`):** Uses the same capped $\sigma_t$ and compensated $p_{\text{unmask}}$ schedule, but remasks each currently unmasked free token independently and uniformly with probability $\sigma_t$ for unbiased confidence-free exploration.
- **Max-Probability Confidence (`sampler="maxprob_conf"`):** Forward-only schedule-aligned top-$k$ unmasking that never remasks already-unmasked or clamped tokens. At each step $t \to s$, it scores masked free positions by un-tempered ($T = 1.0$) **guided** peak log-probability $\max_a \log \tilde{p}_{T=1}(a \mid z_t, c) + \gamma t \cdot \operatorname{Gumbel}(0, 1)$ (`guided_log_probs(..., temperature=1.0)`, independent of the sampled candidate to avoid common-AA runaway), computes $k = \operatorname{clip}\!\bigl(m_{\text{cur}} - \operatorname{round}(N_{\text{free}}(1 - \alpha(s))), 0, m_{\text{cur}}\bigr)$, and unmasks the top-$k$ highest-scoring positions using candidates drawn from the temperature-scaled CFG distribution.

## Modular Model (`Featurizer` / `Trunk` / `Head`)

[`ProteinDenoiser`](api/model.md#tinyprot.model.denoiser.ProteinDenoiser) composes three cleanly separated Flax modules:

### 1. `ProteinFeaturizer`

- Embeds the 24-token vocabulary into `hidden_dim` (default `512`) and zeroes `[PAD]` positions using `seq_mask`.
- Encodes scalar diffusion time $t \in [0, 1]$ with sinusoidal Fourier features (`time_embed_dim = 128`, scaled by `1000.0`) followed by a 2-layer SiLU MLP.
- Concatenates the 6 z-scored continuous properties (zeroed where unobserved) with their 6-bit binary observation mask (`[values, mask]`, dim `12`) and projects through a 2-layer SiLU MLP with training-only hidden dropout (`cont_dropout_rate = 0.10`).
- Embeds categorical `superkingdom_id` (`5` classes by default; set `num_superkingdoms = 0` to omit the embedding table for domain-only datasets) and `fold_family_id` (`258` classes: `NULL`, `OTHER`, Top-256 Pfam).
- Sums `time_emb + cont_emb + sk_emb + fam_emb` in `float32` to produce the global conditioning vector `c`, returning a [`TrunkInputs`](api/model.md#tinyprot.model.featurizer.TrunkInputs) PyTree.
- During training, `apply_cfg_dropout` drops all conditions jointly with probability `p_uncond = 0.10`, independently drops each continuous/categorical property with probability `p_prop_drop = 0.40`, and adds Gaussian z-score jitter (`cont_jitter_std = 0.05`) to surviving observed continuous properties.

### 2. `DiT1DTrunk`

A domain-agnostic stack of `num_layers = 12` [`DiTBlock`](api/model.md#tinyprot.model.trunk.DiTBlock) modules (`hidden_dim = 512`, `num_heads = 8`, `mlp_dim = 1408`):

- **AdaLN-Single:** One shared zero-initialized projection maps `silu(c)` to 6 modulation vectors `(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)` added to a small per-block learnable `(6, hidden_dim)` bias table.
- **Attention:** Pre-RMSNorm (`float32`), fused bias-free QKV projection, per-head **QK-RMSNorm** (`float32`), **1D RoPE** (`rope_base = 10000.0`, applied in `float32`), and length-masked `jax.nn.dot_product_attention` using `query_seq_lengths` / `key_value_seq_lengths` (`cudnn` Flash Attention automatically on bf16 GPU, `xla` on CPU or float32).
- **SwiGLU FFN:** Pre-RMSNorm (`float32`), fused bias-free `gate_up` projection to `2 * mlp_dim`, `silu(gate) * up`, and bias-free `down` projection.
- **Regularization:** Residual dropout (`dropout_rate = 0.10`) on attention and FFN outputs plus linearly scheduled per-example stochastic depth / DropPath (`drop_path_rate = 0.10`, ramping linearly from `0.0` at layer `0` to `0.10` at the final layer) during training; both are disabled at evaluation and add zero parameters.
- **Mixed Precision, Checkpointing & Masking:** Residual stream, norms, RoPE, and AdaLN stay in `float32`; matmuls and attention execute in `bfloat16` when `use_bf16=True`. Per-block gradient checkpointing (`remat=True`, via `nn.remat`) is enabled by default to reduce activation memory during training. `[PAD]` slots are explicitly re-zeroed after every sub-block.

### 3. `ProteinDiffusionHead`

[`ProteinDiffusionHead`](api/model.md#tinyprot.model.head.ProteinDiffusionHead) is the final AdaLN-Zero + linear output head (applying zero-initialized AdaLN `shift`/`scale` over `RMSNorm(h)` and projecting directly to `20` canonical amino-acid logits in `float32`). It does not run iterative diffusion on its own; the full [`ProteinDenoiser`](api/model.md#tinyprot.model.denoiser.ProteinDenoiser) is invoked at each step of the reverse diffusion loop in [`tinyprot.diffusion.sampling`](api/diffusion.md#tinyprot.diffusion.sampling).
