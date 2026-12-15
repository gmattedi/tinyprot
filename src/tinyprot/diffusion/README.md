# `tinyprot.diffusion`

Continuous-time absorbing-state MDLM schedules, structured masking, exact NELBO loss, reverse samplers, and sequence evaluation metrics.

- **`schedule.py`**: `LOG_LINEAR` and `COSINE` survival schedules (`alpha`, `mask_prob`, `dalpha_dt`), exact continuous-time NELBO weights (`loss_weight`), stratified batch timestep draws (`sample_stratified_t`), and descending `sampling_timesteps()`.
- **`masking.py`**: `MaskedInputs` PyTree, JIT-compatible 80/20 pure-MDLM vs structured active-region masking (`sample_active_region`, `corrupt_batch`), and deterministic evaluation span masks (`make_inpaint_span_mask`, `make_outpaint_prefix_mask`, `make_outpaint_suffix_mask`).
- **`losses.py`**: Exact continuous-time SUBS MDLM NELBO loss (`mdlm_nelbo_loss`) returning `LossOutput` with total, MDLM, active-region, and per-example NLLs plus masked accuracy.
- **`sampling.py`**: Log-probability-space classifier-free guidance (`guided_log_probs`), JIT-compatible Ancestral MDLM and Confidence-Guided ReMDM reverse samplers (`sample_tokens`), and prompt-collated decoding (`sample_prompts`, `SampleOutput`).
- **`metrics.py` & `retrieval.py`**: Pure NumPy/SciPy sequence metrics (1-mer/2-mer JSD, biophysical health, property fidelity $R^2$/Pearson/MAE, Wasserstein distances, 3-mer Jaccard diversity, junction seam JSD, positional entropy) plus `pyhmmer` novelty/Pfam retrieval (`phmmer_novelty_and_retrieval`) and `pyopal` SIMD pairwise-identity diversity (`pairwise_identity_diversity`).
