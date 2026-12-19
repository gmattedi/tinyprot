# `tinyprot.diffusion`

Continuous-time absorbing-state MDLM schedules, structured masking, exact NELBO loss, reverse samplers, and sequence evaluation metrics.

- **`schedule.py`**: `COSINE` (default) and `LOG_LINEAR` survival schedules (`alpha`, `mask_prob`, `dalpha_dt`), capped continuous-time NELBO weights (`loss_weight`), stratified timestep sampling (`sample_stratified_t`), and descending `sampling_timesteps()`.
- **`masking.py`**: `MaskedInputs` PyTree, JIT-compatible pure-MDLM and structured active-region masking (`sample_active_region`, `corrupt_batch`), and deterministic evaluation span masks (`make_inpaint_span_mask`, `make_outpaint_prefix_mask`, `make_outpaint_suffix_mask`).
- **`losses.py`**: Exact continuous-time SUBS MDLM NELBO loss (`mdlm_nelbo_loss`) with active-token denominator floor and optional logit z-loss regularization, returning a structured `LossOutput`.
- **`sampling.py`**: Log-probability-space classifier-free guidance (`guided_log_probs`), JIT-compatible Ancestral MDLM (`ANCESTRAL`, default), Confidence-Guided ReMDM (`REMDM`), ReMDM-cap (`REMDM_CAP`), and Max-Probability Confidence (`MAXPROB_CONF`) reverse samplers (`sample_tokens`), plus prompt-collated decoding (`sample_prompts`, `SampleOutput`).
- **`metrics.py` & `retrieval.py`**: Pure NumPy/SciPy sequence metrics (k-mer JSD, biophysical health, property fidelity, diversity, junction seams) plus `pyhmmer` novelty/Pfam retrieval and `pyopal` SIMD pairwise-identity diversity.
