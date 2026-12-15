"""Unit and integration tests for Tier 2 validation and Tier 3 test evaluation."""

import math
import pathlib

import jax
import jax.numpy as jnp
import pandas as pd
import pytest

from tinyprot import config as config_lib
from tinyprot.data import batch as batch_lib
from tinyprot.data import data_source, properties, vocab
from tinyprot.model import denoiser as denoiser_lib
from tinyprot.training import eval as eval_lib
from tinyprot.training import train as train_lib

_TRAIN_SEQUENCES: tuple[str, ...] = (
    "MKTLLVAGKDEFWYHRACDEFGHIKLMNPQ",
    "MKVAGKLMNPQRSTVWYACDEFGHIKLM",
    "MDEFGHIKLMNPQRSTVWYACDEFGHIKL",
    "MKKKKRRRRDDDDEEEEAAAALLLLVVVV",
    "MFFFWWWYYYGGGSSSTTTNNNQQAALL",
    "MIIILLLVVVAAACCCMMMFFFGGGSSS",
    "MDDDDDEEEEGGGGSSSSNNNNQQQQTT",
    "MKKKRRRHHHAAACCCGGGLLLIIIVVV",
)

_EVAL_SEQUENCES: tuple[str, ...] = (
    "MKTLLVAGKDEFWYHRACDEFGH",
    "MKLMNPQRSTVWYACDEFGHIKLMN",
    "MKKKKRRRRAAAAVVVVLLLLIIII",
    "MDDDDEEEEFFFFWWWWYYYYGGGG",
    "MACDEFGHIKLMNPQRSTVWYACDE",
    "MSSSSTTTTNNNNQQQQAAAALLLL",
)


def _write_synthetic_splits(
    tmp_path: pathlib.Path,
) -> tuple[
    data_source.DatasetMetadata,
    data_source.ProteinDataset,
    data_source.ProteinDataset,
]:
    train_props = [properties.compute_properties(seq) for seq in _TRAIN_SEQUENCES]
    mean = tuple(
        float(sum(row[col] for row in train_props) / len(train_props))
        for col in range(properties.NUM_CONT_PROPERTIES)
    )
    std = tuple(
        max(
            math.sqrt(sum((row[col] - mean[col]) ** 2 for row in train_props) / len(train_props)),
            1e-3,
        )
        for col in range(properties.NUM_CONT_PROPERTIES)
    )
    metadata = data_source.DatasetMetadata(
        property_stats=properties.PropertyStats(mean=mean, std=std),
        fold_families=("PF00001", "PF00002"),
        num_train=len(_TRAIN_SEQUENCES),
        num_val=len(_EVAL_SEQUENCES),
        num_test=len(_EVAL_SEQUENCES),
    )

    def _save_split(
        filename: str, seqs: tuple[str, ...], prefix: str
    ) -> data_source.ProteinDataset:
        rows = []
        for idx, seq in enumerate(seqs):
            fam_idx = idx % len(metadata.fold_families)
            pfam = metadata.fold_families[fam_idx]
            rows.append(
                {
                    "accession": f"{prefix}{idx:04d}",
                    "sequence": seq,
                    "superkingdom_id": (idx % 3) + 1,
                    "fold_family_id": data_source.FOLD_FAMILY_OFFSET + fam_idx,
                    "cluster_id": f"{prefix}_C{idx}",
                    "cluster_size": 1,
                    "all_pfam_ids": [pfam],
                }
            )
        path = tmp_path / filename
        pd.DataFrame(rows).to_parquet(path, index=False)
        return data_source.ProteinDataset(path, metadata)

    train_ds = _save_split("train.parquet", _TRAIN_SEQUENCES, "TR")
    eval_ds = _save_split("eval.parquet", _EVAL_SEQUENCES, "EV")
    return metadata, train_ds, eval_ds


def _init_tiny_variables(
    denoiser: denoiser_lib.ProteinDenoiser,
    dataset: data_source.ProteinDataset,
    *,
    pad_len: int = 64,
    seed: int = 0,
) -> dict[str, object]:
    sample_batch = batch_lib.collate_examples([dataset[0]], pad_len=pad_len)
    dummy_t = jnp.full((1,), 0.5, dtype=jnp.float32)
    variables = denoiser.init(
        jax.random.key(seed),
        tokens=sample_batch.tokens,
        seq_mask=sample_batch.seq_mask,
        lengths=sample_batch.lengths,
        t=dummy_t,
        cond_cont=sample_batch.cond_cont,
        cond_cont_mask=sample_batch.cond_cont_mask,
        cond_cat=sample_batch.cond_cat,
        training=False,
    )
    return dict(variables)


def test_evaluate_validation_tier2_metrics_and_ppl_identity(tmp_path: pathlib.Path):
    metadata, _, val_ds = _write_synthetic_splits(tmp_path)
    denoiser = denoiser_lib.ProteinDenoiser(config=config_lib.tiny_model_config())
    variables = _init_tiny_variables(denoiser, val_ds, pad_len=64, seed=7)

    sampling_cfg = config_lib.SamplingConfig(
        sampler=config_lib.SamplerType.REMDM,
        num_steps=4,
        temperature=1.0,
        cfg_scale=1.5,
        remask_rate=0.1,
    )
    metrics_dict = eval_lib.evaluate_validation(
        variables,
        denoiser,
        val_ds,
        metadata,
        config_lib.DEFAULT_NOISE_CONFIG,
        sampling_cfg,
        jax.random.key(11),
        buckets=(64,),
        batch_size=4,
        num_t_draws=2,
        num_cond_samples=4,
        num_uncond_samples=4,
    )

    required_keys = {
        "nll_cond",
        "ppl_cond",
        "nll_uncond",
        "ppl_uncond",
        "delta_nll_cond",
        "acc_t15",
        "acc_t50",
        "acc_t85",
        "inpaint_nll",
        "inpaint_acc",
        "outpaint_n_nll",
        "outpaint_n_acc",
        "outpaint_n_init_M_acc",
        "outpaint_c_nll",
        "outpaint_c_acc",
        "gen/aa_jsd_1mer",
        "gen/aa_jsd_2mer",
        "gen/init_M_rate",
        "gen/homopolymer_rate",
        "gen/low_complexity_rate",
        "gen/unique_frac",
        "gen/pw_3mer_jaccard_mean",
        "gen/pw_3mer_jaccard_p05",
        "gen/r2_mean",
        "gen/r2_gravy",
        "gen/pearson_gravy",
        "gen/mae_gravy",
    }
    assert required_keys.issubset(metrics_dict.keys())
    for key, val in metrics_dict.items():
        assert math.isfinite(val), f"Metric {key} is not finite: {val}"

    assert math.isclose(
        metrics_dict["ppl_cond"],
        math.exp(metrics_dict["nll_cond"]),
        rel_tol=1e-9,
    )
    assert math.isclose(
        metrics_dict["ppl_uncond"],
        math.exp(metrics_dict["nll_uncond"]),
        rel_tol=1e-9,
    )
    assert math.isclose(
        metrics_dict["delta_nll_cond"],
        metrics_dict["nll_uncond"] - metrics_dict["nll_cond"],
        abs_tol=1e-9,
    )
    for acc_key in (
        "acc_t15",
        "acc_t50",
        "acc_t85",
        "inpaint_acc",
        "outpaint_n_acc",
        "outpaint_n_init_M_acc",
        "outpaint_c_acc",
    ):
        assert 0.0 <= metrics_dict[acc_key] <= 1.0

    # Also accepts raw params dict (without outer {"params": ...} wrapper).
    raw_metrics = eval_lib.evaluate_validation(
        variables["params"],  # ty: ignore[invalid-argument-type]
        denoiser,
        val_ds,
        metadata,
        config_lib.DEFAULT_NOISE_CONFIG,
        sampling_cfg,
        jax.random.key(11),
        buckets=(64,),
        batch_size=4,
        num_t_draws=2,
        num_cond_samples=0,
        num_uncond_samples=0,
    )
    assert math.isclose(raw_metrics["nll_cond"], metrics_dict["nll_cond"], rel_tol=1e-6)


def test_make_val_eval_fn_evaluates_ema_params(tmp_path: pathlib.Path):
    metadata, _, val_ds = _write_synthetic_splits(tmp_path)
    model_cfg = config_lib.tiny_model_config()
    denoiser = denoiser_lib.ProteinDenoiser(config=model_cfg)
    run_cfg = config_lib.RunConfig(
        data=config_lib.DataConfig(buckets=(64,), min_seq_len=4, max_seq_len=62),
        train=config_lib.TrainConfig(model=model_cfg, warmup_steps=1, decay_steps=4),
        sampling=config_lib.SamplingConfig(num_steps=3),
        output_dir=tmp_path / "runs",
        batch_size=2,
        eval_batch_size=4,
        num_steps=2,
        val_num_t_draws=2,
        val_num_samples=4,
    )

    sample_batch = batch_lib.collate_examples([val_ds[0]], pad_len=64)
    state = train_lib.init_train_state(jax.random.key(3), denoiser, run_cfg.train, sample_batch)
    # Perturb active params strongly while leaving ema_params untouched.
    perturbed_params = jax.tree_util.tree_map(lambda leaf: leaf + jnp.float32(5.0), state.params)
    diverged_state = train_lib.TrainState(
        step=state.step,
        params=perturbed_params,
        ema_params=state.ema_params,
        opt_state=state.opt_state,
        rng=state.rng,
    )

    eval_fn = eval_lib.make_val_eval_fn(denoiser, run_cfg, metadata)
    rng = jax.random.key(99)
    via_callback = eval_fn(diverged_state, val_ds, rng)
    direct_ema = eval_lib.evaluate_validation(
        state.ema_params,
        denoiser,
        val_ds,
        metadata,
        run_cfg.train.noise,
        run_cfg.sampling,
        rng,
        buckets=run_cfg.data.buckets,
        batch_size=run_cfg.eval_batch_size,
        num_t_draws=run_cfg.val_num_t_draws,
        num_cond_samples=2,
        num_uncond_samples=2,
    )
    direct_active = eval_lib.evaluate_validation(
        perturbed_params,
        denoiser,
        val_ds,
        metadata,
        run_cfg.train.noise,
        run_cfg.sampling,
        rng,
        buckets=run_cfg.data.buckets,
        batch_size=run_cfg.eval_batch_size,
        num_t_draws=run_cfg.val_num_t_draws,
        num_cond_samples=0,
        num_uncond_samples=0,
    )
    assert math.isclose(via_callback["nll_cond"], direct_ema["nll_cond"], rel_tol=1e-6)
    assert not math.isclose(via_callback["nll_cond"], direct_active["nll_cond"], rel_tol=1e-2)


def test_evaluate_test_tier3_attribution_retrieval_and_diversity(tmp_path: pathlib.Path):
    metadata, train_ds, test_ds = _write_synthetic_splits(tmp_path)
    denoiser = denoiser_lib.ProteinDenoiser(config=config_lib.tiny_model_config())
    variables = _init_tiny_variables(denoiser, test_ds, pad_len=64, seed=13)

    sampling_cfg = config_lib.SamplingConfig(
        sampler=config_lib.SamplerType.REMDM,
        num_steps=4,
        temperature=1.0,
        cfg_scale=1.5,
        remask_rate=0.1,
    )
    results = eval_lib.evaluate_test(
        variables,
        denoiser,
        test_ds,
        metadata,
        config_lib.DEFAULT_NOISE_CONFIG,
        sampling_cfg,
        jax.random.key(21),
        buckets=(64,),
        batch_size=4,
        train_dataset=train_ds,
        num_t_draws=2,
        num_cond_samples=4,
        num_uncond_samples=4,
        inpaint_fracs=(0.15, 0.30, 0.50),
        run_retrieval=True,
        run_diversity=True,
        family_samples_per_family=2,
        num_inpaint_samples=3,
        num_within_cond_targets=2,
        within_cond_k=3,
        retrieval_cpus=1,
    )

    required_keys = {
        # Attribution
        "nll_uncond",
        "ppl_uncond",
        "nll_physchem_only",
        "ppl_physchem_only",
        "delta_nll_physchem",
        "nll_family_only",
        "ppl_family_only",
        "delta_nll_family",
        "nll_full_cond",
        "ppl_full_cond",
        "delta_nll_full_cond",
        # Multi-fraction spans
        "inpaint_15_nll",
        "inpaint_15_acc",
        "outpaint_n_30_nll",
        "outpaint_n_30_acc",
        "outpaint_n_30_init_M_acc",
        "outpaint_c_50_nll",
        "outpaint_c_50_acc",
        # Generation health & fidelity
        "gen/aa_jsd_1mer",
        "gen/aa_jsd_2mer",
        "gen/r2_mean",
        # pyhmmer novelty & family retrieval
        "novelty/exact_match_rate",
        "novelty/median_nn_id",
        "novelty/p95_nn_id",
        "novelty/max_nn_id",
        "novelty/hit_rate_e1e3",
        "retrieval/family_top1_acc",
        "retrieval/family_top5_acc",
        "retrieval/novel_family_top1_acc",
        "retrieval/superkingdom_top1_acc",
        # Inpaint / outpaint sampling continuity
        "inpaint_sample/clamp_integrity",
        "inpaint_sample/inpaint_clamp_integrity",
        "inpaint_sample/outpaint_n_clamp_integrity",
        "inpaint_sample/outpaint_c_clamp_integrity",
        "inpaint_sample/span_recovery_id",
        "inpaint_sample/junction_2mer_jsd",
        "inpaint_sample/family_retention_acc",
        # pyopal global & within-condition diversity + positional entropy
        "diversity/global_pw_id_mean",
        "diversity/global_pw_id_p95",
        "diversity/effective_50id_cluster_ratio",
        "diversity/within_cond_pw_id_mean",
        "diversity/within_inpaint_pos_entropy",
    }
    assert required_keys.issubset(results.keys())
    for key, val in results.items():
        assert math.isfinite(val), f"Tier 3 metric {key} is not finite: {val}"

    for mode_suffix in ("uncond", "physchem_only", "family_only", "full_cond"):
        assert math.isclose(
            results[f"ppl_{mode_suffix}"],
            math.exp(results[f"nll_{mode_suffix}"]),
            rel_tol=1e-9,
        )
    assert math.isclose(
        results["delta_nll_physchem"],
        results["nll_uncond"] - results["nll_physchem_only"],
        abs_tol=1e-9,
    )
    assert math.isclose(
        results["delta_nll_family"],
        results["nll_uncond"] - results["nll_family_only"],
        abs_tol=1e-9,
    )
    assert math.isclose(
        results["delta_nll_full_cond"],
        results["nll_uncond"] - results["nll_full_cond"],
        abs_tol=1e-9,
    )

    assert results["inpaint_sample/clamp_integrity"] == 1.0
    assert results["inpaint_sample/inpaint_clamp_integrity"] == 1.0
    assert results["inpaint_sample/outpaint_n_clamp_integrity"] == 1.0
    assert results["inpaint_sample/outpaint_c_clamp_integrity"] == 1.0
    assert results["diversity/within_inpaint_pos_entropy"] >= 0.0


def test_evaluate_validation_invalid_args(tmp_path: pathlib.Path):
    metadata, _, val_ds = _write_synthetic_splits(tmp_path)
    denoiser = denoiser_lib.ProteinDenoiser(config=config_lib.tiny_model_config())
    variables = _init_tiny_variables(denoiser, val_ds, pad_len=64, seed=1)

    with pytest.raises(ValueError, match="num_t_draws must be positive"):
        eval_lib.evaluate_validation(
            variables,
            denoiser,
            val_ds,
            metadata,
            config_lib.DEFAULT_NOISE_CONFIG,
            config_lib.SamplingConfig(num_steps=2),
            jax.random.key(0),
            buckets=(64,),
            batch_size=2,
            num_t_draws=0,
        )


def test_outpaint_n_init_met_acc_excludes_non_met_first_residues(tmp_path: pathlib.Path):
    metadata, _, _ = _write_synthetic_splits(tmp_path)
    denoiser = denoiser_lib.ProteinDenoiser(config=config_lib.tiny_model_config())

    def _build_ds(filename: str, seqs: tuple[str, ...]) -> data_source.ProteinDataset:
        rows = [
            {
                "accession": f"S{idx:03d}",
                "sequence": seq,
                "superkingdom_id": 1,
                "fold_family_id": data_source.FOLD_FAMILY_OFFSET,
                "cluster_id": f"C{idx}",
                "cluster_size": 1,
                "all_pfam_ids": ["PF00001"],
            }
            for idx, seq in enumerate(seqs)
        ]
        path = tmp_path / filename
        pd.DataFrame(rows).to_parquet(path, index=False)
        return data_source.ProteinDataset(path, metadata)

    met_seqs = ("MKTLLVAGKDEFWYHRACDEFGH", "MKLMNPQRSTVWYACDEFGHIKL")
    non_met_seqs = ("AKTLLVAGKDEFWYHRACDEFGH", "GGLMNPQRSTVWYACDEFGHIKL")
    ds_non_met = _build_ds("non_met.parquet", non_met_seqs)
    ds_mixed = _build_ds("mixed.parquet", met_seqs + non_met_seqs)

    variables = _init_tiny_variables(denoiser, ds_mixed, pad_len=64, seed=5)
    # Force logits to strongly favor 'A' (index 0) at every position so non-M sequences
    # get pos-1 right while M-starting sequences get pos-1 wrong (0.0 vs 0.5 if unfiltered).
    bias_to_a = jax.tree_util.tree_map(jnp.zeros_like, variables)
    head_params = bias_to_a["params"]["head"]
    head_params["logits_proj"]["bias"] = jnp.array([10.0, *([0.0] * 19)], dtype=jnp.float32)

    # Also force logits to favor 'M' (index 10) to verify mixed == 1.0 while non-M == 0.0.
    bias_to_m = jax.tree_util.tree_map(jnp.zeros_like, variables)
    m_bias = [0.0] * vocab.NUM_AA
    m_bias[vocab.AA_TO_ID["M"]] = 10.0
    bias_to_m["params"]["head"]["logits_proj"]["bias"] = jnp.array(m_bias, dtype=jnp.float32)

    sampling_cfg = config_lib.SamplingConfig(num_steps=2)
    non_met_res = eval_lib.evaluate_validation(
        bias_to_a,
        denoiser,
        ds_non_met,
        metadata,
        config_lib.DEFAULT_NOISE_CONFIG,
        sampling_cfg,
        jax.random.key(0),
        buckets=(64,),
        batch_size=4,
        num_t_draws=1,
        num_cond_samples=0,
        num_uncond_samples=0,
    )
    assert non_met_res["outpaint_n_init_M_acc"] == 0.0

    mixed_a_res = eval_lib.evaluate_validation(
        bias_to_a,
        denoiser,
        ds_mixed,
        metadata,
        config_lib.DEFAULT_NOISE_CONFIG,
        sampling_cfg,
        jax.random.key(0),
        buckets=(64,),
        batch_size=4,
        num_t_draws=1,
        num_cond_samples=0,
        num_uncond_samples=0,
    )
    mixed_m_res = eval_lib.evaluate_validation(
        bias_to_m,
        denoiser,
        ds_mixed,
        metadata,
        config_lib.DEFAULT_NOISE_CONFIG,
        sampling_cfg,
        jax.random.key(0),
        buckets=(64,),
        batch_size=4,
        num_t_draws=1,
        num_cond_samples=0,
        num_uncond_samples=0,
    )
    assert mixed_a_res["outpaint_n_init_M_acc"] == 0.0
    assert mixed_m_res["outpaint_n_init_M_acc"] == 1.0


def test_evaluate_test_retrieval_errors_decoupled_inpaint_and_bucket_cap(
    tmp_path: pathlib.Path,
):
    metadata, _, test_ds = _write_synthetic_splits(tmp_path)
    denoiser = denoiser_lib.ProteinDenoiser(config=config_lib.tiny_model_config())
    variables = _init_tiny_variables(denoiser, test_ds, pad_len=32, seed=9)
    sampling_cfg = config_lib.SamplingConfig(num_steps=2)

    # 1. run_retrieval=True without train_dataset raises explicit ValueError.
    with pytest.raises(ValueError, match="train_dataset must be provided"):
        eval_lib.evaluate_test(
            variables,
            denoiser,
            test_ds,
            metadata,
            config_lib.DEFAULT_NOISE_CONFIG,
            sampling_cfg,
            jax.random.key(0),
            buckets=(32,),
            batch_size=4,
            train_dataset=None,
            run_retrieval=True,
        )

    # 2. run_retrieval=False still computes inpaint_sample continuity without family_retention_acc.
    no_ret = eval_lib.evaluate_test(
        variables,
        denoiser,
        test_ds,
        metadata,
        config_lib.DEFAULT_NOISE_CONFIG,
        sampling_cfg,
        jax.random.key(1),
        buckets=(32,),
        batch_size=4,
        train_dataset=None,
        num_t_draws=1,
        num_cond_samples=2,
        num_uncond_samples=2,
        inpaint_fracs=(0.30,),
        run_retrieval=False,
        run_diversity=False,
        num_inpaint_samples=2,
    )
    assert no_ret["inpaint_sample/clamp_integrity"] == 1.0
    assert "inpaint_sample/span_recovery_id" in no_ret
    assert "inpaint_sample/junction_2mer_jsd" in no_ret
    assert "inpaint_sample/family_retention_acc" not in no_ret
    assert not any(k.startswith(("novelty/", "retrieval/")) for k in no_ret)

    # 3. train_dataset sequences longer than buckets[-1] - 2 are safely capped in family retrieval.
    long_train_rows = [
        {
            "accession": f"LT{idx:03d}",
            "sequence": "MKTLLVAGKDEFWYHRACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQ",
            "superkingdom_id": 1,
            "fold_family_id": data_source.FOLD_FAMILY_OFFSET + (idx % 2),
            "cluster_id": f"LC{idx}",
            "cluster_size": 1,
            "all_pfam_ids": [metadata.fold_families[idx % 2]],
        }
        for idx in range(4)
    ]
    long_train_path = tmp_path / "long_train.parquet"
    pd.DataFrame(long_train_rows).to_parquet(long_train_path, index=False)
    long_train_ds = data_source.ProteinDataset(long_train_path, metadata)

    capped_res = eval_lib.evaluate_test(
        variables,
        denoiser,
        test_ds,
        metadata,
        config_lib.DEFAULT_NOISE_CONFIG,
        sampling_cfg,
        jax.random.key(2),
        buckets=(32,),
        batch_size=4,
        train_dataset=long_train_ds,
        num_t_draws=1,
        num_cond_samples=0,
        num_uncond_samples=0,
        inpaint_fracs=(0.30,),
        run_retrieval=True,
        run_diversity=False,
        family_samples_per_family=1,
        num_inpaint_samples=0,
    )
    assert "retrieval/family_top1_acc" in capped_res
    assert math.isfinite(capped_res["retrieval/family_top1_acc"])
