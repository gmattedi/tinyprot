"""Unit and integration tests for Tier 2 validation and Tier 3 test evaluation."""

from collections.abc import Mapping
import math
import pathlib
from typing import Any, Final

import immutabledict
import jax
import jax.numpy as jnp
import pytest

from tinyprot import config as config_lib
from tinyprot.data import batch as batch_lib
from tinyprot.data import data_source, vocab
from tinyprot.model import denoiser as denoiser_lib
from tinyprot.training import eval as eval_lib
from tinyprot.training import test_utils
from tinyprot.training import train as train_lib

_FAST_SAMPLING: Final = config_lib.SamplingConfig(
    sampler=config_lib.SamplerType.REMDM,
    num_steps=4,
    temperature=1.0,
    cfg_scale=1.5,
    remask_rate=0.1,
)


def _run_val(
    params: Mapping[str, Any],
    denoiser: denoiser_lib.ProteinDenoiser,
    val_ds: data_source.ProteinDataset,
    metadata: data_source.DatasetMetadata,
    *,
    sampling_cfg: config_lib.SamplingConfig = _FAST_SAMPLING,
    seed: int = 11,
    num_t_draws: int = 2,
    num_cond_samples: int = 0,
    num_uncond_samples: int = 0,
) -> immutabledict.immutabledict[str, float]:
    return eval_lib.evaluate_validation(
        params,
        denoiser,
        val_ds,
        metadata,
        config_lib.DEFAULT_NOISE_CONFIG,
        sampling_cfg,
        jax.random.key(seed),
        buckets=(64,),
        batch_size=4,
        num_t_draws=num_t_draws,
        num_cond_samples=num_cond_samples,
        num_uncond_samples=num_uncond_samples,
    )


def _run_test(
    params: Mapping[str, Any],
    denoiser: denoiser_lib.ProteinDenoiser,
    test_ds: data_source.ProteinDataset,
    metadata: data_source.DatasetMetadata,
    *,
    train_dataset: data_source.ProteinDataset | None = None,
    sampling_cfg: config_lib.SamplingConfig = _FAST_SAMPLING,
    seed: int = 21,
    buckets: tuple[int, ...] = (64,),
    num_t_draws: int = 1,
    num_cond_samples: int = 0,
    num_uncond_samples: int = 0,
    inpaint_fracs: tuple[float, ...] = (0.30,),
    run_retrieval: bool = False,
    run_diversity: bool = False,
    family_samples_per_family: int = 1,
    num_inpaint_samples: int = 0,
) -> immutabledict.immutabledict[str, float]:
    return eval_lib.evaluate_test(
        params,
        denoiser,
        test_ds,
        metadata,
        config_lib.DEFAULT_NOISE_CONFIG,
        sampling_cfg,
        jax.random.key(seed),
        buckets=buckets,
        batch_size=4,
        train_dataset=train_dataset,
        num_t_draws=num_t_draws,
        num_cond_samples=num_cond_samples,
        num_uncond_samples=num_uncond_samples,
        inpaint_fracs=inpaint_fracs,
        run_retrieval=run_retrieval,
        run_diversity=run_diversity,
        family_samples_per_family=family_samples_per_family,
        num_inpaint_samples=num_inpaint_samples,
        num_within_cond_targets=2,
        within_cond_k=3,
        retrieval_cpus=1,
    )


def _bias_logits_to_aa(variables: Mapping[str, Any], aa: str) -> dict[str, Any]:
    biased = jax.tree_util.tree_map(jnp.zeros_like, dict(variables))
    bias = [0.0] * vocab.NUM_AA
    bias[vocab.AA_TO_ID[aa]] = 10.0
    biased["params"]["head"]["logits_proj"]["bias"] = jnp.array(bias, dtype=jnp.float32)
    return biased


def test_evaluate_validation_tier2_metrics_and_ppl_identity(tmp_path: pathlib.Path):
    metadata, _, val_ds = test_utils.make_synthetic_splits(tmp_path)
    denoiser = denoiser_lib.ProteinDenoiser(config=config_lib.tiny_model_config())
    variables = test_utils.init_denoiser_variables(denoiser, val_ds, pad_len=64, seed=7)

    metrics_dict = _run_val(
        variables, denoiser, val_ds, metadata, num_cond_samples=4, num_uncond_samples=4
    )

    required_keys = (
        {"nll_cond", "ppl_cond", "nll_uncond", "ppl_uncond", "delta_nll_cond"}
        | {"acc_t15", "acc_t50", "acc_t85", "inpaint_nll", "inpaint_acc"}
        | {"outpaint_n_nll", "outpaint_n_acc", "outpaint_n_init_M_acc"}
        | {"outpaint_c_nll", "outpaint_c_acc", "gen/aa_jsd_1mer", "gen/aa_jsd_2mer"}
        | {"gen/init_M_rate", "gen/homopolymer_rate", "gen/low_complexity_rate"}
        | {
            "gen/unique_frac",
            "gen/pw_3mer_jaccard_mean",
            "gen/pw_3mer_jaccard_p05",
            "gen/distinct_3mer_ratio",
        }
        | {"gen/r2_mean", "gen/r2_gravy", "gen/pearson_gravy", "gen/mae_gravy"}
    )
    assert required_keys.issubset(metrics_dict.keys())
    assert all(math.isfinite(val) for val in metrics_dict.values())

    for suffix in ("cond", "uncond"):
        assert math.isclose(
            metrics_dict[f"ppl_{suffix}"], math.exp(metrics_dict[f"nll_{suffix}"]), rel_tol=1e-9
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
    raw_metrics = _run_val(variables["params"], denoiser, val_ds, metadata)
    assert math.isclose(raw_metrics["nll_cond"], metrics_dict["nll_cond"], rel_tol=1e-6)


def test_make_val_eval_fn_evaluates_ema_params(tmp_path: pathlib.Path):
    metadata, _, val_ds = test_utils.make_synthetic_splits(tmp_path)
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
    perturbed_params = jax.tree_util.tree_map(lambda leaf: leaf + jnp.float32(5.0), state.params)
    diverged_state = train_lib.TrainState(
        step=state.step,
        params=perturbed_params,
        ema_params=state.ema_params,
        opt_state=state.opt_state,
        rng=state.rng,
    )

    eval_fn = eval_lib.make_val_eval_fn(denoiser, run_cfg, metadata)
    via_callback = eval_fn(diverged_state, val_ds, jax.random.key(99))
    direct_ema = _run_val(
        state.ema_params,
        denoiser,
        val_ds,
        metadata,
        sampling_cfg=run_cfg.sampling,
        seed=99,
        num_cond_samples=2,
        num_uncond_samples=2,
    )
    direct_active = _run_val(
        perturbed_params, denoiser, val_ds, metadata, sampling_cfg=run_cfg.sampling, seed=99
    )
    assert math.isclose(via_callback["nll_cond"], direct_ema["nll_cond"], rel_tol=1e-6)
    assert not math.isclose(via_callback["nll_cond"], direct_active["nll_cond"], rel_tol=1e-2)


def test_evaluate_test_tier3_attribution_retrieval_and_diversity(tmp_path: pathlib.Path):
    metadata, train_ds, test_ds = test_utils.make_synthetic_splits(tmp_path)
    denoiser = denoiser_lib.ProteinDenoiser(config=config_lib.tiny_model_config())
    variables = test_utils.init_denoiser_variables(denoiser, test_ds, pad_len=64, seed=13)

    results = _run_test(
        variables,
        denoiser,
        test_ds,
        metadata,
        train_dataset=train_ds,
        num_t_draws=2,
        num_cond_samples=4,
        num_uncond_samples=4,
        inpaint_fracs=(0.15, 0.30, 0.50),
        run_retrieval=True,
        run_diversity=True,
        family_samples_per_family=2,
        num_inpaint_samples=3,
    )

    required_keys = (
        {"nll_uncond", "ppl_uncond", "nll_physchem_only", "ppl_physchem_only"}
        | {"delta_nll_physchem", "nll_family_only", "ppl_family_only", "delta_nll_family"}
        | {"nll_full_cond", "ppl_full_cond", "delta_nll_full_cond"}
        | {"inpaint_15_nll", "inpaint_15_acc", "outpaint_n_30_nll", "outpaint_n_30_acc"}
        | {"outpaint_n_30_init_M_acc", "outpaint_c_50_nll", "outpaint_c_50_acc"}
        | {"gen/aa_jsd_1mer", "gen/aa_jsd_2mer", "gen/r2_mean"}
        | {"novelty/exact_match_rate", "novelty/median_nn_id", "novelty/p95_nn_id"}
        | {"novelty/max_nn_id", "novelty/hit_rate_e1e3"}
        | {
            "novelty_uncond/exact_match_rate",
            "novelty_uncond/median_nn_id",
            "novelty_uncond/p95_nn_id",
            "novelty_uncond/max_nn_id",
            "novelty_uncond/hit_rate_e1e3",
        }
        | {
            "novelty_cond/exact_match_rate",
            "novelty_cond/median_nn_id",
            "novelty_cond/p95_nn_id",
            "novelty_cond/max_nn_id",
            "novelty_cond/hit_rate_e1e3",
        }
        | {"retrieval/family_top1_acc", "retrieval/family_top5_acc"}
        | {"retrieval/novel_family_top1_acc", "retrieval/superkingdom_top1_acc"}
        | {"inpaint_sample/clamp_integrity", "inpaint_sample/inpaint_clamp_integrity"}
        | {"inpaint_sample/outpaint_n_clamp_integrity", "inpaint_sample/outpaint_c_clamp_integrity"}
        | {"inpaint_sample/span_recovery_id", "inpaint_sample/junction_2mer_jsd"}
        | {"inpaint_sample/family_retention_acc"}
        | {"diversity/global_pw_id_mean", "diversity/global_pw_id_p95"}
        | {"diversity/effective_50id_cluster_ratio", "diversity/within_cond_pw_id_mean"}
        | {"diversity/within_inpaint_pos_entropy"}
    )
    assert required_keys.issubset(results.keys())
    assert all(math.isfinite(val) for val in results.values())

    for mode_suffix in ("uncond", "physchem_only", "family_only", "full_cond"):
        assert math.isclose(
            results[f"ppl_{mode_suffix}"], math.exp(results[f"nll_{mode_suffix}"]), rel_tol=1e-9
        )
    for delta_key, nll_key in (
        ("delta_nll_physchem", "nll_physchem_only"),
        ("delta_nll_family", "nll_family_only"),
        ("delta_nll_full_cond", "nll_full_cond"),
    ):
        assert math.isclose(
            results[delta_key], results["nll_uncond"] - results[nll_key], abs_tol=1e-9
        )

    for clamp_key in (
        "inpaint_sample/clamp_integrity",
        "inpaint_sample/inpaint_clamp_integrity",
        "inpaint_sample/outpaint_n_clamp_integrity",
        "inpaint_sample/outpaint_c_clamp_integrity",
    ):
        assert results[clamp_key] == 1.0
    assert results["diversity/within_inpaint_pos_entropy"] >= 0.0


@pytest.mark.parametrize(
    ("num_t_draws", "num_cond_samples", "num_uncond_samples", "match"),
    (
        (0, 0, 0, "num_t_draws must be positive"),
        (1, -1, 0, "must be non-negative"),
        (1, 0, -1, "must be non-negative"),
    ),
)
def test_evaluate_validation_invalid_args(
    tmp_path: pathlib.Path,
    num_t_draws: int,
    num_cond_samples: int,
    num_uncond_samples: int,
    match: str,
):
    metadata, _, val_ds = test_utils.make_synthetic_splits(tmp_path)
    denoiser = denoiser_lib.ProteinDenoiser(config=config_lib.tiny_model_config())
    variables = test_utils.init_denoiser_variables(denoiser, val_ds, pad_len=64, seed=1)

    with pytest.raises(ValueError, match=match):
        _run_val(
            variables,
            denoiser,
            val_ds,
            metadata,
            sampling_cfg=config_lib.SamplingConfig(num_steps=2),
            seed=0,
            num_t_draws=num_t_draws,
            num_cond_samples=num_cond_samples,
            num_uncond_samples=num_uncond_samples,
        )


@pytest.mark.parametrize(
    ("bias_aa", "include_met", "expected"),
    (
        ("A", False, 0.0),
        ("A", True, 0.0),
        ("M", True, 1.0),
    ),
)
def test_outpaint_n_init_met_acc_excludes_non_met_first_residues(
    tmp_path: pathlib.Path,
    bias_aa: str,
    *,
    include_met: bool,
    expected: float,
):
    metadata, _, _ = test_utils.make_synthetic_splits(tmp_path)
    denoiser = denoiser_lib.ProteinDenoiser(config=config_lib.tiny_model_config())
    non_met_seqs = ("AKTLLVAGKDEFWYHRACDEFGH", "GGLMNPQRSTVWYACDEFGHIKL")
    seqs = (
        ("MKTLLVAGKDEFWYHRACDEFGH", "MKLMNPQRSTVWYACDEFGHIKL", *non_met_seqs)
        if include_met
        else non_met_seqs
    )
    ds = data_source.ProteinDataset(
        test_utils.write_parquet_split(tmp_path / "split.parquet", seqs), metadata
    )
    variables = test_utils.init_denoiser_variables(denoiser, ds, pad_len=64, seed=5)
    biased = _bias_logits_to_aa(variables, bias_aa)
    res = _run_val(
        biased,
        denoiser,
        ds,
        metadata,
        sampling_cfg=config_lib.SamplingConfig(num_steps=2),
        seed=0,
        num_t_draws=1,
    )
    assert res["outpaint_n_init_M_acc"] == expected


def test_evaluate_test_retrieval_errors_decoupled_inpaint_and_bucket_cap(tmp_path: pathlib.Path):
    metadata, _, test_ds = test_utils.make_synthetic_splits(tmp_path)
    denoiser = denoiser_lib.ProteinDenoiser(config=config_lib.tiny_model_config())
    variables = test_utils.init_denoiser_variables(denoiser, test_ds, pad_len=32, seed=9)
    sampling_cfg = config_lib.SamplingConfig(num_steps=2)

    # 1. run_retrieval=True without train_dataset raises explicit ValueError.
    with pytest.raises(ValueError, match="train_dataset must be provided"):
        _run_test(
            variables,
            denoiser,
            test_ds,
            metadata,
            sampling_cfg=sampling_cfg,
            seed=0,
            buckets=(32,),
            run_retrieval=True,
        )

    # 2. run_retrieval=False still computes inpaint_sample continuity without family_retention_acc.
    no_ret = _run_test(
        variables,
        denoiser,
        test_ds,
        metadata,
        sampling_cfg=sampling_cfg,
        seed=1,
        buckets=(32,),
        num_cond_samples=2,
        num_uncond_samples=2,
        num_inpaint_samples=2,
    )
    assert no_ret["inpaint_sample/clamp_integrity"] == 1.0
    assert {"inpaint_sample/span_recovery_id", "inpaint_sample/junction_2mer_jsd"}.issubset(
        no_ret.keys()
    )
    assert "inpaint_sample/family_retention_acc" not in no_ret
    assert not any(
        k.startswith(("novelty/", "novelty_uncond/", "novelty_cond/", "retrieval/")) for k in no_ret
    )

    # 3. train_dataset sequences longer than buckets[-1] - 2 are safely capped in family retrieval.
    long_train_ds = data_source.ProteinDataset(
        test_utils.write_parquet_split(
            tmp_path / "long_train.parquet",
            ("MKTLLVAGKDEFWYHRACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQ",) * 4,
            fold_families=metadata.fold_families,
            prefix="LT",
        ),
        metadata,
    )
    capped_res = _run_test(
        variables,
        denoiser,
        test_ds,
        metadata,
        train_dataset=long_train_ds,
        sampling_cfg=sampling_cfg,
        seed=2,
        buckets=(32,),
        run_retrieval=True,
    )
    assert math.isfinite(capped_res["retrieval/family_top1_acc"])


def test_evaluate_test_skips_superkingdom_retrieval_when_disabled(tmp_path: pathlib.Path):
    metadata, train_ds, test_ds = test_utils.make_synthetic_splits(tmp_path)
    base_cfg = config_lib.tiny_model_config()
    no_sk_cfg = base_cfg.model_copy(
        update={"featurizer": base_cfg.featurizer.model_copy(update={"num_superkingdoms": 0})}
    )
    denoiser = denoiser_lib.ProteinDenoiser(config=no_sk_cfg)
    variables = test_utils.init_denoiser_variables(denoiser, test_ds, pad_len=64, seed=17)

    results = _run_test(
        variables,
        denoiser,
        test_ds,
        metadata,
        train_dataset=train_ds,
        run_retrieval=True,
        run_diversity=False,
        family_samples_per_family=1,
    )
    assert math.isfinite(results["retrieval/family_top1_acc"])
    assert "retrieval/superkingdom_top1_acc" not in results
