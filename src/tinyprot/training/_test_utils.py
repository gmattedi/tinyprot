"""Shared private test fixtures and synthetic dataset builders for training/eval tests."""

from collections.abc import Sequence
import pathlib
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from tinyprot import config as config_lib
from tinyprot.data import batch as batch_lib
from tinyprot.data import data_source, properties, vocab
from tinyprot.model import denoiser as denoiser_lib

DEFAULT_FOLD_FAMILIES: Final[tuple[str, ...]] = ("PF00001", "PF00002")

TRAIN_SEQUENCES: Final[tuple[str, ...]] = (
    "MKTLLVAGKDEFWYHRACDEFGHIKLMNPQ",
    "MKVAGKLMNPQRSTVWYACDEFGHIKLM",
    "MDEFGHIKLMNPQRSTVWYACDEFGHIKL",
    "MKKKKRRRRDDDDEEEEAAAALLLLVVVV",
    "MFFFWWWYYYGGGSSSTTTNNNQQAALL",
    "MIIILLLVVVAAACCCMMMFFFGGGSSS",
    "MDDDDDEEEEGGGGSSSSNNNNQQQQTT",
    "MKKKRRRHHHAAACCCGGGLLLIIIVVV",
)

EVAL_SEQUENCES: Final[tuple[str, ...]] = (
    "MKTLLVAGKDEFWYHRACDEFGH",
    "MKLMNPQRSTVWYACDEFGHIKLMN",
    "MKKKKRRRRAAAAVVVVLLLLIIII",
    "MDDDDEEEEFFFFWWWWYYYYGGGG",
    "MACDEFGHIKLMNPQRSTVWYACDE",
    "MSSSSTTTTNNNNQQQQAAAALLLL",
)

_MIN_PROP_STD: Final[float] = 1e-3
_LONG_BATCH_PAD_THRESHOLD: Final[int] = 20
_NUM_NON_NULL_SUPERKINGDOMS: Final[int] = 3


def micro_model_config(*, max_seq_len: int = 32) -> config_lib.ModelConfig:
    """Builds a minimal fast float32 ``ModelConfig`` for CPU tests."""
    return config_lib.ModelConfig(
        featurizer=config_lib.FeaturizerConfig(
            hidden_dim=32, time_embed_dim=16, num_superkingdoms=5, num_fold_families=8
        ),
        trunk=config_lib.TrunkConfig(
            hidden_dim=32,
            num_layers=1,
            num_heads=2,
            mlp_dim=64,
            max_seq_len=max_seq_len,
            use_bf16=False,
            attention_impl="xla",
        ),
    )


def micro_train_config(
    *,
    max_seq_len: int = 32,
    warmup_steps: int = 3,
    decay_steps: int = 10,
    ema_decay: float = 0.8,
) -> config_lib.TrainConfig:
    """Builds a minimal ``TrainConfig`` paired with ``micro_model_config``."""
    return config_lib.TrainConfig(
        model=micro_model_config(max_seq_len=max_seq_len),
        learning_rate=1e-3,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        min_learning_rate=1e-5,
        weight_decay=1e-2,
        max_grad_norm=1.0,
        ema_decay=ema_decay,
    )


def make_sample_batch(pad_len: int = 16) -> batch_lib.ProteinBatch:
    """Builds a deterministic two-example ``ProteinBatch`` padded to ``pad_len``."""
    seq_short = "MKTLLVAGK"
    seq_long = "MKTLLVAGKDEFWYHR" if pad_len >= _LONG_BATCH_PAD_THRESHOLD else "ACDEFGHIKL"
    examples = [
        batch_lib.ProteinExample(
            tokens=vocab.encode_sequence(seq_short),
            cond_cont=np.array([0.2, -0.4, 0.5, 0.1, -0.3, 0.6], dtype=np.float32),
            cond_cont_mask=np.ones(properties.NUM_CONT_PROPERTIES, dtype=bool),
            cond_cat=np.array([1, 2], dtype=np.int32),
        ),
        batch_lib.ProteinExample(
            tokens=vocab.encode_sequence(seq_long),
            cond_cont=np.array([-0.1, 0.3, -0.2, 0.4, 0.5, -0.6], dtype=np.float32),
            cond_cont_mask=np.array([True, True, False, True, True, True], dtype=bool),
            cond_cat=np.array([2, 3], dtype=np.int32),
        ),
    ]
    return batch_lib.collate_examples(examples, pad_len=pad_len)


def init_denoiser_variables(
    denoiser: denoiser_lib.ProteinDenoiser,
    dataset: data_source.ProteinDataset,
    *,
    pad_len: int = 64,
    seed: int = 0,
) -> dict[str, Any]:
    """Initializes ``denoiser`` variable dict from the first example of ``dataset``."""
    sample_batch = batch_lib.collate_examples([dataset[0]], pad_len=pad_len)
    variables = denoiser.init(
        jax.random.key(seed),
        tokens=sample_batch.tokens,
        seq_mask=sample_batch.seq_mask,
        lengths=sample_batch.lengths,
        t=jnp.full((1,), 0.5, dtype=jnp.float32),
        cond_cont=sample_batch.cond_cont,
        cond_cont_mask=sample_batch.cond_cont_mask,
        cond_cat=sample_batch.cond_cat,
        training=False,
    )
    return dict(variables)


def build_metadata(
    train_sequences: Sequence[str],
    *,
    num_val: int,
    num_test: int,
    fold_families: tuple[str, ...] = DEFAULT_FOLD_FAMILIES,
) -> data_source.DatasetMetadata:
    """Computes ``DatasetMetadata`` with real property stats from ``train_sequences``."""
    prop_matrix = np.stack([properties.compute_properties(seq) for seq in train_sequences], axis=0)
    mean = tuple(float(x) for x in np.mean(prop_matrix, axis=0).tolist())
    std = tuple(max(float(x), _MIN_PROP_STD) for x in np.std(prop_matrix, axis=0).tolist())
    return data_source.DatasetMetadata(
        property_stats=properties.PropertyStats(mean=mean, std=std),
        fold_families=fold_families,
        num_train=len(train_sequences),
        num_val=num_val,
        num_test=num_test,
    )


def write_parquet_split(
    path: pathlib.Path,
    sequences: Sequence[str],
    *,
    fold_families: Sequence[str] = DEFAULT_FOLD_FAMILIES,
    prefix: str = "S",
) -> pathlib.Path:
    """Writes a synthetic protein split Parquet file matching ``ProteinDataset`` schema."""
    rows = [
        {
            "accession": f"{prefix}{idx:04d}",
            "sequence": seq,
            "superkingdom_id": (idx % _NUM_NON_NULL_SUPERKINGDOMS) + 1,
            "fold_family_id": data_source.FOLD_FAMILY_OFFSET + (idx % len(fold_families)),
            "cluster_id": f"{prefix}_C{idx}",
            "cluster_size": 1,
            "all_pfam_ids": [fold_families[idx % len(fold_families)]],
        }
        for idx, seq in enumerate(sequences)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def create_synthetic_data_dir(
    tmp_path: pathlib.Path,
    *,
    train_seqs: Sequence[str] = TRAIN_SEQUENCES,
    eval_seqs: Sequence[str] = EVAL_SEQUENCES,
    buckets: tuple[int, ...] = (64,),
) -> tuple[config_lib.DataConfig, data_source.DatasetMetadata]:
    """Writes synthetic train/val/test Parquet splits and ``metadata.json`` under ``tmp_path``."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    metadata = build_metadata(train_seqs, num_val=len(eval_seqs), num_test=len(eval_seqs))
    metadata_path = data_dir / "metadata.json"
    metadata.save_json(metadata_path)

    fams = metadata.fold_families
    train_path = write_parquet_split(
        data_dir / "train.parquet", train_seqs, fold_families=fams, prefix="TR"
    )
    val_path = write_parquet_split(
        data_dir / "val.parquet", eval_seqs, fold_families=fams, prefix="VA"
    )
    test_path = write_parquet_split(
        data_dir / "test.parquet", eval_seqs, fold_families=fams, prefix="TE"
    )
    data_cfg = config_lib.DataConfig(
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        metadata_path=metadata_path,
        buckets=buckets,
        min_seq_len=4,
        max_seq_len=buckets[-1] - 2,
    )
    return data_cfg, metadata


def make_synthetic_splits(
    tmp_path: pathlib.Path,
    *,
    train_seqs: Sequence[str] = TRAIN_SEQUENCES,
    eval_seqs: Sequence[str] = EVAL_SEQUENCES,
) -> tuple[
    data_source.DatasetMetadata,
    data_source.ProteinDataset,
    data_source.ProteinDataset,
]:
    """Creates synthetic ``(metadata, train_dataset, eval_dataset)`` backed by Parquet files."""
    data_cfg, metadata = create_synthetic_data_dir(
        tmp_path, train_seqs=train_seqs, eval_seqs=eval_seqs
    )
    return (
        metadata,
        data_source.ProteinDataset(data_cfg.train_path, metadata),
        data_source.ProteinDataset(data_cfg.val_path, metadata),
    )
