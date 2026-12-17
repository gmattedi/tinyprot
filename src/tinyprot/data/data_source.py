"""Parquet dataset loader, dataset metadata, and cluster-balanced bucket iterator."""

from collections.abc import Iterator, Sequence
import math
import pathlib
from typing import Final, Self, override

import immutabledict
import numpy as np
import pandas as pd
import pydantic

from tinyprot import config as config_lib
from tinyprot.data import batch, properties, vocab

FOLD_FAMILY_NULL_ID: Final = 0
FOLD_FAMILY_OTHER_ID: Final = 1
FOLD_FAMILY_OFFSET: Final = 2

REQUIRED_PARQUET_COLUMNS: Final = (
    "accession",
    "sequence",
    "superkingdom_id",
    "fold_family_id",
    "cluster_id",
    "cluster_size",
    "all_pfam_ids",
)


class DatasetMetadata(pydantic.BaseModel):
    """Dataset-level normalization statistics, Pfam vocabulary, and split counts."""

    model_config = pydantic.ConfigDict(frozen=True, extra="forbid")

    property_stats: properties.PropertyStats
    fold_families: tuple[str, ...]
    num_train: int = pydantic.Field(ge=0)
    num_val: int = pydantic.Field(ge=0)
    num_test: int = pydantic.Field(ge=0)

    _pfam_to_id: immutabledict.immutabledict[str, int] = pydantic.PrivateAttr(
        default_factory=immutabledict.immutabledict
    )

    @pydantic.model_validator(mode="after")
    def _validate_fold_families(self) -> Self:
        seen: set[str] = set()
        for pfam_id in self.fold_families:
            cleaned = pfam_id.strip()
            if not cleaned or cleaned != pfam_id:
                raise ValueError(
                    f"fold_families entries must be non-empty stripped strings, got {pfam_id!r}."
                )
            if pfam_id in seen:
                raise ValueError(f"Duplicate Pfam ID in fold_families: {pfam_id!r}.")
            seen.add(pfam_id)
        return self

    @override
    def model_post_init(self, context: object, /) -> None:
        """Builds the internal Pfam-to-ID lookup table after validation."""
        del context  # Unused.
        self._pfam_to_id = immutabledict.immutabledict(
            {pfam_id: FOLD_FAMILY_OFFSET + idx for idx, pfam_id in enumerate(self.fold_families)}
        )

    def family_id_for_pfam(self, pfam_id: str | None) -> int:
        """Maps a Pfam ID to ``0`` (NULL), ``1`` (OTHER), or ``2..K+1``."""
        if pfam_id is None:
            return FOLD_FAMILY_NULL_ID
        cleaned = pfam_id.strip()
        if not cleaned:
            return FOLD_FAMILY_NULL_ID
        return self._pfam_to_id.get(cleaned, FOLD_FAMILY_OTHER_ID)

    def save_json(self, path: pathlib.Path) -> None:
        """Serializes metadata to a formatted UTF-8 JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: pathlib.Path) -> Self:
        """Loads and validates metadata from a JSON file."""
        if not path.is_file():
            raise FileNotFoundError(f"Dataset metadata not found: {path}")
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def _is_missing_scalar(value: object) -> bool:
    """Returns whether ``value`` is None, ``pd.NA``, or a scalar NaN."""
    if value is None or value is pd.NA:
        return True
    return isinstance(value, (float, np.floating)) and bool(np.isnan(value))


def _parse_pfam_list(raw: object) -> tuple[str, ...]:
    """Normalizes a Parquet ``all_pfam_ids`` cell into stripped strings."""
    if _is_missing_scalar(raw):
        return ()
    if isinstance(raw, str):
        return tuple(part.strip() for part in raw.split(";") if part.strip())
    if isinstance(raw, (list, tuple, np.ndarray)):
        items = raw.tolist() if isinstance(raw, np.ndarray) else raw
        return tuple(
            cleaned
            for item in items
            if not _is_missing_scalar(item) and (cleaned := str(item).strip())
        )
    raise TypeError(f"Unsupported all_pfam_ids cell type: {type(raw).__name__}.")


def _load_raw_properties(frame: pd.DataFrame, sequences: Sequence[str]) -> np.ndarray:
    """Extracts precomputed continuous properties or computes them on the fly."""
    if all(col in frame.columns for col in properties.CONT_PROPERTY_NAMES):
        return frame[list(properties.CONT_PROPERTY_NAMES)].to_numpy(dtype=np.float32)
    if sequences:
        return np.stack([properties.compute_properties(seq) for seq in sequences], axis=0)
    return np.empty((0, properties.NUM_CONT_PROPERTIES), dtype=np.float32)


class ProteinDataset:
    """In-memory view of a Parquet protein split with normalized properties."""

    def __init__(self, path: pathlib.Path, metadata: DatasetMetadata) -> None:
        frame = pd.read_parquet(path)
        missing = [col for col in REQUIRED_PARQUET_COLUMNS if col not in frame.columns]
        if missing:
            raise ValueError(f"Parquet file {path} is missing required columns: {missing}.")

        self.accessions: tuple[str, ...] = tuple(str(x) for x in frame["accession"].tolist())
        self.sequences: tuple[str, ...] = tuple(str(x) for x in frame["sequence"].tolist())
        self.cluster_ids: tuple[str, ...] = tuple(str(x) for x in frame["cluster_id"].tolist())
        self.all_pfam_ids: tuple[tuple[str, ...], ...] = tuple(
            _parse_pfam_list(cell) for cell in frame["all_pfam_ids"].tolist()
        )

        self.cluster_sizes: np.ndarray = frame["cluster_size"].to_numpy(dtype=np.int32)
        if self.cluster_sizes.size > 0 and int(self.cluster_sizes.min()) < 1:
            raise ValueError("All cluster_size values must be >= 1.")

        superkingdom_ids = frame["superkingdom_id"].to_numpy(dtype=np.int32)
        fold_family_ids = frame["fold_family_id"].to_numpy(dtype=np.int32)
        self.cond_cat: np.ndarray = np.stack([superkingdom_ids, fold_family_ids], axis=-1)
        self.token_lengths: np.ndarray = np.array(
            [len(seq) + 2 for seq in self.sequences],
            dtype=np.int32,
        )

        raw_props = _load_raw_properties(frame, self.sequences)
        self.raw_properties: np.ndarray = raw_props
        self.cond_cont_mask: np.ndarray = np.isfinite(raw_props)
        safe_props = np.where(self.cond_cont_mask, raw_props, np.float32(0.0))
        self.cond_cont: np.ndarray = metadata.property_stats.normalize(
            safe_props,
            mask=self.cond_cont_mask,
        )

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> batch.ProteinExample:
        tokens = vocab.encode_sequence(self.sequences[index])
        return batch.ProteinExample(
            tokens=tokens,
            cond_cont=self.cond_cont[index],
            cond_cont_mask=self.cond_cont_mask[index],
            cond_cat=self.cond_cat[index],
        )


def compute_cluster_weights(
    cluster_sizes: np.ndarray,
    *,
    gamma: float,
    pseudocount: float = 0.0,
) -> np.ndarray:
    """Computes normalized inverse-cluster-size sampling probabilities.

    For ``gamma > 0``, assigns unnormalized weight
    ``w_i = (|C_i| + pseudocount) ** (-gamma)``; for ``gamma == 0``, returns
    uniform probabilities.

    Args:
        cluster_sizes: 1D array of positive integer cluster sizes.
        gamma: Non-negative inverse cluster-size exponent.
        pseudocount: Non-negative additive smoothing constant dampening
            singleton oversampling.

    Returns:
        1D ``float64`` probability vector summing to ``1.0``.

    Raises:
        ValueError: If ``cluster_sizes`` is empty or contains values ``< 1``,
            or if ``gamma`` or ``pseudocount`` is non-finite or negative.
    """
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"cluster_balance_gamma must be finite and non-negative, got {gamma}.")
    if not math.isfinite(pseudocount) or pseudocount < 0.0:
        raise ValueError(
            f"cluster_balance_pseudocount must be finite and non-negative, got {pseudocount}."
        )
    sizes = np.asarray(cluster_sizes, dtype=np.float64)
    if sizes.size == 0:
        raise ValueError("cluster_sizes must be non-empty.")
    if float(sizes.min()) < 1.0:
        raise ValueError("All cluster_size values must be >= 1.")
    if gamma == 0.0:
        weights = np.ones(sizes.shape, dtype=np.float64)
    else:
        weights = np.power(sizes + pseudocount, -gamma)
    return weights / weights.sum()


class BucketBatchIterator:
    """Static-bucket batch iterator supporting cluster-balanced training and eval.

    In training mode (``shuffle=True``), examples are drawn indefinitely with
    smoothed inverse-cluster-size weights
    ``w_i ~ (|C_i| + pseudocount) ** (-gamma)`` and accumulated into per-bucket
    buffers, emitting a full batch of ``batch_size`` whenever a bucket fills up.

    In evaluation mode (``shuffle=False``), sequences are grouped by bucket and
    iterated deterministically so every sequence in the dataset is visited
    exactly once.
    """

    def __init__(
        self,
        dataset: ProteinDataset,
        batch_size: int,
        buckets: Sequence[int],
        *,
        shuffle: bool,
        cluster_balance_gamma: float = 0.50,
        cluster_balance_pseudocount: float = 0.0,
        seed: int = 0,
    ) -> None:
        if len(dataset) == 0:
            raise ValueError("Cannot iterate over an empty ProteinDataset.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        validated_buckets = config_lib.validate_buckets(buckets)

        max_token_len = int(dataset.token_lengths.max())
        if max_token_len > validated_buckets[-1]:
            raise ValueError(
                f"Dataset contains sequence with token length {max_token_len} "
                f"exceeding largest bucket {validated_buckets[-1]}."
            )

        self._dataset = dataset
        self._batch_size = batch_size
        self._buckets = validated_buckets
        self._shuffle = shuffle
        self._seed = seed

        bucket_arr = np.asarray(self._buckets, dtype=np.int32)
        self._example_bucket_idx: np.ndarray = np.searchsorted(
            bucket_arr,
            dataset.token_lengths,
            side="left",
        )

        self._sample_probs: np.ndarray = compute_cluster_weights(
            dataset.cluster_sizes,
            gamma=cluster_balance_gamma,
            pseudocount=cluster_balance_pseudocount,
        )

    def __iter__(self) -> Iterator[batch.ProteinBatch]:
        if self._shuffle:
            yield from self._iter_train()
        else:
            yield from self._iter_eval()

    def _iter_train(self) -> Iterator[batch.ProteinBatch]:
        rng = np.random.default_rng(self._seed)
        buffers: list[list[batch.ProteinExample]] = [[] for _ in self._buckets]
        chunk_size = max(self._batch_size * 4, 256)
        num_examples = len(self._dataset)

        while True:
            sampled_indices = rng.choice(
                num_examples,
                size=chunk_size,
                replace=True,
                p=self._sample_probs,
            )
            for idx in sampled_indices.tolist():
                bucket_idx = int(self._example_bucket_idx[idx])
                buf = buffers[bucket_idx]
                buf.append(self._dataset[idx])
                if len(buf) == self._batch_size:
                    yield batch.collate_examples(buf, pad_len=self._buckets[bucket_idx])
                    buf.clear()

    def _iter_eval(self) -> Iterator[batch.ProteinBatch]:
        grouped: list[list[int]] = [[] for _ in self._buckets]
        for idx, bucket_idx in enumerate(self._example_bucket_idx.tolist()):
            grouped[int(bucket_idx)].append(idx)

        for bucket_len, indices in zip(self._buckets, grouped, strict=True):
            for start in range(0, len(indices), self._batch_size):
                chunk = indices[start : start + self._batch_size]
                examples = [self._dataset[idx] for idx in chunk]
                yield batch.collate_examples(examples, pad_len=bucket_len)
