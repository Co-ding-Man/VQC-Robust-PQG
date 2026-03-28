"""Dataset splitting and sub-sampling helpers."""

from __future__ import annotations

import numpy as np

from .contracts import QCRLDatasetBundle, validate_dataset_bundle


def _slice_bundle(
    bundle: QCRLDatasetBundle, selected_indices: np.ndarray
) -> QCRLDatasetBundle:
    extra_metrics = {
        key: np.asarray(values)[selected_indices]
        for key, values in bundle.extra_metrics.items()
    }
    indices = (
        np.asarray(bundle.indices)[selected_indices]
        if bundle.indices is not None
        else selected_indices.astype(np.int64)
    )
    return QCRLDatasetBundle(
        controls=np.asarray(bundle.controls)[selected_indices],
        costs=np.asarray(bundle.costs)[selected_indices],
        feature_names=bundle.feature_names,
        cost_name=bundle.cost_name,
        indices=indices.astype(np.int64),
        extra_metrics=extra_metrics,
        metadata=dict(bundle.metadata) if bundle.metadata is not None else None,
    )


def split_dataset(
    bundle: QCRLDatasetBundle,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, QCRLDatasetBundle]:
    """Split a canonical dataset bundle into train/val/test partitions."""

    validate_dataset_bundle(bundle)
    ratios = np.asarray([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    if not np.isclose(np.sum(ratios), 1.0, atol=1e-8):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0.")

    rng = np.random.default_rng(seed)
    permutation = rng.permutation(bundle.controls.shape[0])

    n_samples = bundle.controls.shape[0]
    n_train = int(np.floor(train_ratio * n_samples))
    n_val = int(np.floor(val_ratio * n_samples))
    n_test = n_samples - n_train - n_val

    train_idx = permutation[:n_train]
    val_idx = permutation[n_train : n_train + n_val]
    test_idx = permutation[n_train + n_val : n_train + n_val + n_test]

    return {
        "train": _slice_bundle(bundle, train_idx),
        "val": _slice_bundle(bundle, val_idx),
        "test": _slice_bundle(bundle, test_idx),
    }


def subsample_dataset(
    bundle: QCRLDatasetBundle, max_samples: int, seed: int
) -> QCRLDatasetBundle:
    """Return a randomly subsampled dataset bundle."""

    validate_dataset_bundle(bundle)
    if max_samples <= 0:
        raise ValueError("max_samples must be a positive integer.")
    if bundle.controls.shape[0] <= max_samples:
        return bundle

    rng = np.random.default_rng(seed)
    selected = np.sort(
        rng.choice(bundle.controls.shape[0], size=max_samples, replace=False)
    )
    return _slice_bundle(bundle, selected)
