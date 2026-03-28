"""Canonical dataset loading and validation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io.canonical_npz import load_dataset_npz, save_dataset_npz
from .contracts import QCRLDatasetBundle, validate_dataset_bundle


def load_canonical_dataset(
    path: str | Path,
    metadata_path: str | Path | None = None,
) -> QCRLDatasetBundle:
    """Load a canonical dataset NPZ and validate it."""

    bundle = load_dataset_npz(path, metadata_path=metadata_path)
    validate_dataset_bundle(bundle)
    return bundle


def save_canonical_dataset(path: str | Path, bundle: QCRLDatasetBundle) -> None:
    """Validate and persist a canonical dataset NPZ."""

    validate_dataset_bundle(bundle)
    save_dataset_npz(path, bundle)


def validate_dataset(bundle: QCRLDatasetBundle) -> None:
    """Backward-compatible alias for dataset validation."""

    validate_dataset_bundle(bundle)


def merge_dataset_bundles(bundles: list[QCRLDatasetBundle]) -> QCRLDatasetBundle:
    """Merge multiple canonical dataset bundles into one canonical bundle."""

    if not bundles:
        raise ValueError("At least one dataset bundle is required for merging.")
    for bundle in bundles:
        validate_dataset_bundle(bundle)

    first = bundles[0]
    extra_metric_keys = set(first.extra_metrics.keys())
    for bundle in bundles[1:]:
        if bundle.feature_names != first.feature_names:
            raise ValueError("All dataset bundles must share the same feature_names.")
        if bundle.cost_name != first.cost_name:
            raise ValueError("All dataset bundles must share the same cost_name.")
        if set(bundle.extra_metrics.keys()) != extra_metric_keys:
            raise ValueError(
                "All dataset bundles must share the same extra_metrics keys."
            )

    controls = np.concatenate(
        [np.asarray(bundle.controls, dtype=np.float64) for bundle in bundles], axis=0
    )
    costs = np.concatenate(
        [np.asarray(bundle.costs, dtype=np.float64) for bundle in bundles], axis=0
    )

    indices = None
    if all(bundle.indices is not None for bundle in bundles):
        indices = np.concatenate(
            [np.asarray(bundle.indices, dtype=np.int64) for bundle in bundles], axis=0
        )

    extra_metrics = {
        key: np.concatenate(
            [np.asarray(bundle.extra_metrics[key]) for bundle in bundles], axis=0
        )
        for key in extra_metric_keys
    }

    metadata = {"sources": [str(idx) for idx in range(len(bundles))]}
    return QCRLDatasetBundle(
        controls=controls,
        costs=costs,
        feature_names=first.feature_names,
        cost_name=first.cost_name,
        indices=indices,
        extra_metrics=extra_metrics,
        metadata=metadata,
    )


def load_canonical_datasets(
    paths: list[str | Path],
    metadata_paths: list[str | Path | None] | None = None,
) -> QCRLDatasetBundle:
    """Load and merge multiple canonical datasets."""

    if metadata_paths is None:
        metadata_paths = [None] * len(paths)
    if len(paths) != len(metadata_paths):
        raise ValueError("paths and metadata_paths must have the same length.")

    bundles = [
        load_canonical_dataset(path, metadata_path=metadata_path)
        for path, metadata_path in zip(paths, metadata_paths)
    ]
    return merge_dataset_bundles(bundles)
