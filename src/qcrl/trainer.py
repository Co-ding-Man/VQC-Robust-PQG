"""Training-context preparation for future QCRL surrogate training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from ..data.contracts import QCRLDatasetBundle
from ..data.split import split_dataset, subsample_dataset
from ..data.transforms import (
    FeatureTransform,
    FeaturewiseAffineToPi,
    MinMaxToMinusOneOne,
    TargetTransform,
    build_feature_transform,
    build_target_transform,
)
from ..qcrl.model import ModelSpec, build_model_spec
from .mq_backend import train_mq_minimal_model
from .scaffold_backend import TrainingResult, train_scaffold_tanh_linear_model


@dataclass(frozen=True)
class PreparedTrainingContext:
    """Prepared data, transforms, and model spec for a future training loop."""

    model_spec: ModelSpec
    train_dataset: QCRLDatasetBundle
    val_dataset: QCRLDatasetBundle
    test_dataset: QCRLDatasetBundle
    feature_transform: FeatureTransform
    target_transform: TargetTransform
    run_dirs: dict[str, Path] | None = None


def _apply_transforms(
    bundle: QCRLDatasetBundle,
    feature_transform: FeatureTransform,
    target_transform: TargetTransform,
) -> QCRLDatasetBundle:
    metadata = dict(bundle.metadata) if bundle.metadata is not None else {}
    metadata["transformed"] = True
    return QCRLDatasetBundle(
        controls=np.asarray(
            feature_transform.transform(bundle.controls), dtype=np.float64
        ),
        costs=np.asarray(target_transform.transform(bundle.costs), dtype=np.float64),
        feature_names=bundle.feature_names,
        cost_name=bundle.cost_name,
        indices=np.asarray(bundle.indices, dtype=np.int64)
        if bundle.indices is not None
        else None,
        extra_metrics={
            key: np.asarray(values) for key, values in bundle.extra_metrics.items()
        },
        metadata=metadata,
    )


def prepare_training_context(
    cfg: dict[str, Any],
    dataset_bundle: QCRLDatasetBundle,
    run_dirs: dict[str, Path] | None = None,
) -> PreparedTrainingContext:
    """Prepare transformed dataset splits and model specification for training."""

    data_cfg = cfg["data"]
    transforms_cfg = cfg["transforms"]
    model_cfg = cfg["model"]

    sampling_cfg = data_cfg.get("sampling", {})
    max_samples = sampling_cfg.get("max_samples")
    if isinstance(max_samples, int) and max_samples > 0:
        working_bundle = subsample_dataset(
            dataset_bundle, max_samples=max_samples, seed=int(data_cfg["split"]["seed"])
        )
    else:
        working_bundle = dataset_bundle

    splits = split_dataset(
        working_bundle,
        train_ratio=float(data_cfg["split"]["train_ratio"]),
        val_ratio=float(data_cfg["split"]["val_ratio"]),
        test_ratio=float(data_cfg["split"]["test_ratio"]),
        seed=int(data_cfg["split"]["seed"]),
    )

    input_cfg = transforms_cfg["input"]
    target_cfg = transforms_cfg["target"]
    feature_transform = build_feature_transform(
        str(input_cfg["name"]),
        target_range=input_cfg.get("target_range", (-np.pi, np.pi)),
        clip=input_cfg.get("clip", True),
    )
    target_transform = build_target_transform(str(target_cfg["name"]))

    feature_transform.fit(splits["train"].controls)
    target_transform.fit(splits["train"].costs)

    transformed_train = _apply_transforms(
        splits["train"], feature_transform, target_transform
    )
    transformed_val = _apply_transforms(
        splits["val"], feature_transform, target_transform
    )
    transformed_test = _apply_transforms(
        splits["test"], feature_transform, target_transform
    )

    model_spec = build_model_spec(model_cfg)

    return PreparedTrainingContext(
        model_spec=model_spec,
        train_dataset=transformed_train,
        val_dataset=transformed_val,
        test_dataset=transformed_test,
        feature_transform=feature_transform,
        target_transform=target_transform,
        run_dirs=run_dirs,
    )


def summarize_training_context(context: PreparedTrainingContext) -> dict[str, Any]:
    """Return a compact serializable summary of prepared training context."""

    return {
        "ansatz_name": context.model_spec.ansatz.name,
        "readout_head": context.model_spec.readout_head.name,
        "train_shape": tuple(context.train_dataset.controls.shape),
        "val_shape": tuple(context.val_dataset.controls.shape),
        "test_shape": tuple(context.test_dataset.controls.shape),
        "cost_name": context.train_dataset.cost_name,
    }


def train_qcrl_model(
    cfg: dict[str, Any],
    context: PreparedTrainingContext,
) -> TrainingResult:
    """Train the minimal scaffold backend for QCRL and persist a checkpoint if requested."""

    checkpoint_path = None
    if context.run_dirs is not None:
        checkpoint_path = context.run_dirs["checkpoints"] / "surrogate_checkpoint.npz"

    feature_transform = cast(FeaturewiseAffineToPi, context.feature_transform)
    target_transform = cast(MinMaxToMinusOneOne, context.target_transform)

    backend_name = str(cfg["train"].get("backend", "scaffold"))
    if backend_name == "mq_minimal":
        return train_mq_minimal_model(
            model_spec=context.model_spec,
            train_x=np.asarray(context.train_dataset.controls, dtype=np.float64),
            train_y=np.asarray(context.train_dataset.costs, dtype=np.float64),
            val_x=np.asarray(context.val_dataset.controls, dtype=np.float64),
            val_y=np.asarray(context.val_dataset.costs, dtype=np.float64),
            feature_transform=feature_transform,
            target_transform=target_transform,
            train_cfg=cfg["train"],
            checkpoint_path=checkpoint_path,
            model_cfg=cfg["model"],
            run_dirs=context.run_dirs,
        )
    if backend_name != "scaffold":
        raise ValueError(f"Unsupported train.backend: {backend_name!r}")

    return train_scaffold_tanh_linear_model(
        model_spec=context.model_spec,
        train_x=np.asarray(context.train_dataset.controls, dtype=np.float64),
        train_y=np.asarray(context.train_dataset.costs, dtype=np.float64),
        val_x=np.asarray(context.val_dataset.controls, dtype=np.float64),
        val_y=np.asarray(context.val_dataset.costs, dtype=np.float64),
        feature_transform=feature_transform,
        target_transform=target_transform,
        train_cfg=cfg["train"],
        checkpoint_path=checkpoint_path,
    )
