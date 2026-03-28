"""Helpers for exporting QCRL training artifacts and manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..qcrl.evaluator import EvaluationResult
from ..qcrl.scaffold_backend import TrainingHistory, TrainingResult


def build_training_summary_payload(
    context_summary: dict[str, Any],
    training_result: TrainingResult,
    evaluation_result: EvaluationResult | None = None,
) -> dict[str, Any]:
    """Build a serializable training summary payload."""

    model = training_result.model
    payload = {
        **context_summary,
        "best_epoch": training_result.best_epoch,
        "best_val_loss": training_result.best_val_loss,
        "checkpoint_path": str(training_result.checkpoint_path)
        if training_result.checkpoint_path is not None
        else None,
        "backend_name": getattr(model, "backend_name", None),
        "n_observables": len(model.model_spec.readout_head.observables),
        "trainable_readout_weights": bool(
            model.model_spec.readout_head.trainable_weights
        ),
        "trainable_readout_bias": bool(model.model_spec.readout_head.trainable_bias),
        **(training_result.metadata or {}),
    }
    if evaluation_result is not None:
        payload["test_metrics"] = {
            key: float(value) for key, value in evaluation_result.metrics.items()
        }
    return payload


def save_training_history_artifact(
    path: str | Path,
    history: TrainingHistory,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Persist training history arrays with optional metadata sidecar payload."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "train_loss": history.train_loss,
        "val_loss": history.val_loss,
        "learning_rate": history.learning_rate,
        "grad_norm": history.grad_norm,
    }
    if metadata is not None:
        payload["meta_json"] = np.asarray(
            json.dumps(metadata, ensure_ascii=False), dtype=str
        )
    np.savez_compressed(resolved, **payload)


def _artifact_entry(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    return {
        "path": str(path),
        "filename": path.name,
        "exists": path.exists(),
    }


def build_training_artifact_manifest(
    *,
    cfg: dict[str, Any],
    training_result: TrainingResult,
    evaluation_result: EvaluationResult | None,
    config_snapshot_path: Path | None,
    summary_path: Path,
    history_path: Path,
    predictions_path: Path,
) -> dict[str, Any]:
    """Build a manifest over primary training outputs for a run."""

    checkpoint_path = training_result.checkpoint_path
    checkpoint_manifest_path = (
        checkpoint_path.with_name(f"{checkpoint_path.stem}.manifest.json")
        if checkpoint_path is not None
        else None
    )
    backend_summary_path = (
        checkpoint_path.with_name("mq_backend_summary.json")
        if checkpoint_path is not None
        else None
    )
    return {
        "experiment_name": cfg["experiment"]["name"],
        "model_name": cfg["model"]["name"],
        "backend_name": getattr(training_result.model, "backend_name", None),
        "checkpoint_version": (training_result.metadata or {}).get(
            "checkpoint_version"
        ),
        "test_metrics": {
            key: float(value) for key, value in evaluation_result.metrics.items()
        }
        if evaluation_result is not None
        else None,
        "artifacts": {
            "config_snapshot": _artifact_entry(config_snapshot_path),
            "checkpoint": _artifact_entry(checkpoint_path),
            "checkpoint_manifest": _artifact_entry(checkpoint_manifest_path),
            "backend_summary": _artifact_entry(backend_summary_path),
            "training_summary": _artifact_entry(summary_path),
            "training_history": _artifact_entry(history_path),
            "test_predictions": _artifact_entry(predictions_path),
        },
    }


def save_training_artifact_manifest(
    path: str | Path,
    manifest: dict[str, Any],
) -> None:
    """Persist the training artifact manifest as JSON."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
