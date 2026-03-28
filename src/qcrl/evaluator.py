"""Evaluation helpers for QCRL surrogate predictions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..data.contracts import QCRLDatasetBundle
from ..oracles.exact_psd_cost import ExactPsdCostProvider
from .model import SurrogateModel


@dataclass(frozen=True)
class EvaluationResult:
    """Container for prediction outputs and scalar regression metrics."""

    controls_transformed: NDArray[np.float64]
    controls_raw: NDArray[np.float64]
    predictions_transformed: NDArray[np.float64]
    predictions_raw: NDArray[np.float64]
    targets_transformed: NDArray[np.float64]
    targets_raw: NDArray[np.float64]
    metrics: dict[str, float]


@dataclass(frozen=True)
class GradientEvaluationResult:
    """Container for surrogate vs exact gradient comparison outputs."""

    controls_raw: NDArray[np.float64]
    controls_transformed: NDArray[np.float64]
    surrogate_gradients: NDArray[np.float64]
    exact_gradients: NDArray[np.float64]
    l2_error: NDArray[np.float64]
    relative_l2_error: NDArray[np.float64]
    cosine_similarity: NDArray[np.float64]
    metrics: dict[str, Any]


@dataclass(frozen=True)
class RipvGradientComparisonResult:
    """Container for surrogate-vs-exact gradient comparison along a RIPV trajectory."""

    controls_raw: NDArray[np.float64]
    surrogate_gradients: NDArray[np.float64]
    exact_gradients: NDArray[np.float64]
    l2_error: NDArray[np.float64]
    relative_l2_error: NDArray[np.float64]
    cosine_similarity: NDArray[np.float64]
    metrics: dict[str, Any]


@dataclass(frozen=True)
class RipvValueComparisonResult:
    """Container for surrogate-vs-exact value comparison along a RIPV trajectory."""

    controls_raw: NDArray[np.float64]
    surrogate_values: NDArray[np.float64]
    exact_values: NDArray[np.float64]
    absolute_error: NDArray[np.float64]
    signed_error: NDArray[np.float64]
    relative_error: NDArray[np.float64]
    metrics: dict[str, Any]


def compute_regression_metrics(
    targets: NDArray[np.float64],
    predictions: NDArray[np.float64],
) -> dict[str, float]:
    """Compute basic scalar regression metrics."""

    targets = np.asarray(targets, dtype=np.float64).reshape(-1)
    predictions = np.asarray(predictions, dtype=np.float64).reshape(-1)
    if targets.shape != predictions.shape:
        raise ValueError(
            f"targets and predictions must have the same shape, got {targets.shape} and {predictions.shape}."
        )

    errors = predictions - targets
    mse = float(np.mean(errors**2))
    mae = float(np.mean(np.abs(errors)))
    max_abs_error = float(np.max(np.abs(errors)))
    centered = targets - np.mean(targets)
    denom = float(np.sum(centered**2))
    r2 = 1.0 - float(np.sum(errors**2)) / denom if denom > 0.0 else 0.0
    return {
        "mse": mse,
        "mae": mae,
        "max_abs_error": max_abs_error,
        "r2": r2,
    }


def evaluate_qcrl_model(
    model: SurrogateModel,
    dataset: QCRLDatasetBundle,
    cfg: dict[str, Any] | None = None,
) -> EvaluationResult:
    """Evaluate a surrogate model on a canonical dataset bundle."""

    del cfg  # reserved for future extension
    transformed_controls = np.asarray(dataset.controls, dtype=np.float64)
    feature_transform = getattr(model, "feature_transform", None)
    if feature_transform is None:
        raise ValueError(
            "Evaluation requires surrogate models to expose feature_transform."
        )
    raw_controls = np.asarray(
        feature_transform.inverse_transform(transformed_controls), dtype=np.float64
    )
    predictions_raw = np.asarray(
        model.predict_transformed(transformed_controls), dtype=np.float64
    ).reshape(-1)
    target_transform = getattr(model, "target_transform", None)
    if target_transform is None:
        raise ValueError(
            "Evaluation requires surrogate models to expose target_transform."
        )
    predictions_transformed = np.asarray(
        target_transform.transform(predictions_raw), dtype=np.float64
    ).reshape(-1)
    targets_transformed = np.asarray(dataset.costs, dtype=np.float64).reshape(-1)
    targets_raw = np.asarray(
        target_transform.inverse_transform(targets_transformed), dtype=np.float64
    )
    metrics = compute_regression_metrics(targets_raw, predictions_raw)
    return EvaluationResult(
        controls_transformed=transformed_controls,
        controls_raw=raw_controls,
        predictions_transformed=predictions_transformed,
        predictions_raw=predictions_raw,
        targets_transformed=targets_transformed,
        targets_raw=targets_raw,
        metrics=metrics,
    )


def _gradient_comparison_metrics(
    surrogate_gradients: NDArray[np.float64],
    exact_gradients: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], dict[str, Any]
]:
    """Compute per-sample and aggregate comparison metrics for two gradient sets."""

    surrogate_gradients = np.asarray(surrogate_gradients, dtype=np.float64)
    exact_gradients = np.asarray(exact_gradients, dtype=np.float64)
    if surrogate_gradients.shape != exact_gradients.shape:
        raise ValueError(
            "surrogate_gradients and exact_gradients must share the same shape, "
            f"got {surrogate_gradients.shape} and {exact_gradients.shape}."
        )
    diff = surrogate_gradients - exact_gradients
    l2_error = np.linalg.norm(diff, axis=1)
    exact_norm = np.linalg.norm(exact_gradients, axis=1)
    surrogate_norm = np.linalg.norm(surrogate_gradients, axis=1)
    relative_l2_error = l2_error / np.maximum(exact_norm, 1e-12)
    cosine_similarity = np.sum(
        surrogate_gradients * exact_gradients, axis=1
    ) / np.maximum(surrogate_norm * exact_norm, 1e-12)
    per_dim_mae = np.mean(np.abs(diff), axis=0)
    per_dim_rmse = np.sqrt(np.mean(diff**2, axis=0))
    metrics: dict[str, Any] = {
        "mean_l2_error": float(np.mean(l2_error)),
        "median_l2_error": float(np.median(l2_error)),
        "mean_relative_l2_error": float(np.mean(relative_l2_error)),
        "median_relative_l2_error": float(np.median(relative_l2_error)),
        "mean_cosine_similarity": float(np.mean(cosine_similarity)),
        "median_cosine_similarity": float(np.median(cosine_similarity)),
        "min_cosine_similarity": float(np.min(cosine_similarity)),
        "max_cosine_similarity": float(np.max(cosine_similarity)),
        "per_dim_mae": np.asarray(per_dim_mae, dtype=np.float64),
        "per_dim_rmse": np.asarray(per_dim_rmse, dtype=np.float64),
        "sample_count": int(surrogate_gradients.shape[0]),
    }
    return l2_error, relative_l2_error, cosine_similarity, metrics


def _value_comparison_metrics(
    surrogate_values: NDArray[np.float64],
    exact_values: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], dict[str, Any]
]:
    """Compute per-sample and aggregate comparison metrics for two scalar value sets."""

    surrogate_values = np.asarray(surrogate_values, dtype=np.float64).reshape(-1)
    exact_values = np.asarray(exact_values, dtype=np.float64).reshape(-1)
    if surrogate_values.shape != exact_values.shape:
        raise ValueError(
            "surrogate_values and exact_values must share the same shape, "
            f"got {surrogate_values.shape} and {exact_values.shape}."
        )
    signed_error = surrogate_values - exact_values
    absolute_error = np.abs(signed_error)
    relative_error = absolute_error / np.maximum(np.abs(exact_values), 1e-12)
    metrics: dict[str, Any] = {
        "mse": float(np.mean(signed_error**2)),
        "mae": float(np.mean(absolute_error)),
        "max_abs_error": float(np.max(absolute_error)),
        "mean_signed_error": float(np.mean(signed_error)),
        "median_signed_error": float(np.median(signed_error)),
        "mean_relative_error": float(np.mean(relative_error)),
        "median_relative_error": float(np.median(relative_error)),
        "sample_count": int(surrogate_values.shape[0]),
    }
    centered = exact_values - np.mean(exact_values)
    denom = float(np.sum(centered**2))
    metrics["r2"] = 1.0 - float(np.sum(signed_error**2)) / denom if denom > 0.0 else 0.0
    return absolute_error, signed_error, relative_error, metrics


def evaluate_qcrl_gradients(
    model: SurrogateModel,
    dataset: QCRLDatasetBundle,
    *,
    sample_count: int | None = None,
) -> GradientEvaluationResult:
    """Compare surrogate gradients against exact/reference gradients on raw controls."""

    transformed_controls = np.asarray(dataset.controls, dtype=np.float64)
    feature_transform = getattr(model, "feature_transform", None)
    if feature_transform is None:
        raise ValueError(
            "Gradient evaluation requires surrogate models to expose feature_transform."
        )
    controls_raw = np.asarray(
        feature_transform.inverse_transform(transformed_controls), dtype=np.float64
    )

    if sample_count is not None:
        if sample_count <= 0:
            raise ValueError("sample_count must be positive when provided.")
        selected = slice(0, min(int(sample_count), controls_raw.shape[0]))
        selected_controls_raw = controls_raw[selected]
        selected_controls_transformed = transformed_controls[selected]
    else:
        selected_controls_raw = controls_raw
        selected_controls_transformed = transformed_controls

    exact_provider = ExactPsdCostProvider()
    surrogate_gradients = np.asarray(
        [model.input_grad(control) for control in selected_controls_raw],
        dtype=np.float64,
    )
    exact_gradients = np.asarray(
        [exact_provider.grad(control) for control in selected_controls_raw],
        dtype=np.float64,
    )
    l2_error, relative_l2_error, cosine_similarity, metrics = (
        _gradient_comparison_metrics(
            surrogate_gradients,
            exact_gradients,
        )
    )
    return GradientEvaluationResult(
        controls_raw=selected_controls_raw,
        controls_transformed=selected_controls_transformed,
        surrogate_gradients=surrogate_gradients,
        exact_gradients=exact_gradients,
        l2_error=l2_error,
        relative_l2_error=relative_l2_error,
        cosine_similarity=cosine_similarity,
        metrics=metrics,
    )


def compare_ripv_gradients(
    model: SurrogateModel,
    controls_path: NDArray[np.float64],
) -> RipvGradientComparisonResult:
    """Compare surrogate vs exact gradients along a RIPV control trajectory."""

    controls_raw = np.asarray(controls_path, dtype=np.float64)
    if controls_raw.ndim != 2:
        raise ValueError(
            f"controls_path must be 2D with shape (steps, dim), got {controls_raw.shape}."
        )
    exact_provider = ExactPsdCostProvider()
    surrogate_gradients = np.asarray(
        [model.input_grad(control) for control in controls_raw],
        dtype=np.float64,
    )
    exact_gradients = np.asarray(
        [exact_provider.grad(control) for control in controls_raw],
        dtype=np.float64,
    )
    l2_error, relative_l2_error, cosine_similarity, metrics = (
        _gradient_comparison_metrics(
            surrogate_gradients,
            exact_gradients,
        )
    )
    return RipvGradientComparisonResult(
        controls_raw=controls_raw,
        surrogate_gradients=surrogate_gradients,
        exact_gradients=exact_gradients,
        l2_error=l2_error,
        relative_l2_error=relative_l2_error,
        cosine_similarity=cosine_similarity,
        metrics=metrics,
    )


def compare_ripv_values(
    model: SurrogateModel,
    controls_path: NDArray[np.float64],
) -> RipvValueComparisonResult:
    """Compare surrogate vs exact scalar cost values along a RIPV control trajectory."""

    controls_raw = np.asarray(controls_path, dtype=np.float64)
    if controls_raw.ndim != 2:
        raise ValueError(
            f"controls_path must be 2D with shape (steps, dim), got {controls_raw.shape}."
        )
    exact_provider = ExactPsdCostProvider()
    surrogate_values = np.asarray(
        [model.predict_single(control) for control in controls_raw],
        dtype=np.float64,
    )
    exact_values = np.asarray(
        [exact_provider.value(control) for control in controls_raw],
        dtype=np.float64,
    )
    absolute_error, signed_error, relative_error, metrics = _value_comparison_metrics(
        surrogate_values,
        exact_values,
    )
    return RipvValueComparisonResult(
        controls_raw=controls_raw,
        surrogate_values=surrogate_values,
        exact_values=exact_values,
        absolute_error=absolute_error,
        signed_error=signed_error,
        relative_error=relative_error,
        metrics=metrics,
    )


def save_prediction_artifact(
    path: str | Path,
    dataset: QCRLDatasetBundle,
    result: EvaluationResult,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Persist predictions and evaluation metrics for later analysis."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "controls": np.asarray(result.controls_transformed, dtype=np.float64),
        "controls_raw": np.asarray(result.controls_raw, dtype=np.float64),
        "targets_transformed": np.asarray(result.targets_transformed, dtype=np.float64),
        "targets_raw": np.asarray(result.targets_raw, dtype=np.float64),
        "predictions_transformed": np.asarray(
            result.predictions_transformed, dtype=np.float64
        ),
        "predictions_raw": np.asarray(result.predictions_raw, dtype=np.float64),
        "cost_name": np.asarray(dataset.cost_name, dtype=str),
    }
    for key, value in result.metrics.items():
        payload[key] = np.asarray(value, dtype=np.float64)
    if metadata is not None:
        import json

        payload["meta_json"] = np.asarray(
            json.dumps(metadata, ensure_ascii=False), dtype=str
        )
    np.savez_compressed(resolved, **payload)


def save_gradient_artifact(
    path: str | Path,
    result: GradientEvaluationResult,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Persist surrogate-vs-exact gradient comparison outputs."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "controls": np.asarray(result.controls_transformed, dtype=np.float64),
        "controls_raw": np.asarray(result.controls_raw, dtype=np.float64),
        "surrogate_gradients": np.asarray(result.surrogate_gradients, dtype=np.float64),
        "exact_gradients": np.asarray(result.exact_gradients, dtype=np.float64),
        "l2_error": np.asarray(result.l2_error, dtype=np.float64),
        "relative_l2_error": np.asarray(result.relative_l2_error, dtype=np.float64),
        "cosine_similarity": np.asarray(result.cosine_similarity, dtype=np.float64),
        "per_dim_mae": np.asarray(result.metrics["per_dim_mae"], dtype=np.float64),
        "per_dim_rmse": np.asarray(result.metrics["per_dim_rmse"], dtype=np.float64),
        "mean_l2_error": np.asarray(result.metrics["mean_l2_error"], dtype=np.float64),
        "median_l2_error": np.asarray(
            result.metrics["median_l2_error"], dtype=np.float64
        ),
        "mean_relative_l2_error": np.asarray(
            result.metrics["mean_relative_l2_error"], dtype=np.float64
        ),
        "median_relative_l2_error": np.asarray(
            result.metrics["median_relative_l2_error"], dtype=np.float64
        ),
        "mean_cosine_similarity": np.asarray(
            result.metrics["mean_cosine_similarity"], dtype=np.float64
        ),
        "median_cosine_similarity": np.asarray(
            result.metrics["median_cosine_similarity"], dtype=np.float64
        ),
        "min_cosine_similarity": np.asarray(
            result.metrics["min_cosine_similarity"], dtype=np.float64
        ),
        "max_cosine_similarity": np.asarray(
            result.metrics["max_cosine_similarity"], dtype=np.float64
        ),
        "sample_count": np.asarray(result.metrics["sample_count"], dtype=np.int64),
    }
    if metadata is not None:
        import json

        payload["meta_json"] = np.asarray(
            json.dumps(metadata, ensure_ascii=False), dtype=str
        )
    np.savez_compressed(resolved, **payload)


def save_ripv_gradient_comparison_artifact(
    path: str | Path,
    result: RipvGradientComparisonResult,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Persist surrogate-vs-exact gradient comparison results along a RIPV trajectory."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "controls_path": np.asarray(result.controls_raw, dtype=np.float64),
        "surrogate_gradients": np.asarray(result.surrogate_gradients, dtype=np.float64),
        "exact_gradients": np.asarray(result.exact_gradients, dtype=np.float64),
        "l2_error": np.asarray(result.l2_error, dtype=np.float64),
        "relative_l2_error": np.asarray(result.relative_l2_error, dtype=np.float64),
        "cosine_similarity": np.asarray(result.cosine_similarity, dtype=np.float64),
        "per_dim_mae": np.asarray(result.metrics["per_dim_mae"], dtype=np.float64),
        "per_dim_rmse": np.asarray(result.metrics["per_dim_rmse"], dtype=np.float64),
        "mean_l2_error": np.asarray(result.metrics["mean_l2_error"], dtype=np.float64),
        "median_l2_error": np.asarray(
            result.metrics["median_l2_error"], dtype=np.float64
        ),
        "mean_relative_l2_error": np.asarray(
            result.metrics["mean_relative_l2_error"], dtype=np.float64
        ),
        "median_relative_l2_error": np.asarray(
            result.metrics["median_relative_l2_error"], dtype=np.float64
        ),
        "mean_cosine_similarity": np.asarray(
            result.metrics["mean_cosine_similarity"], dtype=np.float64
        ),
        "median_cosine_similarity": np.asarray(
            result.metrics["median_cosine_similarity"], dtype=np.float64
        ),
        "min_cosine_similarity": np.asarray(
            result.metrics["min_cosine_similarity"], dtype=np.float64
        ),
        "max_cosine_similarity": np.asarray(
            result.metrics["max_cosine_similarity"], dtype=np.float64
        ),
        "sample_count": np.asarray(result.metrics["sample_count"], dtype=np.int64),
    }
    if metadata is not None:
        import json

        payload["meta_json"] = np.asarray(
            json.dumps(metadata, ensure_ascii=False), dtype=str
        )
    np.savez_compressed(resolved, **payload)


def save_ripv_value_comparison_artifact(
    path: str | Path,
    result: RipvValueComparisonResult,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Persist surrogate-vs-exact value comparison results along a RIPV trajectory."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "controls_path": np.asarray(result.controls_raw, dtype=np.float64),
        "surrogate_values": np.asarray(result.surrogate_values, dtype=np.float64),
        "exact_values": np.asarray(result.exact_values, dtype=np.float64),
        "absolute_error": np.asarray(result.absolute_error, dtype=np.float64),
        "signed_error": np.asarray(result.signed_error, dtype=np.float64),
        "relative_error": np.asarray(result.relative_error, dtype=np.float64),
        "mse": np.asarray(result.metrics["mse"], dtype=np.float64),
        "mae": np.asarray(result.metrics["mae"], dtype=np.float64),
        "max_abs_error": np.asarray(result.metrics["max_abs_error"], dtype=np.float64),
        "mean_signed_error": np.asarray(
            result.metrics["mean_signed_error"], dtype=np.float64
        ),
        "median_signed_error": np.asarray(
            result.metrics["median_signed_error"], dtype=np.float64
        ),
        "mean_relative_error": np.asarray(
            result.metrics["mean_relative_error"], dtype=np.float64
        ),
        "median_relative_error": np.asarray(
            result.metrics["median_relative_error"], dtype=np.float64
        ),
        "r2": np.asarray(result.metrics["r2"], dtype=np.float64),
        "sample_count": np.asarray(result.metrics["sample_count"], dtype=np.int64),
    }
    if metadata is not None:
        import json

        payload["meta_json"] = np.asarray(
            json.dumps(metadata, ensure_ascii=False), dtype=str
        )
    np.savez_compressed(resolved, **payload)
