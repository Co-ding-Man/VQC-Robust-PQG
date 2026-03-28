"""Read and write canonical NPZ artifacts used by the project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..data.contracts import (
    FilterAnalysisArtifact,
    QCRLDatasetBundle,
    TrajectoryArtifact,
    ValidationLandscapeArtifact,
    validate_dataset_bundle,
    validate_trajectory_artifact,
)

_DATASET_RESERVED_KEYS = {
    "controls",
    "costs",
    "cost_name",
    "feature_names",
    "indices",
    "meta_json",
}


def _as_string_array(value: str) -> np.ndarray:
    return np.asarray(value, dtype=str)


def _encode_metadata(metadata: dict[str, Any] | None) -> np.ndarray:
    if metadata is None:
        return _as_string_array("")
    return _as_string_array(json.dumps(metadata, ensure_ascii=False))


def _decode_optional_json(value: np.ndarray | None) -> dict[str, Any] | None:
    if value is None:
        return None
    raw = value.item() if value.shape == () else value.tolist()
    if raw in (None, ""):
        return None
    return json.loads(raw)


def _decode_string(value: np.ndarray) -> str:
    raw = value.item() if value.shape == () else value.tolist()
    if isinstance(raw, list):
        if len(raw) != 1:
            raise ValueError(f"Expected scalar string value, got {raw!r}.")
        raw = raw[0]
    return str(raw)


def _decode_feature_names(value: np.ndarray) -> tuple[str, ...]:
    return tuple(str(item) for item in value.tolist())


def save_dataset_npz(path: str | Path, bundle: QCRLDatasetBundle) -> None:
    """Persist a canonical dataset bundle to `.npz`."""

    validate_dataset_bundle(bundle)
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "controls": np.asarray(bundle.controls, dtype=np.float64),
        "costs": np.asarray(bundle.costs, dtype=np.float64),
        "cost_name": _as_string_array(bundle.cost_name),
        "feature_names": np.asarray(bundle.feature_names, dtype=str),
        "meta_json": _encode_metadata(bundle.metadata),
    }
    if bundle.indices is not None:
        payload["indices"] = np.asarray(bundle.indices, dtype=np.int64)

    for key, values in bundle.extra_metrics.items():
        payload[key] = np.asarray(values)

    np.savez_compressed(resolved, **payload)


def load_dataset_npz(
    path: str | Path,
    metadata_path: str | Path | None = None,
) -> QCRLDatasetBundle:
    """Load a canonical dataset bundle from `.npz`."""

    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Dataset file not found: {resolved}")

    with np.load(resolved, allow_pickle=False) as data:
        missing = {"controls", "costs", "cost_name", "feature_names"} - set(data.files)
        if missing:
            raise KeyError(
                f"Missing required dataset keys in {resolved}: {sorted(missing)}"
            )

        controls = np.asarray(data["controls"], dtype=np.float64)
        costs = np.asarray(data["costs"], dtype=np.float64)
        cost_name = _decode_string(data["cost_name"])
        feature_names = _decode_feature_names(data["feature_names"])
        indices = (
            np.asarray(data["indices"], dtype=np.int64) if "indices" in data else None
        )
        metadata = (
            _decode_optional_json(data["meta_json"]) if "meta_json" in data else None
        )
        extra_metrics = {
            key: np.asarray(data[key])
            for key in data.files
            if key not in _DATASET_RESERVED_KEYS
        }

    if metadata_path is not None and Path(metadata_path).exists():
        metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))

    bundle = QCRLDatasetBundle(
        controls=controls,
        costs=costs,
        feature_names=feature_names,
        cost_name=cost_name,
        indices=indices,
        extra_metrics=extra_metrics,
        metadata=metadata,
    )
    validate_dataset_bundle(bundle)
    return bundle


def save_trajectory_npz(path: str | Path, artifact: TrajectoryArtifact) -> None:
    """Persist a RIPV trajectory artifact to `.npz`."""

    validate_trajectory_artifact(artifact)
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "theta_path": np.asarray(artifact.theta_path, dtype=np.float64),
        "controls_path": np.asarray(artifact.controls_path, dtype=np.float64),
        "cost_path": np.asarray(artifact.cost_path, dtype=np.float64),
        "cost_name": _as_string_array(artifact.cost_name),
        "meta_json": _encode_metadata(artifact.metadata),
    }

    optional_paths = {
        "grad_cost_path": artifact.grad_cost_path,
        "grad_theta_path": artifact.grad_theta_path,
        "projected_theta_grad_path": artifact.projected_theta_grad_path,
        "step_path": artifact.step_path,
    }
    for key, values in optional_paths.items():
        if values is not None:
            payload[key] = np.asarray(values, dtype=np.float64)

    np.savez_compressed(resolved, **payload)


def load_trajectory_npz(path: str | Path) -> TrajectoryArtifact:
    """Load a RIPV trajectory artifact from `.npz`."""

    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Trajectory file not found: {resolved}")

    with np.load(resolved, allow_pickle=False) as data:
        required = {"theta_path", "controls_path", "cost_path", "cost_name"}
        missing = required - set(data.files)
        if missing:
            raise KeyError(
                f"Missing required trajectory keys in {resolved}: {sorted(missing)}"
            )

        artifact = TrajectoryArtifact(
            theta_path=np.asarray(data["theta_path"], dtype=np.float64),
            controls_path=np.asarray(data["controls_path"], dtype=np.float64),
            cost_path=np.asarray(data["cost_path"], dtype=np.float64),
            cost_name=_decode_string(data["cost_name"]),
            grad_cost_path=np.asarray(data["grad_cost_path"], dtype=np.float64)
            if "grad_cost_path" in data
            else None,
            grad_theta_path=np.asarray(data["grad_theta_path"], dtype=np.float64)
            if "grad_theta_path" in data
            else None,
            projected_theta_grad_path=np.asarray(
                data["projected_theta_grad_path"], dtype=np.float64
            )
            if "projected_theta_grad_path" in data
            else None,
            step_path=np.asarray(data["step_path"], dtype=np.float64)
            if "step_path" in data
            else None,
            metadata=_decode_optional_json(data["meta_json"])
            if "meta_json" in data
            else None,
        )

    validate_trajectory_artifact(artifact)
    return artifact


def save_landscape_npz(path: str | Path, artifact: ValidationLandscapeArtifact) -> None:
    """Persist a validation landscape artifact to `.npz`."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "target_angles": np.asarray(artifact.target_angles, dtype=np.float64),
        "noise_strengths": np.asarray(artifact.noise_strengths, dtype=np.float64),
        "avg_fidelities": np.asarray(artifact.avg_fidelities, dtype=np.float64),
        "avg_infidelities": np.asarray(artifact.avg_infidelities, dtype=np.float64),
        "meta_json": _encode_metadata(artifact.metadata),
    }
    if artifact.std_fidelities is not None:
        payload["std_fidelities"] = np.asarray(
            artifact.std_fidelities, dtype=np.float64
        )
    if artifact.method is not None:
        payload["method"] = _as_string_array(artifact.method)

    np.savez_compressed(resolved, **payload)


def save_filter_analysis_npz(
    path: str | Path, artifact: FilterAnalysisArtifact
) -> None:
    """Persist a filter-function analysis artifact to `.npz`."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "theta": np.asarray(artifact.theta, dtype=np.float64),
        "ws": np.asarray(artifact.ws, dtype=np.float64),
        "psd": np.asarray(artifact.psd, dtype=np.float64),
        "robust_ff": np.asarray(artifact.robust_ff, dtype=np.float64),
        "baseline_ff": np.asarray(artifact.baseline_ff, dtype=np.float64),
        "robust_integrand": np.asarray(artifact.robust_integrand, dtype=np.float64),
        "baseline_integrand": np.asarray(artifact.baseline_integrand, dtype=np.float64),
        "robust_roi": np.asarray(artifact.robust_roi, dtype=np.float64),
        "baseline_roi": np.asarray(artifact.baseline_roi, dtype=np.float64),
        "robust_control": np.asarray(artifact.robust_control, dtype=np.float64),
        "baseline_control": np.asarray(artifact.baseline_control, dtype=np.float64),
        "meta_json": _encode_metadata(artifact.metadata),
    }

    np.savez_compressed(resolved, **payload)
