"""Canonical data contracts used across training, RIPV, and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

FEATURE_NAMES: tuple[str, ...] = ("a0", "a1", "a2", "a3", "phi1", "phi2", "phi3")
CONTROL_DIM = len(FEATURE_NAMES)
COST_NAME_PSD_LOSS_TOTAL = "psd_loss_total"


@dataclass(frozen=True)
class QCRLDatasetBundle:
    """Canonical dataset bundle for surrogate training and evaluation."""

    controls: NDArray[np.float64]
    costs: NDArray[np.float64]
    feature_names: tuple[str, ...] = FEATURE_NAMES
    cost_name: str = COST_NAME_PSD_LOSS_TOTAL
    indices: NDArray[np.int64] | None = None
    extra_metrics: dict[str, NDArray[np.float64]] = field(default_factory=dict)
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class ControlSeed:
    """Initial control parameters used to start a RIPV scan."""

    control: NDArray[np.float64]
    theta0: float | None = None
    label: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class TrajectoryArtifact:
    """Canonical RIPV trajectory artifact."""

    theta_path: NDArray[np.float64]
    controls_path: NDArray[np.float64]
    cost_path: NDArray[np.float64]
    cost_name: str = COST_NAME_PSD_LOSS_TOTAL
    grad_cost_path: NDArray[np.float64] | None = None
    grad_theta_path: NDArray[np.float64] | None = None
    projected_theta_grad_path: NDArray[np.float64] | None = None
    step_path: NDArray[np.float64] | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class ValidationLandscapeArtifact:
    """Canonical fidelity-landscape artifact."""

    target_angles: NDArray[np.float64]
    noise_strengths: NDArray[np.float64]
    avg_fidelities: NDArray[np.float64]
    avg_infidelities: NDArray[np.float64]
    std_fidelities: NDArray[np.float64] | None = None
    method: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class FilterAnalysisArtifact:
    """Canonical filter-function analysis artifact."""

    theta: float
    ws: NDArray[np.float64]
    psd: NDArray[np.float64]
    robust_ff: NDArray[np.float64]
    baseline_ff: NDArray[np.float64]
    robust_integrand: NDArray[np.float64]
    baseline_integrand: NDArray[np.float64]
    robust_roi: float
    baseline_roi: float
    robust_control: NDArray[np.float64]
    baseline_control: NDArray[np.float64]
    metadata: dict[str, Any] | None = None


def _require_float64_array(
    values: NDArray[np.float64] | NDArray[np.int64],
    *,
    name: str,
    shape_suffix: tuple[int, ...] | None = None,
) -> None:
    if not isinstance(values, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray.")
    if shape_suffix is not None and values.shape[-len(shape_suffix) :] != shape_suffix:
        raise ValueError(
            f"{name} must end with shape {shape_suffix}, got {values.shape}."
        )


def validate_dataset_bundle(bundle: QCRLDatasetBundle) -> None:
    """Validate canonical dataset bundle shape and semantic constraints."""

    _require_float64_array(
        bundle.controls, name="controls", shape_suffix=(CONTROL_DIM,)
    )
    _require_float64_array(bundle.costs, name="costs")

    if bundle.controls.ndim != 2:
        raise ValueError(f"controls must be 2D, got shape {bundle.controls.shape}.")
    if bundle.costs.ndim != 1:
        raise ValueError(f"costs must be 1D, got shape {bundle.costs.shape}.")
    if bundle.controls.shape[0] != bundle.costs.shape[0]:
        raise ValueError(
            "controls and costs must contain the same number of samples: "
            f"{bundle.controls.shape[0]} != {bundle.costs.shape[0]}."
        )
    if tuple(bundle.feature_names) != FEATURE_NAMES:
        raise ValueError(
            f"feature_names must equal {FEATURE_NAMES}, got {bundle.feature_names}."
        )
    if bundle.cost_name != COST_NAME_PSD_LOSS_TOTAL:
        raise ValueError(
            f"cost_name must be '{COST_NAME_PSD_LOSS_TOTAL}', got '{bundle.cost_name}'."
        )
    if bundle.indices is not None:
        _require_float64_array(bundle.indices, name="indices")
        if bundle.indices.ndim != 1:
            raise ValueError(f"indices must be 1D, got shape {bundle.indices.shape}.")
        if bundle.indices.shape[0] != bundle.controls.shape[0]:
            raise ValueError(
                "indices length must match number of samples: "
                f"{bundle.indices.shape[0]} != {bundle.controls.shape[0]}."
            )


def validate_control_seed(seed: ControlSeed) -> None:
    """Validate canonical control seed."""

    _require_float64_array(seed.control, name="control", shape_suffix=(CONTROL_DIM,))
    if seed.control.ndim != 1:
        raise ValueError(f"control must be 1D, got shape {seed.control.shape}.")


def validate_trajectory_artifact(artifact: TrajectoryArtifact) -> None:
    """Validate canonical trajectory artifact."""

    _require_float64_array(artifact.theta_path, name="theta_path")
    _require_float64_array(
        artifact.controls_path,
        name="controls_path",
        shape_suffix=(CONTROL_DIM,),
    )
    _require_float64_array(artifact.cost_path, name="cost_path")

    if artifact.theta_path.ndim != 1:
        raise ValueError(
            f"theta_path must be 1D, got shape {artifact.theta_path.shape}."
        )
    if artifact.controls_path.ndim != 2:
        raise ValueError(
            f"controls_path must be 2D, got shape {artifact.controls_path.shape}."
        )
    if artifact.cost_path.ndim != 1:
        raise ValueError(f"cost_path must be 1D, got shape {artifact.cost_path.shape}.")

    n_steps = artifact.theta_path.shape[0]
    if (
        artifact.controls_path.shape[0] != n_steps
        or artifact.cost_path.shape[0] != n_steps
    ):
        raise ValueError(
            "theta_path, controls_path, and cost_path must share the same leading dimension."
        )
    if artifact.cost_name != COST_NAME_PSD_LOSS_TOTAL:
        raise ValueError(
            f"cost_name must be '{COST_NAME_PSD_LOSS_TOTAL}', got '{artifact.cost_name}'."
        )

    optional_paths = {
        "grad_cost_path": artifact.grad_cost_path,
        "grad_theta_path": artifact.grad_theta_path,
        "projected_theta_grad_path": artifact.projected_theta_grad_path,
    }
    for name, values in optional_paths.items():
        if values is None:
            continue
        _require_float64_array(values, name=name, shape_suffix=(CONTROL_DIM,))
        if values.shape != artifact.controls_path.shape:
            raise ValueError(
                f"{name} must match controls_path shape {artifact.controls_path.shape}, got {values.shape}."
            )

    if artifact.step_path is not None:
        _require_float64_array(
            artifact.step_path, name="step_path", shape_suffix=(CONTROL_DIM,)
        )
        if artifact.step_path.shape[0] not in {max(n_steps - 1, 0), n_steps}:
            raise ValueError(
                "step_path must have either one entry per transition or one entry per recorded control update. "
                f"Got step_path shape {artifact.step_path.shape} with theta_path length {n_steps}."
            )
