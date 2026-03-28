"""Independent RIPV ablation analysis helpers.

This module is intentionally decoupled from the canonical RIPV runner so that
negative-control experiments can be added without affecting the main workflow.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from ..data.contracts import ControlSeed, validate_control_seed
from ..oracles.cost_provider import CostGradientProvider
from ..oracles.exact_psd_cost import ExactPsdCostProvider
from ..oracles.theta_oracle import ThetaOracle
from .projector import project_theta_grad
from .stepper import compute_ripv_step

SUPPORTED_ABLATION_MODES: tuple[str, ...] = (
    "exact_projected",
    "surrogate_projected",
    "random_projected",
    "theta_direct",
)


@dataclass(frozen=True)
class RipvAblationTrajectory:
    """Trajectory produced by an independent RIPV ablation mode."""

    label: str
    mode: str
    theta_path: NDArray[np.float64]
    controls_path: NDArray[np.float64]
    theta_grad_path: NDArray[np.float64]
    driver_grad_path: NDArray[np.float64] | None = None
    projected_theta_grad_path: NDArray[np.float64] | None = None
    step_path: NDArray[np.float64] | None = None
    driver_value_path: NDArray[np.float64] | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class RipvAblationEvaluation:
    """Exact re-evaluation of an ablation trajectory."""

    label: str
    mode: str
    exact_cost_path: NDArray[np.float64]
    exact_grad_cost_path: NDArray[np.float64]
    cost_drift_path: NDArray[np.float64]
    final_cost_drift: float
    max_abs_cost_drift: float
    mean_abs_cost_step_change: float
    final_theta: float
    theta_target: float
    theta_target_error: float
    abs_theta_target_error: float
    target_reached: bool
    steps_taken: int
    metadata: dict[str, Any] | None = None


def _encode_metadata(metadata: dict[str, Any] | None) -> np.ndarray:
    raw = "" if metadata is None else json.dumps(metadata, ensure_ascii=False)
    return np.asarray(raw, dtype=str)


def _normalize_mode(mode: str) -> str:
    normalized = str(mode).strip().lower()
    if normalized not in SUPPORTED_ABLATION_MODES:
        raise ValueError(
            f"Unsupported RIPV ablation mode '{mode}'. Expected one of {SUPPORTED_ABLATION_MODES}."
        )
    return normalized


def _requires_cost_provider(mode: str) -> bool:
    return mode in {"exact_projected", "surrogate_projected"}


def _validate_trajectory(trajectory: RipvAblationTrajectory) -> None:
    theta_path = np.asarray(trajectory.theta_path, dtype=np.float64)
    controls_path = np.asarray(trajectory.controls_path, dtype=np.float64)
    theta_grad_path = np.asarray(trajectory.theta_grad_path, dtype=np.float64)

    if theta_path.ndim != 1:
        raise ValueError(f"theta_path must be 1D, got {theta_path.shape}.")
    if controls_path.ndim != 2:
        raise ValueError(f"controls_path must be 2D, got {controls_path.shape}.")
    if theta_grad_path.shape != controls_path.shape:
        raise ValueError(
            "theta_grad_path must match controls_path shape, "
            f"got {theta_grad_path.shape} vs {controls_path.shape}."
        )
    if controls_path.shape[0] != theta_path.shape[0]:
        raise ValueError(
            "theta_path and controls_path must share the same leading dimension."
        )

    transition_count_options = {max(theta_path.shape[0] - 1, 0), theta_path.shape[0]}
    optional_transition_arrays = {
        "driver_grad_path": trajectory.driver_grad_path,
        "projected_theta_grad_path": trajectory.projected_theta_grad_path,
        "step_path": trajectory.step_path,
    }
    for name, values in optional_transition_arrays.items():
        if values is None:
            continue
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError(f"{name} must be 2D, got {array.shape}.")
        if array.shape[1] != controls_path.shape[1]:
            raise ValueError(
                f"{name} must have control dimension {controls_path.shape[1]}, got {array.shape}."
            )
        if array.shape[0] not in transition_count_options:
            raise ValueError(
                f"{name} must have either one row per transition or one row per recorded update; "
                f"expected {sorted(transition_count_options)}, got {array.shape[0]}."
            )

    if trajectory.driver_value_path is not None:
        driver_value_path = np.asarray(trajectory.driver_value_path, dtype=np.float64)
        if driver_value_path.ndim != 1:
            raise ValueError(
                f"driver_value_path must be 1D, got {driver_value_path.shape}."
            )
        if driver_value_path.shape[0] not in transition_count_options:
            raise ValueError(
                "driver_value_path must have either one entry per transition or one entry per recorded update, "
                f"expected {sorted(transition_count_options)}, got {driver_value_path.shape[0]}."
            )


def _validate_evaluation(evaluation: RipvAblationEvaluation, control_dim: int) -> None:
    exact_cost_path = np.asarray(evaluation.exact_cost_path, dtype=np.float64)
    exact_grad_cost_path = np.asarray(evaluation.exact_grad_cost_path, dtype=np.float64)
    cost_drift_path = np.asarray(evaluation.cost_drift_path, dtype=np.float64)

    if exact_cost_path.ndim != 1:
        raise ValueError(f"exact_cost_path must be 1D, got {exact_cost_path.shape}.")
    if exact_grad_cost_path.ndim != 2:
        raise ValueError(
            f"exact_grad_cost_path must be 2D, got {exact_grad_cost_path.shape}."
        )
    if exact_grad_cost_path.shape[1] != control_dim:
        raise ValueError(
            f"exact_grad_cost_path must have control dimension {control_dim}, got {exact_grad_cost_path.shape}."
        )
    if cost_drift_path.ndim != 1:
        raise ValueError(f"cost_drift_path must be 1D, got {cost_drift_path.shape}.")
    if exact_cost_path.shape[0] != exact_grad_cost_path.shape[0]:
        raise ValueError(
            "exact_cost_path and exact_grad_cost_path must share the same leading dimension."
        )
    if cost_drift_path.shape[0] != exact_cost_path.shape[0]:
        raise ValueError(
            "cost_drift_path and exact_cost_path must share the same leading dimension."
        )


def _random_unit_vector(
    rng: np.random.Generator,
    dim: int,
) -> NDArray[np.float64]:
    for _ in range(16):
        vector = rng.normal(size=dim)
        norm = float(np.linalg.norm(vector))
        if norm > 1e-12:
            return np.asarray(vector / norm, dtype=np.float64)
    fallback = np.zeros(dim, dtype=np.float64)
    fallback[0] = 1.0
    return fallback


def _interpolate_scalar_path(
    theta_path: NDArray[np.float64],
    values: NDArray[np.float64],
    query_thetas: NDArray[np.float64],
) -> NDArray[np.float64]:
    theta_unique, unique_indices = np.unique(theta_path, return_index=True)
    values_unique = np.asarray(values, dtype=np.float64)[unique_indices]
    if theta_unique.shape[0] == 1:
        return np.full(query_thetas.shape, values_unique[0], dtype=np.float64)
    return np.asarray(
        np.interp(query_thetas, theta_unique, values_unique),
        dtype=np.float64,
    )


def _interpolate_vector_path(
    theta_path: NDArray[np.float64],
    values: NDArray[np.float64],
    query_thetas: NDArray[np.float64],
) -> NDArray[np.float64]:
    theta_unique, unique_indices = np.unique(theta_path, return_index=True)
    values_unique = np.asarray(values, dtype=np.float64)[unique_indices]
    if theta_unique.shape[0] == 1:
        return np.repeat(values_unique[:1], query_thetas.shape[0], axis=0)
    interpolated = [
        np.interp(query_thetas, theta_unique, values_unique[:, dim])
        for dim in range(values_unique.shape[1])
    ]
    return np.asarray(np.stack(interpolated, axis=1), dtype=np.float64)


def _compare_to_reference(
    reference_trajectory: RipvAblationTrajectory,
    reference_evaluation: RipvAblationEvaluation,
    trajectory: RipvAblationTrajectory,
    evaluation: RipvAblationEvaluation,
    *,
    grid_size: int,
) -> dict[str, Any]:
    ref_theta = np.asarray(reference_trajectory.theta_path, dtype=np.float64)
    cur_theta = np.asarray(trajectory.theta_path, dtype=np.float64)
    ref_theta_unique = np.unique(ref_theta)
    cur_theta_unique = np.unique(cur_theta)

    overlap_start = float(max(ref_theta_unique.min(), cur_theta_unique.min()))
    overlap_stop = float(min(ref_theta_unique.max(), cur_theta_unique.max()))
    if overlap_stop < overlap_start:
        return {
            "available": False,
            "theta_overlap_start": overlap_start,
            "theta_overlap_stop": overlap_stop,
            "sample_count": 0,
        }

    sample_count = max(int(grid_size), 1)
    if overlap_stop == overlap_start:
        query_thetas = np.asarray([overlap_start], dtype=np.float64)
    else:
        query_thetas = np.asarray(
            np.linspace(overlap_start, overlap_stop, sample_count),
            dtype=np.float64,
        )

    ref_controls = _interpolate_vector_path(
        ref_theta,
        np.asarray(reference_trajectory.controls_path, dtype=np.float64),
        query_thetas,
    )
    cur_controls = _interpolate_vector_path(
        cur_theta,
        np.asarray(trajectory.controls_path, dtype=np.float64),
        query_thetas,
    )
    control_l2_distance = np.linalg.norm(cur_controls - ref_controls, axis=1)

    ref_exact_cost = _interpolate_scalar_path(
        ref_theta,
        np.asarray(reference_evaluation.exact_cost_path, dtype=np.float64),
        query_thetas,
    )
    cur_exact_cost = _interpolate_scalar_path(
        cur_theta,
        np.asarray(evaluation.exact_cost_path, dtype=np.float64),
        query_thetas,
    )
    exact_cost_gap = np.abs(cur_exact_cost - ref_exact_cost)

    return {
        "available": True,
        "theta_overlap_start": overlap_start,
        "theta_overlap_stop": overlap_stop,
        "sample_count": int(query_thetas.shape[0]),
        "mean_control_l2_distance": float(np.mean(control_l2_distance)),
        "max_control_l2_distance": float(np.max(control_l2_distance)),
        "mean_exact_cost_gap": float(np.mean(exact_cost_gap)),
        "max_exact_cost_gap": float(np.max(exact_cost_gap)),
    }


def run_ripv_ablation_mode(
    mode: str,
    theta_oracle: ThetaOracle,
    seed: ControlSeed,
    cfg: dict[str, Any],
    *,
    cost_provider: CostGradientProvider | None = None,
    random_seed: int | None = None,
    label: str | None = None,
) -> RipvAblationTrajectory:
    """Run one independent RIPV ablation mode.

    `exact_projected` and `surrogate_projected` require `cost_provider`.
    `random_projected` ignores `cost_provider` and samples a fresh random direction
    per transition using `random_seed`.
    `theta_direct` bypasses orthogonal projection by setting the projected
    direction equal to `grad_theta`.
    """

    validate_control_seed(seed)
    resolved_mode = _normalize_mode(mode)
    if _requires_cost_provider(resolved_mode) and cost_provider is None:
        raise ValueError(f"Mode '{resolved_mode}' requires a cost_provider.")
    if resolved_mode == "random_projected" and random_seed is None:
        raise ValueError("random_projected mode requires random_seed.")

    ripv_cfg = cfg["ripv"]
    theta_scan_cfg = ripv_cfg["theta_scan"]
    projector_cfg = ripv_cfg["projector"]
    stability_cfg = ripv_cfg["stability"]

    start = float(theta_scan_cfg["start"])
    target = float(theta_scan_cfg["target"])
    delta = float(theta_scan_cfg["delta"])
    norm_eps = float(projector_cfg["norm_epsilon"])
    denom_eps = float(stability_cfg["denominator_epsilon"])
    max_steps = int(stability_cfg["max_steps"])
    stop_on_nan = bool(stability_cfg.get("stop_on_nan", True))
    stop_on_theta_overshoot = bool(stability_cfg.get("stop_on_theta_overshoot", True))

    control = np.asarray(seed.control, dtype=np.float64).copy()
    theta = (
        float(seed.theta0)
        if seed.theta0 is not None
        else float(theta_oracle.value(control))
    )
    if theta < start:
        theta = start

    rng = np.random.default_rng(random_seed) if random_seed is not None else None

    theta_path: list[float] = []
    controls_path: list[NDArray[np.float64]] = []
    theta_grad_path: list[NDArray[np.float64]] = []
    driver_grad_path: list[NDArray[np.float64]] = []
    projected_theta_grad_path: list[NDArray[np.float64]] = []
    step_path: list[NDArray[np.float64]] = []
    driver_value_path: list[float] = []

    step_count = 0
    terminated_after_step = False
    while theta <= target and step_count < max_steps:
        theta_value, g_theta = theta_oracle.value_and_grad(control)
        g_theta = np.asarray(g_theta, dtype=np.float64)

        if stop_on_nan:
            numeric_values = [theta_value, *g_theta.tolist()]
            if not np.all(np.isfinite(numeric_values)):
                raise FloatingPointError(
                    "Encountered non-finite theta values during RIPV ablation."
                )

        theta_path.append(float(theta_value))
        controls_path.append(control.copy())
        theta_grad_path.append(g_theta)

        if theta_value >= target:
            break

        driver_value: float | None = None
        if resolved_mode == "theta_direct":
            driver_grad = g_theta.copy()
            g_theta_proj = g_theta.copy()
        elif resolved_mode == "random_projected":
            assert rng is not None
            driver_grad = _random_unit_vector(rng, g_theta.shape[0])
            g_theta_proj = project_theta_grad(driver_grad, g_theta, norm_eps)
        else:
            assert cost_provider is not None
            driver_value, driver_grad = cost_provider.value_and_grad(control)
            driver_grad = np.asarray(driver_grad, dtype=np.float64)
            g_theta_proj = project_theta_grad(driver_grad, g_theta, norm_eps)

        if stop_on_nan:
            numeric_values = [*driver_grad.tolist(), *g_theta_proj.tolist()]
            if driver_value is not None:
                numeric_values.insert(0, driver_value)
            if not np.all(np.isfinite(numeric_values)):
                raise FloatingPointError(
                    "Encountered non-finite driver values during RIPV ablation."
                )

        driver_grad_path.append(np.asarray(driver_grad, dtype=np.float64))
        projected_theta_grad_path.append(np.asarray(g_theta_proj, dtype=np.float64))
        if driver_value is not None:
            driver_value_path.append(float(driver_value))

        step = compute_ripv_step(g_theta, g_theta_proj, delta, denom_eps)
        step_path.append(np.asarray(step, dtype=np.float64))

        next_control = control + step
        next_theta = float(theta_oracle.value(next_control))
        if stop_on_theta_overshoot and next_theta > target + delta:
            control = next_control
            theta = next_theta
            step_count += 1
            terminated_after_step = True
            break

        control = next_control
        theta = next_theta
        step_count += 1

    if terminated_after_step:
        final_theta_value, final_g_theta = theta_oracle.value_and_grad(control)
        final_g_theta = np.asarray(final_g_theta, dtype=np.float64)
        if stop_on_nan:
            numeric_values = [final_theta_value, *final_g_theta.tolist()]
            if not np.all(np.isfinite(numeric_values)):
                raise FloatingPointError(
                    "Encountered non-finite terminal theta values during RIPV ablation."
                )
        theta_path.append(float(final_theta_value))
        controls_path.append(control.copy())
        theta_grad_path.append(final_g_theta)

    resolved_label = label or (
        f"random_projected/seed-{int(random_seed):03d}"
        if resolved_mode == "random_projected" and random_seed is not None
        else resolved_mode
    )
    trajectory = RipvAblationTrajectory(
        label=resolved_label,
        mode=resolved_mode,
        theta_path=np.asarray(theta_path, dtype=np.float64),
        controls_path=np.asarray(controls_path, dtype=np.float64),
        theta_grad_path=np.asarray(theta_grad_path, dtype=np.float64),
        driver_grad_path=np.asarray(driver_grad_path, dtype=np.float64)
        if driver_grad_path
        else None,
        projected_theta_grad_path=np.asarray(
            projected_theta_grad_path, dtype=np.float64
        )
        if projected_theta_grad_path
        else None,
        step_path=np.asarray(step_path, dtype=np.float64) if step_path else None,
        driver_value_path=np.asarray(driver_value_path, dtype=np.float64)
        if driver_value_path
        else None,
        metadata={
            "label": resolved_label,
            "mode": resolved_mode,
            "random_seed": random_seed,
            "theta_start_requested": start,
            "theta_target": target,
            "delta_theta": delta,
            "steps_taken": step_count,
            "stop_on_theta_overshoot": stop_on_theta_overshoot,
        },
    )
    _validate_trajectory(trajectory)
    return trajectory


def evaluate_ablation_trajectory(
    trajectory: RipvAblationTrajectory,
    cfg: dict[str, Any],
    *,
    exact_cost_provider: CostGradientProvider | None = None,
) -> RipvAblationEvaluation:
    """Evaluate an ablation trajectory with the exact/reference cost."""

    _validate_trajectory(trajectory)
    provider = exact_cost_provider or ExactPsdCostProvider()
    controls_path = np.asarray(trajectory.controls_path, dtype=np.float64)
    exact_cost_path = np.asarray(
        [provider.value(control) for control in controls_path],
        dtype=np.float64,
    )
    exact_grad_cost_path = np.asarray(
        [provider.grad(control) for control in controls_path],
        dtype=np.float64,
    )
    cost_drift_path = exact_cost_path - exact_cost_path[0]
    cost_step_change = np.diff(exact_cost_path)
    theta_target = float(cfg["ripv"]["theta_scan"]["target"])
    final_theta = float(np.asarray(trajectory.theta_path, dtype=np.float64)[-1])
    theta_target_error = final_theta - theta_target
    steps_taken = (
        int(trajectory.step_path.shape[0])
        if trajectory.step_path is not None
        else max(int(trajectory.theta_path.shape[0]) - 1, 0)
    )

    evaluation = RipvAblationEvaluation(
        label=trajectory.label,
        mode=trajectory.mode,
        exact_cost_path=exact_cost_path,
        exact_grad_cost_path=exact_grad_cost_path,
        cost_drift_path=cost_drift_path,
        final_cost_drift=float(cost_drift_path[-1]),
        max_abs_cost_drift=float(np.max(np.abs(cost_drift_path))),
        mean_abs_cost_step_change=float(np.mean(np.abs(cost_step_change)))
        if cost_step_change.size > 0
        else 0.0,
        final_theta=final_theta,
        theta_target=theta_target,
        theta_target_error=theta_target_error,
        abs_theta_target_error=abs(theta_target_error),
        target_reached=bool(final_theta >= theta_target),
        steps_taken=steps_taken,
        metadata={
            "label": trajectory.label,
            "mode": trajectory.mode,
        },
    )
    _validate_evaluation(evaluation, controls_path.shape[1])
    return evaluation


def summarize_ablation_suite(
    trajectories: Sequence[RipvAblationTrajectory],
    evaluations: Sequence[RipvAblationEvaluation],
    *,
    reference_label: str = "exact_projected",
    grid_size: int = 64,
) -> dict[str, Any]:
    """Build a JSON-serializable summary for a set of ablation runs."""

    if not trajectories:
        raise ValueError("At least one ablation trajectory is required.")
    if len(trajectories) != len(evaluations):
        raise ValueError(
            "trajectories and evaluations must have the same number of items."
        )

    trajectory_by_label = {trajectory.label: trajectory for trajectory in trajectories}
    evaluation_by_label = {evaluation.label: evaluation for evaluation in evaluations}
    if set(trajectory_by_label) != set(evaluation_by_label):
        raise ValueError(
            "Trajectory labels and evaluation labels must match exactly for summary generation."
        )
    if reference_label not in trajectory_by_label:
        raise ValueError(
            f"reference_label '{reference_label}' was not found in ablation results."
        )

    reference_trajectory = trajectory_by_label[reference_label]
    reference_evaluation = evaluation_by_label[reference_label]

    runs: dict[str, Any] = {}
    mode_groups: dict[str, list[dict[str, Any]]] = {}

    for trajectory in trajectories:
        evaluation = evaluation_by_label[trajectory.label]
        trajectory_vs_reference = _compare_to_reference(
            reference_trajectory,
            reference_evaluation,
            trajectory,
            evaluation,
            grid_size=grid_size,
        )
        if trajectory.label == reference_label:
            trajectory_vs_reference = {
                "available": True,
                "theta_overlap_start": float(np.min(trajectory.theta_path)),
                "theta_overlap_stop": float(np.max(trajectory.theta_path)),
                "sample_count": int(max(grid_size, 1)),
                "mean_control_l2_distance": 0.0,
                "max_control_l2_distance": 0.0,
                "mean_exact_cost_gap": 0.0,
                "max_exact_cost_gap": 0.0,
            }

        run_summary = {
            "label": trajectory.label,
            "mode": trajectory.mode,
            "random_seed": None
            if trajectory.metadata is None
            else trajectory.metadata.get("random_seed"),
            "state_count": int(trajectory.theta_path.shape[0]),
            "steps_taken": int(evaluation.steps_taken),
            "final_theta": float(evaluation.final_theta),
            "theta_target": float(evaluation.theta_target),
            "theta_target_error": float(evaluation.theta_target_error),
            "abs_theta_target_error": float(evaluation.abs_theta_target_error),
            "target_reached": bool(evaluation.target_reached),
            "final_cost_drift": float(evaluation.final_cost_drift),
            "max_abs_cost_drift": float(evaluation.max_abs_cost_drift),
            "mean_abs_cost_step_change": float(evaluation.mean_abs_cost_step_change),
            "trajectory_vs_reference": trajectory_vs_reference,
        }
        runs[trajectory.label] = run_summary
        mode_groups.setdefault(trajectory.mode, []).append(run_summary)

    aggregated_groups: dict[str, Any] = {}
    for mode, items in mode_groups.items():
        final_cost_drift = np.asarray(
            [item["final_cost_drift"] for item in items], dtype=np.float64
        )
        max_abs_cost_drift = np.asarray(
            [item["max_abs_cost_drift"] for item in items], dtype=np.float64
        )
        abs_theta_target_error = np.asarray(
            [item["abs_theta_target_error"] for item in items], dtype=np.float64
        )
        target_reached = np.asarray(
            [1.0 if item["target_reached"] else 0.0 for item in items],
            dtype=np.float64,
        )
        control_l2_distance = np.asarray(
            [
                item["trajectory_vs_reference"].get("mean_control_l2_distance", np.nan)
                for item in items
            ],
            dtype=np.float64,
        )
        exact_cost_gap = np.asarray(
            [
                item["trajectory_vs_reference"].get("mean_exact_cost_gap", np.nan)
                for item in items
            ],
            dtype=np.float64,
        )

        aggregated_groups[mode] = {
            "count": len(items),
            "labels": [item["label"] for item in items],
            "target_reached_rate": float(np.mean(target_reached)),
            "mean_final_cost_drift": float(np.mean(final_cost_drift)),
            "std_final_cost_drift": float(np.std(final_cost_drift)),
            "mean_max_abs_cost_drift": float(np.mean(max_abs_cost_drift)),
            "std_max_abs_cost_drift": float(np.std(max_abs_cost_drift)),
            "mean_abs_theta_target_error": float(np.mean(abs_theta_target_error)),
            "std_abs_theta_target_error": float(np.std(abs_theta_target_error)),
            "mean_control_l2_distance_to_reference": float(
                np.nanmean(control_l2_distance)
            ),
            "mean_exact_cost_gap_to_reference": float(np.nanmean(exact_cost_gap)),
        }

    return {
        "reference_label": reference_label,
        "grid_size": int(grid_size),
        "runs": runs,
        "mode_groups": aggregated_groups,
    }


def save_ablation_trajectory_npz(
    path: str | Path,
    trajectory: RipvAblationTrajectory,
) -> None:
    """Persist an ablation trajectory to a dedicated NPZ artifact."""

    _validate_trajectory(trajectory)
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "label": np.asarray(trajectory.label, dtype=str),
        "mode": np.asarray(trajectory.mode, dtype=str),
        "theta_path": np.asarray(trajectory.theta_path, dtype=np.float64),
        "controls_path": np.asarray(trajectory.controls_path, dtype=np.float64),
        "theta_grad_path": np.asarray(trajectory.theta_grad_path, dtype=np.float64),
        "meta_json": _encode_metadata(trajectory.metadata),
    }
    if trajectory.driver_grad_path is not None:
        payload["driver_grad_path"] = np.asarray(
            trajectory.driver_grad_path,
            dtype=np.float64,
        )
    if trajectory.projected_theta_grad_path is not None:
        payload["projected_theta_grad_path"] = np.asarray(
            trajectory.projected_theta_grad_path,
            dtype=np.float64,
        )
    if trajectory.step_path is not None:
        payload["step_path"] = np.asarray(trajectory.step_path, dtype=np.float64)
    if trajectory.driver_value_path is not None:
        payload["driver_value_path"] = np.asarray(
            trajectory.driver_value_path,
            dtype=np.float64,
        )

    np.savez_compressed(resolved, **payload)


def save_ablation_evaluation_npz(
    path: str | Path,
    evaluation: RipvAblationEvaluation,
) -> None:
    """Persist exact re-evaluation outputs for an ablation trajectory."""

    control_dim = int(np.asarray(evaluation.exact_grad_cost_path).shape[1])
    _validate_evaluation(evaluation, control_dim)
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "label": np.asarray(evaluation.label, dtype=str),
        "mode": np.asarray(evaluation.mode, dtype=str),
        "exact_cost_path": np.asarray(evaluation.exact_cost_path, dtype=np.float64),
        "exact_grad_cost_path": np.asarray(
            evaluation.exact_grad_cost_path,
            dtype=np.float64,
        ),
        "cost_drift_path": np.asarray(evaluation.cost_drift_path, dtype=np.float64),
        "final_cost_drift": np.asarray(evaluation.final_cost_drift, dtype=np.float64),
        "max_abs_cost_drift": np.asarray(
            evaluation.max_abs_cost_drift,
            dtype=np.float64,
        ),
        "mean_abs_cost_step_change": np.asarray(
            evaluation.mean_abs_cost_step_change,
            dtype=np.float64,
        ),
        "final_theta": np.asarray(evaluation.final_theta, dtype=np.float64),
        "theta_target": np.asarray(evaluation.theta_target, dtype=np.float64),
        "theta_target_error": np.asarray(
            evaluation.theta_target_error,
            dtype=np.float64,
        ),
        "abs_theta_target_error": np.asarray(
            evaluation.abs_theta_target_error,
            dtype=np.float64,
        ),
        "target_reached": np.asarray(int(evaluation.target_reached), dtype=np.int64),
        "steps_taken": np.asarray(evaluation.steps_taken, dtype=np.int64),
        "meta_json": _encode_metadata(evaluation.metadata),
    }
    np.savez_compressed(resolved, **payload)


__all__ = [
    "RipvAblationEvaluation",
    "RipvAblationTrajectory",
    "SUPPORTED_ABLATION_MODES",
    "evaluate_ablation_trajectory",
    "run_ripv_ablation_mode",
    "save_ablation_evaluation_npz",
    "save_ablation_trajectory_npz",
    "summarize_ablation_suite",
]
