"""High-level RIPV runner implementation."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..data.contracts import (
    COST_NAME_PSD_LOSS_TOTAL,
    ControlSeed,
    TrajectoryArtifact,
    validate_control_seed,
)
from ..oracles.cost_provider import CostGradientProvider
from ..oracles.theta_oracle import ThetaOracle
from .projector import project_theta_grad
from .stepper import compute_ripv_step


def run_ripv_scan(
    cost_provider: CostGradientProvider,
    theta_oracle: ThetaOracle,
    seed: ControlSeed,
    cfg: dict[str, Any],
) -> TrajectoryArtifact:
    """Run a canonical RIPV scan using a cost provider and theta oracle."""

    validate_control_seed(seed)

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

    theta_path: list[float] = []
    controls_path: list[np.ndarray] = []
    cost_path: list[float] = []
    grad_cost_path: list[np.ndarray] = []
    grad_theta_path: list[np.ndarray] = []
    projected_theta_grad_path: list[np.ndarray] = []
    step_path: list[np.ndarray] = []

    step_count = 0
    terminated_after_step = False
    while theta <= target and step_count < max_steps:
        cost_value, g_cost = cost_provider.value_and_grad(control)
        theta_value, g_theta = theta_oracle.value_and_grad(control)

        if stop_on_nan:
            numeric_values = [
                cost_value,
                theta_value,
                *g_cost.tolist(),
                *g_theta.tolist(),
            ]
            if not np.all(np.isfinite(numeric_values)):
                raise FloatingPointError(
                    "Encountered non-finite values during RIPV scan."
                )

        theta_path.append(float(theta_value))
        controls_path.append(control.copy())
        cost_path.append(float(cost_value))
        grad_cost_path.append(np.asarray(g_cost, dtype=np.float64))
        grad_theta_path.append(np.asarray(g_theta, dtype=np.float64))

        if theta_value >= target:
            break

        g_theta_proj = project_theta_grad(g_cost, g_theta, norm_eps)
        projected_theta_grad_path.append(np.asarray(g_theta_proj, dtype=np.float64))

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
        final_cost_value, final_g_cost = cost_provider.value_and_grad(control)
        final_theta_value, final_g_theta = theta_oracle.value_and_grad(control)

        if stop_on_nan:
            numeric_values = [
                final_cost_value,
                final_theta_value,
                *final_g_cost.tolist(),
                *final_g_theta.tolist(),
            ]
            if not np.all(np.isfinite(numeric_values)):
                raise FloatingPointError(
                    "Encountered non-finite values while recording the terminal RIPV state."
                )

        theta_path.append(float(final_theta_value))
        controls_path.append(control.copy())
        cost_path.append(float(final_cost_value))
        grad_cost_path.append(np.asarray(final_g_cost, dtype=np.float64))
        grad_theta_path.append(np.asarray(final_g_theta, dtype=np.float64))

    metadata = {
        "cost_name": COST_NAME_PSD_LOSS_TOTAL,
        "max_steps": max_steps,
        "steps_taken": len(cost_path),
        "theta_start_requested": start,
        "theta_target": target,
        "delta_theta": delta,
    }

    grad_cost_array = (
        np.asarray(grad_cost_path, dtype=np.float64) if grad_cost_path else None
    )
    grad_theta_array = (
        np.asarray(grad_theta_path, dtype=np.float64) if grad_theta_path else None
    )
    projected_array = (
        np.asarray(projected_theta_grad_path, dtype=np.float64)
        if projected_theta_grad_path
        else None
    )
    step_array = np.asarray(step_path, dtype=np.float64) if step_path else None

    expected_transition_count = len(step_path)

    if (
        projected_array is not None
        and projected_array.shape[0] != expected_transition_count
    ):
        raise RuntimeError("Projected theta gradient history has inconsistent length.")

    if step_array is not None and step_array.shape[0] != expected_transition_count:
        raise RuntimeError("Step history has inconsistent length.")

    return TrajectoryArtifact(
        theta_path=np.asarray(theta_path, dtype=np.float64),
        controls_path=np.asarray(controls_path, dtype=np.float64),
        cost_path=np.asarray(cost_path, dtype=np.float64),
        cost_name=COST_NAME_PSD_LOSS_TOTAL,
        grad_cost_path=grad_cost_array,
        grad_theta_path=grad_theta_array,
        projected_theta_grad_path=projected_array,
        step_path=step_array,
        metadata=metadata,
    )
