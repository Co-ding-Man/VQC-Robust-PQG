"""Single-theta pulse validation for RIPV ablation trajectories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from rpqg.validation import compute_fidelity_statistics

from ..data.contracts import ValidationLandscapeArtifact
from ..io.canonical_npz import save_landscape_npz
from ..reference.sqr import baseline, model_config, pulse_model
from .landscape import _generate_noise_samples, _target_gate

_RHO0_PLACEHOLDER = jnp.eye(2, dtype=jnp.complex128)


def _decode_optional_json(value: np.ndarray | None) -> dict[str, Any] | None:
    if value is None:
        return None
    raw = value.item() if value.shape == () else value.tolist()
    if raw in (None, ""):
        return None
    return json.loads(raw)


def _decode_optional_string(value: np.ndarray | None) -> str | None:
    if value is None:
        return None
    raw = value.item() if value.shape == () else value.tolist()
    return None if raw in (None, "") else str(raw)


def load_ablation_trajectory_npz(path: str | Path) -> dict[str, Any]:
    """Load a RIPV ablation trajectory NPZ artifact."""

    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Ablation trajectory file not found: {resolved}")

    with np.load(resolved, allow_pickle=False) as data:
        required = {"label", "mode", "theta_path", "controls_path", "theta_grad_path"}
        missing = required - set(data.files)
        if missing:
            raise KeyError(
                f"Missing required ablation trajectory keys in {resolved}: {sorted(missing)}"
            )

        payload = {
            "label": _decode_optional_string(data["label"]),
            "mode": _decode_optional_string(data["mode"]),
            "theta_path": np.asarray(data["theta_path"], dtype=np.float64),
            "controls_path": np.asarray(data["controls_path"], dtype=np.float64),
            "theta_grad_path": np.asarray(data["theta_grad_path"], dtype=np.float64),
            "driver_grad_path": np.asarray(data["driver_grad_path"], dtype=np.float64)
            if "driver_grad_path" in data
            else None,
            "projected_theta_grad_path": np.asarray(
                data["projected_theta_grad_path"], dtype=np.float64
            )
            if "projected_theta_grad_path" in data
            else None,
            "step_path": np.asarray(data["step_path"], dtype=np.float64)
            if "step_path" in data
            else None,
            "driver_value_path": np.asarray(data["driver_value_path"], dtype=np.float64)
            if "driver_value_path" in data
            else None,
            "metadata": _decode_optional_json(data["meta_json"])
            if "meta_json" in data
            else None,
        }
    return payload


def discover_ablation_trajectory_paths(analysis_root: str | Path) -> dict[str, Path]:
    """Discover all saved ablation trajectories under analysis/ripv_ablation."""

    root = Path(analysis_root)
    if not root.exists():
        raise FileNotFoundError(f"Ablation analysis root not found: {root}")

    matches = sorted(root.glob("**/trajectory.npz"))
    if not matches:
        raise FileNotFoundError(f"No ablation trajectories found under: {root}")

    discovered: dict[str, Path] = {}
    for path in matches:
        relative_parent = path.parent.relative_to(root)
        label = relative_parent.as_posix()
        discovered[label] = path
    return discovered


def _build_ablation_params_fn(
    theta_path: np.ndarray,
    controls_path: np.ndarray,
):
    theta_path = np.asarray(theta_path, dtype=np.float64).reshape(-1)
    controls_path = np.asarray(controls_path, dtype=np.float64)
    if controls_path.ndim != 2:
        raise ValueError(
            f"controls_path must be 2D for ablation interpolation, got {controls_path.shape}."
        )
    if theta_path.shape[0] != controls_path.shape[0]:
        raise ValueError(
            "theta_path and controls_path must share the same leading dimension "
            f"for ablation interpolation, got {theta_path.shape[0]} and {controls_path.shape[0]}."
        )

    theta_unique, unique_indices = np.unique(theta_path, return_index=True)
    controls_unique = controls_path[unique_indices]
    if theta_unique.shape[0] == 0:
        raise ValueError("Ablation trajectory is empty and cannot be interpolated.")

    def params_fn(theta: float) -> np.ndarray:
        theta_value = float(theta)
        if theta_unique.shape[0] == 1:
            return np.asarray(controls_unique[0], dtype=np.float64)
        if theta_value < float(theta_unique.min()) or theta_value > float(
            theta_unique.max()
        ):
            raise ValueError(
                f"Requested theta={theta_value} lies outside trajectory range "
                f"[{float(theta_unique.min())}, {float(theta_unique.max())}]."
            )
        interpolated = [
            np.interp(theta_value, theta_unique, controls_unique[:, dim])
            for dim in range(controls_unique.shape[1])
        ]
        return np.asarray(interpolated, dtype=np.float64)

    return params_fn


def _build_single_theta_artifact(
    *,
    theta: float,
    noise_strengths: np.ndarray,
    avg_fidelities: np.ndarray,
    avg_infidelities: np.ndarray,
    std_fidelities: np.ndarray,
    method: str,
    metadata: dict[str, Any],
) -> ValidationLandscapeArtifact:
    return ValidationLandscapeArtifact(
        target_angles=np.asarray([theta], dtype=np.float64),
        noise_strengths=np.asarray(noise_strengths, dtype=np.float64),
        avg_fidelities=np.asarray(avg_fidelities, dtype=np.float64).reshape(1, -1),
        avg_infidelities=np.asarray(avg_infidelities, dtype=np.float64).reshape(1, -1),
        std_fidelities=np.asarray(std_fidelities, dtype=np.float64).reshape(1, -1),
        method=method,
        metadata=metadata,
    )


def validate_ablation_single_theta_landscape(
    trajectory_path: str | Path,
    theta: float,
    cfg: dict[str, Any],
) -> ValidationLandscapeArtifact:
    """Evaluate one ablation trajectory at a single theta across noise strengths."""

    trajectory_path = Path(trajectory_path)
    ablation = load_ablation_trajectory_npz(trajectory_path)

    validation_cfg = cfg["validation"]
    params_fn = _build_ablation_params_fn(
        ablation["theta_path"],
        ablation["controls_path"],
    )
    control = np.asarray(params_fn(float(theta)), dtype=np.float64)
    pulse = jnp.asarray(pulse_model.pulse(control), dtype=jnp.float64)

    noise_cfg = validation_cfg["noise"]
    noise_strengths = np.asarray(validation_cfg["noise_strengths"], dtype=np.float64)
    noise_samples = _generate_noise_samples(
        int(noise_cfg["num_samples"]),
        int(noise_cfg["seed"]),
    )
    target = _target_gate(float(theta))

    means: list[float] = []
    stds: list[float] = []
    mins: list[float] = []
    maxs: list[float] = []
    for strength in noise_strengths:
        stats = compute_fidelity_statistics(
            pulse,
            noise_samples * float(strength),
            target,
            _RHO0_PLACEHOLDER,
            jnp.diff(model_config.ts),
            model_config.H0,
            model_config.Hcs,
            model_config.Vns,
            validate=False,
        )
        means.append(float(np.asarray(stats["mean"])))
        stds.append(float(np.asarray(stats["std"])))
        mins.append(float(np.asarray(stats["min"])))
        maxs.append(float(np.asarray(stats["max"])))

    avg_fidelities = np.asarray(means, dtype=np.float64)
    avg_infidelities = 1.0 - avg_fidelities
    std_fidelities = np.asarray(stds, dtype=np.float64)

    metadata = {
        "label": ablation["label"],
        "mode": ablation["mode"],
        "trajectory_path": str(trajectory_path),
        "theta": float(theta),
        "control": control.tolist(),
        "num_noise_samples": int(noise_cfg["num_samples"]),
        "noise_seed": int(noise_cfg["seed"]),
        "fidelity_min": mins,
        "fidelity_max": maxs,
    }
    if ablation["metadata"] is not None:
        metadata["ablation_metadata"] = ablation["metadata"]

    return _build_single_theta_artifact(
        theta=float(theta),
        noise_strengths=noise_strengths,
        avg_fidelities=avg_fidelities,
        avg_infidelities=avg_infidelities,
        std_fidelities=std_fidelities,
        method="ablation_single_theta",
        metadata=metadata,
    )


def validate_baseline_single_theta_landscape(
    theta: float,
    cfg: dict[str, Any],
) -> ValidationLandscapeArtifact:
    """Evaluate the baseline control family at a single theta across noise strengths."""

    validation_cfg = cfg["validation"]
    noise_cfg = validation_cfg["noise"]
    noise_strengths = np.asarray(validation_cfg["noise_strengths"], dtype=np.float64)
    noise_samples = _generate_noise_samples(
        int(noise_cfg["num_samples"]),
        int(noise_cfg["seed"]),
    )

    control = np.asarray(baseline.baseline_control(float(theta)), dtype=np.float64)
    pulse = jnp.asarray(pulse_model.pulse(control), dtype=jnp.float64)
    target = _target_gate(float(theta))

    means: list[float] = []
    stds: list[float] = []
    mins: list[float] = []
    maxs: list[float] = []
    for strength in noise_strengths:
        stats = compute_fidelity_statistics(
            pulse,
            noise_samples * float(strength),
            target,
            _RHO0_PLACEHOLDER,
            jnp.diff(model_config.ts),
            model_config.H0,
            model_config.Hcs,
            model_config.Vns,
            validate=False,
        )
        means.append(float(np.asarray(stats["mean"])))
        stds.append(float(np.asarray(stats["std"])))
        mins.append(float(np.asarray(stats["min"])))
        maxs.append(float(np.asarray(stats["max"])))

    avg_fidelities = np.asarray(means, dtype=np.float64)
    avg_infidelities = 1.0 - avg_fidelities
    std_fidelities = np.asarray(stds, dtype=np.float64)

    metadata = {
        "label": "baseline",
        "mode": str(validation_cfg.get("baseline", {}).get("mode", "dc_enveloped_rx")),
        "theta": float(theta),
        "control": control.tolist(),
        "num_noise_samples": int(noise_cfg["num_samples"]),
        "noise_seed": int(noise_cfg["seed"]),
        "fidelity_min": mins,
        "fidelity_max": maxs,
    }

    return _build_single_theta_artifact(
        theta=float(theta),
        noise_strengths=noise_strengths,
        avg_fidelities=avg_fidelities,
        avg_infidelities=avg_infidelities,
        std_fidelities=std_fidelities,
        method="baseline_single_theta",
        metadata=metadata,
    )


def aggregate_single_theta_landscapes(
    artifacts: list[ValidationLandscapeArtifact],
    *,
    label: str,
    mode: str,
) -> ValidationLandscapeArtifact:
    """Aggregate multiple single-theta landscapes, typically random seeds."""

    if not artifacts:
        raise ValueError("At least one artifact is required for aggregation.")

    theta_arrays = [
        np.asarray(artifact.target_angles, dtype=np.float64) for artifact in artifacts
    ]
    noise_arrays = [
        np.asarray(artifact.noise_strengths, dtype=np.float64) for artifact in artifacts
    ]
    if not all(np.allclose(theta_arrays[0], arr) for arr in theta_arrays[1:]):
        raise ValueError(
            "All artifacts must share the same target_angles for aggregation."
        )
    if not all(np.allclose(noise_arrays[0], arr) for arr in noise_arrays[1:]):
        raise ValueError(
            "All artifacts must share the same noise_strengths for aggregation."
        )

    fidelity_stack = np.asarray(
        [
            np.asarray(artifact.avg_fidelities, dtype=np.float64).reshape(1, -1)[0]
            for artifact in artifacts
        ],
        dtype=np.float64,
    )
    infidelity_stack = np.asarray(
        [
            np.asarray(artifact.avg_infidelities, dtype=np.float64).reshape(1, -1)[0]
            for artifact in artifacts
        ],
        dtype=np.float64,
    )

    metadata = {
        "label": label,
        "mode": mode,
        "source_labels": [
            artifact.metadata.get("label") if artifact.metadata else None
            for artifact in artifacts
        ],
        "count": len(artifacts),
    }
    return ValidationLandscapeArtifact(
        target_angles=np.asarray(theta_arrays[0], dtype=np.float64),
        noise_strengths=np.asarray(noise_arrays[0], dtype=np.float64),
        avg_fidelities=np.mean(fidelity_stack, axis=0, keepdims=True),
        avg_infidelities=np.mean(infidelity_stack, axis=0, keepdims=True),
        std_fidelities=np.std(fidelity_stack, axis=0, keepdims=True),
        method="ablation_single_theta_aggregate",
        metadata=metadata,
    )


def summarize_single_theta_landscapes(
    artifacts: dict[str, ValidationLandscapeArtifact],
) -> dict[str, Any]:
    """Build a summary for a set of single-theta ablation validation results."""

    if not artifacts:
        raise ValueError("At least one single-theta landscape artifact is required.")

    summary: dict[str, Any] = {"runs": {}}
    for label, artifact in artifacts.items():
        fidelities = np.asarray(artifact.avg_fidelities, dtype=np.float64).reshape(-1)
        noise_strengths = np.asarray(artifact.noise_strengths, dtype=np.float64)
        std_fidelities = None
        if artifact.std_fidelities is not None:
            std_fidelities = np.asarray(
                artifact.std_fidelities, dtype=np.float64
            ).reshape(-1)

        auc = (
            float(np.trapz(fidelities, noise_strengths))
            if noise_strengths.size > 1
            else float(fidelities[0])
        )
        summary["runs"][label] = {
            "label": label,
            "method": artifact.method,
            "theta": float(
                np.asarray(artifact.target_angles, dtype=np.float64).reshape(-1)[0]
            ),
            "fidelity_at_zero_noise": float(fidelities[0]),
            "fidelity_at_max_noise": float(fidelities[-1]),
            "mean_fidelity_across_noise": float(np.mean(fidelities)),
            "min_fidelity_across_noise": float(np.min(fidelities)),
            "auc_fidelity_vs_noise": auc,
            "std_at_zero_noise": None
            if std_fidelities is None
            else float(std_fidelities[0]),
            "std_at_max_noise": None
            if std_fidelities is None
            else float(std_fidelities[-1]),
        }
    return summary


def save_single_theta_landscape_npz(
    path: str | Path,
    artifact: ValidationLandscapeArtifact,
) -> None:
    """Persist a single-theta landscape using the canonical landscape writer."""

    save_landscape_npz(path, artifact)
