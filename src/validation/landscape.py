"""Validation landscapes generated from canonical pulse-family trajectories."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from rpqg.core import Rx
from rpqg.noise import generate_noise_batch
from rpqg.validation import generate_fidelity_landscape

from ..data.contracts import ValidationLandscapeArtifact
from ..reference.sqr import baseline, model_config, pulse_model
from ..validation.family import build_params_fn


def _generate_noise_samples(num_samples: int, seed: int) -> jnp.ndarray:
    """Generate normalized noise samples using the reference PSD configuration."""

    noise_batch = generate_noise_batch(
        target_psd_func=model_config.noise_psd_normalized,
        freq_range=(float(model_config.omega_min), float(model_config.omega_max)),
        fs=model_config.Nt / model_config.Tf,
        duration=model_config.Tf,
        num_samples=num_samples,
        num_freqs=500,
        seed=seed,
        normalize_rms=True,
    )
    noise_mid = 0.5 * (noise_batch[:, :-1] + noise_batch[:, 1:])
    return jnp.asarray(noise_mid)


def _target_gate(theta: float) -> jnp.ndarray:
    """Return target unitary for the reference `RX(theta)` gate."""

    return jnp.asarray(Rx(theta), dtype=jnp.complex128)


def _result_to_artifact(
    result: dict[str, Any], *, method: str, metadata: dict[str, Any]
) -> ValidationLandscapeArtifact:
    """Convert rpqg landscape output into canonical artifact dataclass."""

    std_fidelities = result.get("std_fidelities")
    return ValidationLandscapeArtifact(
        target_angles=np.asarray(result["target_angles"], dtype=np.float64),
        noise_strengths=np.asarray(result["noise_strengths"], dtype=np.float64),
        avg_fidelities=np.asarray(result["avg_fidelities"], dtype=np.float64),
        avg_infidelities=np.asarray(result["avg_infidelities"], dtype=np.float64),
        std_fidelities=None
        if std_fidelities is None
        else np.asarray(std_fidelities, dtype=np.float64),
        method=method,
        metadata=metadata,
    )


def validate_trajectory_landscape(
    trajectory,
    cfg: dict[str, Any],
) -> ValidationLandscapeArtifact:
    """Generate a robust fidelity landscape from a canonical trajectory artifact."""

    validation_cfg = cfg["validation"]
    params_fn = build_params_fn(
        trajectory, kind=str(validation_cfg.get("interpolation_kind", "linear"))
    )
    noise_cfg = validation_cfg["noise"]
    noise_strengths = jnp.asarray(validation_cfg["noise_strengths"], dtype=jnp.float64)
    noise_samples = _generate_noise_samples(
        int(noise_cfg["num_samples"]), int(noise_cfg["seed"])
    )

    theta_min = float(np.min(trajectory.theta_path))
    theta_max = float(np.max(trajectory.theta_path))
    result = generate_fidelity_landscape(
        pulse_fn=lambda params: pulse_model.pulse(np.asarray(params, dtype=np.float64)),
        params_fn=lambda theta: params_fn(theta),
        target_fn=_target_gate,
        theta_range=(theta_min, theta_max),
        noise_strengths=noise_strengths,
        noise_samples=noise_samples,
        rho0=None,
        dts=jnp.diff(model_config.ts),
        H0=model_config.H0,
        Hcs=model_config.Hcs,
        Vns=model_config.Vns,
        n_thetas=int(validation_cfg["landscape"]["n_thetas"]),
        progress=False,
        use_jit=True,
    )

    metadata = {
        "method": "robust",
        "num_noise_samples": int(noise_cfg["num_samples"]),
        "noise_seed": int(noise_cfg["seed"]),
    }
    return _result_to_artifact(result, method="robust", metadata=metadata)


def validate_baseline_landscape(cfg: dict[str, Any]) -> ValidationLandscapeArtifact:
    """Generate a baseline fidelity landscape using the DC-envelope RX control family."""

    validation_cfg = cfg["validation"]
    noise_cfg = validation_cfg["noise"]
    noise_strengths = jnp.asarray(validation_cfg["noise_strengths"], dtype=jnp.float64)
    noise_samples = _generate_noise_samples(
        int(noise_cfg["num_samples"]), int(noise_cfg["seed"])
    )

    theta_scan = cfg["ripv"]["theta_scan"]
    theta_min = float(theta_scan["start"])
    theta_max = float(theta_scan["target"])
    result = generate_fidelity_landscape(
        pulse_fn=lambda params: pulse_model.pulse(np.asarray(params, dtype=np.float64)),
        params_fn=lambda theta: baseline.baseline_control(theta),
        target_fn=_target_gate,
        theta_range=(theta_min, theta_max),
        noise_strengths=noise_strengths,
        noise_samples=noise_samples,
        rho0=None,
        dts=jnp.diff(model_config.ts),
        H0=model_config.H0,
        Hcs=model_config.Hcs,
        Vns=model_config.Vns,
        n_thetas=int(validation_cfg["landscape"]["n_thetas"]),
        progress=False,
        use_jit=True,
    )

    metadata = {
        "method": "baseline",
        "baseline_mode": validation_cfg["baseline"]["mode"],
        "num_noise_samples": int(noise_cfg["num_samples"]),
        "noise_seed": int(noise_cfg["seed"]),
    }
    return _result_to_artifact(result, method="baseline", metadata=metadata)
