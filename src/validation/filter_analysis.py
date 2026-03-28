"""Filter-function analysis routines for canonical trajectory artifacts."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from rpqg.filter_function import calcu_psd_Vns, calcu_robust_infide_Vns

from ..data.contracts import FilterAnalysisArtifact
from ..reference.sqr import baseline, model_config, pulse_model
from ..validation.family import build_params_fn


def _compute_filter_function(
    control: np.ndarray, ws: jnp.ndarray
) -> tuple[float, np.ndarray]:
    ucs_ts = pulse_model.pulse(control)
    result = calcu_robust_infide_Vns(
        ucs_ts=ucs_ts,
        dim=model_config.DYNAMICS_CONFIG_ENV["dim"],
        P=model_config.DYNAMICS_CONFIG_ENV["P"],
        ts=model_config.ts,
        dts=jnp.diff(model_config.ts),
        ws=ws,
        H0=model_config.H0,
        Hcs=model_config.Hcs,
        Vns=model_config.Vns,
        S_Vns_ws=jnp.asarray(
            [model_config.noise_psd_normalized(ws)], dtype=jnp.float64
        ),
        return_structured=False,
    )
    roi = float(jnp.sum(result[1]))

    ff_result = calcu_psd_Vns(
        ucs_ts=ucs_ts,
        dim=model_config.DYNAMICS_CONFIG_ENV["dim"],
        P=model_config.DYNAMICS_CONFIG_ENV["P"],
        ts=model_config.ts,
        dts=jnp.diff(model_config.ts),
        ws=ws,
        H0=model_config.H0,
        Hcs=model_config.Hcs,
        Vns=model_config.Vns,
    )
    filter_functions = np.asarray(ff_result.filter_functions, dtype=np.float64)
    return roi, filter_functions[0]


def analyze_single_theta(
    trajectory, theta: float, cfg: dict[str, Any]
) -> FilterAnalysisArtifact:
    """Analyze robust and baseline filter functions at a single target angle."""

    params_fn = build_params_fn(
        trajectory, kind=str(cfg["validation"].get("interpolation_kind", "linear"))
    )
    robust_control = np.asarray(params_fn(theta), dtype=np.float64)
    baseline_control = baseline.baseline_control(theta)
    ws = model_config.ws_env
    psd = np.asarray(model_config.noise_psd_normalized(ws), dtype=np.float64)

    robust_roi, robust_ff = _compute_filter_function(robust_control, ws)
    baseline_roi, baseline_ff = _compute_filter_function(baseline_control, ws)
    robust_integrand = robust_ff * psd
    baseline_integrand = baseline_ff * psd

    metadata = {
        "theta": float(theta),
        "baseline_mode": cfg["validation"]["baseline"]["mode"],
    }
    return FilterAnalysisArtifact(
        theta=float(theta),
        ws=np.asarray(ws, dtype=np.float64),
        psd=np.asarray(psd, dtype=np.float64),
        robust_ff=np.asarray(robust_ff, dtype=np.float64),
        baseline_ff=np.asarray(baseline_ff, dtype=np.float64),
        robust_integrand=np.asarray(robust_integrand, dtype=np.float64),
        baseline_integrand=np.asarray(baseline_integrand, dtype=np.float64),
        robust_roi=float(robust_roi),
        baseline_roi=float(baseline_roi),
        robust_control=robust_control,
        baseline_control=baseline_control,
        metadata=metadata,
    )


def analyze_theta_grid(trajectory, cfg: dict[str, Any]) -> dict[str, Any]:
    """Analyze filter functions over a small grid of representative theta values."""

    theta_path = np.asarray(trajectory.theta_path, dtype=np.float64)
    if theta_path.size == 0:
        raise ValueError("Trajectory is empty; cannot analyze filter functions.")

    theta_samples = np.linspace(float(theta_path.min()), float(theta_path.max()), 5)
    analyses = [
        analyze_single_theta(trajectory, float(theta), cfg) for theta in theta_samples
    ]
    return {
        "theta_samples": np.asarray(theta_samples, dtype=np.float64),
        "robust_roi": np.asarray(
            [artifact.robust_roi for artifact in analyses], dtype=np.float64
        ),
        "baseline_roi": np.asarray(
            [artifact.baseline_roi for artifact in analyses], dtype=np.float64
        ),
        "artifacts": analyses,
    }
