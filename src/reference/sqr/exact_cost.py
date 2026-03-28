"""Exact `psd_loss_total` reference computations backed by JAX autodiff."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from rpqg.filter_function import calcu_robust_infide_Vns

from . import model_config, pulse_model


def _as_control_array(control: NDArray[np.float64]) -> jnp.ndarray:
    array = jnp.asarray(control, dtype=jnp.float64)
    if array.shape != (model_config.N_PARAMS,):
        raise ValueError(
            f"Control vector must have shape ({model_config.N_PARAMS},), got {array.shape}."
        )
    return array


def _exact_psd_loss_total_jax(control: jnp.ndarray) -> jnp.ndarray:
    ucs_ts = pulse_model.pulse(control)
    result = calcu_robust_infide_Vns(
        ucs_ts=ucs_ts,
        dim=model_config.DYNAMICS_CONFIG_ROI["dim"],
        P=model_config.DYNAMICS_CONFIG_ROI["P"],
        ts=model_config.DYNAMICS_CONFIG_ROI["ts"],
        dts=jnp.diff(model_config.DYNAMICS_CONFIG_ROI["ts"]),
        ws=model_config.DYNAMICS_CONFIG_ROI["ws"],
        H0=model_config.DYNAMICS_CONFIG_ROI["H0"],
        Hcs=model_config.DYNAMICS_CONFIG_ROI["Hcs"],
        Vns=model_config.DYNAMICS_CONFIG_ROI["Vns"],
        S_Vns_ws=model_config.S_Vns_ws_roi,
        return_structured=False,
    )
    psd_losses = result[1]
    return jnp.sum(psd_losses)


_exact_value_and_grad = jax.jit(jax.value_and_grad(_exact_psd_loss_total_jax))


def exact_psd_loss_total(control: NDArray[np.float64]) -> float:
    """Return exact psd_loss_total for a control vector."""

    value, _ = _exact_value_and_grad(_as_control_array(control))
    return float(value)


def exact_psd_loss_total_grad(control: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return gradient of exact psd_loss_total using JAX autodiff."""

    _, grad = _exact_value_and_grad(_as_control_array(control))
    return np.asarray(grad, dtype=np.float64)


def exact_psd_value_and_grad(
    control: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64]]:
    """Return exact psd_loss_total together with its gradient."""

    value, grad = _exact_value_and_grad(_as_control_array(control))
    return float(value), np.asarray(grad, dtype=np.float64)
