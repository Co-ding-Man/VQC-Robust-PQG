"""Pulse-area reference model built on top of `rpqg.core.FourierSin2Pulse`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from rpqg.core import FourierSin2Pulse

from . import model_config

_pulse_generator = FourierSin2Pulse(Tf=model_config.Tf, n_basis=model_config.N_BASIS)


def _as_control_array(control: NDArray[np.float64] | jnp.ndarray) -> jnp.ndarray:
    array = jnp.asarray(control, dtype=jnp.float64)
    if array.shape != (model_config.N_PARAMS,):
        raise ValueError(
            f"Control vector must have shape ({model_config.N_PARAMS},), got {array.shape}."
        )
    return array


def pulse(control: NDArray[np.float64] | jnp.ndarray) -> jnp.ndarray:
    """Generate the single-channel pulse waveform for a control vector."""

    return _pulse_generator(_as_control_array(control), model_config.ts)


def pulse_area(control: NDArray[np.float64] | jnp.ndarray) -> jnp.ndarray:
    """Compute the pulse area used as theta in the reference model."""

    ucs_ts = pulse(control)
    dts = jnp.diff(model_config.ts)
    return jnp.sum(0.5 * (ucs_ts[:, :-1] + ucs_ts[:, 1:]) * dts[None, :])


_pulse_area_value_and_grad = jax.jit(jax.value_and_grad(pulse_area))


def pulse_area_value_and_grad(
    control: NDArray[np.float64] | jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return pulse area and its gradient."""

    return _pulse_area_value_and_grad(_as_control_array(control))


def pulse_area_grad(control: NDArray[np.float64] | jnp.ndarray) -> jnp.ndarray:
    """Return the pulse-area gradient with respect to the control vector."""

    _, grad = pulse_area_value_and_grad(control)
    return grad
