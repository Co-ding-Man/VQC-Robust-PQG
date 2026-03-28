"""Single-qubit reference model configuration migrated from `sqr_surrogate`."""

from __future__ import annotations

from typing import Any, cast

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from rpqg.core import ZERO_2x2, sx, sz
from rpqg.noise import lorentzian_multi_psd, normalize_psd

Nt = 500
Tf = 50.0
ts = jnp.linspace(0.0, Tf, Nt + 1, endpoint=True, dtype=jnp.float64)

w_0 = (2 * jnp.pi) / Tf
Nw = 5000

omega_min = 2e-2 * w_0
omega_max = 10 * w_0
ws_env = jnp.linspace(0.0, 10.0, Nw + 1, endpoint=True, dtype=jnp.float64) * w_0

ws_intervals = jnp.array(
    [[0.0 * w_0, 1.0 * w_0], [5.5 * w_0, 6.5 * w_0]], dtype=jnp.float64
)
starts = ws_intervals[:, 0]
ends = ws_intervals[:, 1]
_mask = jnp.any(
    (ws_env[None, :] >= starts[:, None]) & (ws_env[None, :] <= ends[:, None]), axis=0
)
ws_roi = ws_env[_mask]

LORENTZIAN_PARAMS = [
    {"sigma": 1.0, "gamma": 0.005, "f0": 0.0},
    {"sigma": 0.5, "gamma": 0.01, "f0": 6 * w_0},
]

_noise_psd = lorentzian_multi_psd(cast(Any, LORENTZIAN_PARAMS))
noise_psd_normalized = normalize_psd(
    _noise_psd,
    freq_range=(omega_min, omega_max),
    method="trapz",
    num_points=100000,
)

S_Vns_ws_roi = jnp.asarray([noise_psd_normalized(ws_roi)], dtype=jnp.float64)
S_Vns_ws_env = jnp.asarray([noise_psd_normalized(ws_env)], dtype=jnp.float64)

N_BASIS = 3
N_PARAMS = 2 * N_BASIS + 1
PARAMS_INIT = jnp.array(
    [-0.328, -1.014, -1.195, -0.304, -0.003, -0.003, -0.008], dtype=jnp.float64
)

H0 = ZERO_2x2
Hcs = jnp.asarray([sx / 2.0])
Vns = jnp.asarray([sz / 2.0])
P = jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.complex128)

DYNAMICS_CONFIG_ROI = {
    "dim": 2,
    "ts": ts,
    "ws": ws_roi,
    "H0": H0,
    "Hcs": Hcs,
    "Vns": Vns,
    "P": P,
}

DYNAMICS_CONFIG_ENV = {
    "dim": 2,
    "ts": ts,
    "dts": jnp.diff(ts),
    "ws": ws_env,
    "H0": H0,
    "Hcs": Hcs,
    "Vns": Vns,
    "P": P,
}

FEATURE_NAMES: tuple[str, ...] = ("a0", "a1", "a2", "a3", "phi1", "phi2", "phi3")
PHASE_INDICES: tuple[int, ...] = (4, 5, 6)
AMPLITUDE_INDICES: tuple[int, ...] = (0, 1, 2, 3)
SAMPLING_MODES: tuple[str, ...] = (
    "local-gaussian",
    "local-uniform",
    "global-uniform",
)

TARGET_AREA = jnp.pi
ALPHA = 1e-4
BETA = 1e-4
GAMMA = 3e-2

DEFAULT_LOCAL_SIGMA = np.array(
    [0.08, 0.12, 0.12, 0.12, 0.30, 0.30, 0.30],
    dtype=float,
)
DEFAULT_LOCAL_UNIFORM_DELTA = np.array(
    [0.15, 0.25, 0.25, 0.25, 0.60, 0.60, 0.60],
    dtype=float,
)


def get_time_steps() -> jnp.ndarray:
    """Return time-step sizes for the reference grid."""

    return jnp.diff(ts)


def get_freq_steps_roi() -> jnp.ndarray:
    """Return frequency-step sizes for the ROI frequency grid."""

    return jnp.diff(ws_roi)


def get_freq_steps_env() -> jnp.ndarray:
    """Return frequency-step sizes for the environment frequency grid."""

    return jnp.diff(ws_env)


def default_global_bounds(reference_params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a broad default sampling box around the reference control."""

    reference = np.asarray(reference_params, dtype=float)
    delta = 2.0 * DEFAULT_LOCAL_UNIFORM_DELTA
    low = reference - delta
    high = reference + delta
    low[list(PHASE_INDICES)] = -np.pi
    high[list(PHASE_INDICES)] = np.pi
    return low, high


def wrap_phase_values(params: np.ndarray) -> np.ndarray:
    """Wrap phase parameters to the canonical interval [-pi, pi]."""

    wrapped = np.asarray(params, dtype=float).copy()
    wrapped[..., list(PHASE_INDICES)] = (
        (wrapped[..., list(PHASE_INDICES)] + np.pi) % (2.0 * np.pi)
    ) - np.pi
    return wrapped
