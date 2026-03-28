"""Pure-numpy pulse helpers for the single-qubit reference model.

These helpers intentionally avoid importing JAX so they remain usable on
platforms where the JAX runtime is unavailable.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

TF = 50.0
NT = 500
N_BASIS = 3
N_PARAMS = 2 * N_BASIS + 1


def default_ts() -> NDArray[np.float64]:
    """Return the default time grid used by the SQR reference model."""

    return np.linspace(0.0, TF, NT + 1, endpoint=True, dtype=np.float64)


def pulse_numpy(
    control: NDArray[np.float64],
    ts: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Generate the reference single-channel pulse with numpy only."""

    params = np.asarray(control, dtype=np.float64)
    if params.shape != (N_PARAMS,):
        raise ValueError(f"Control vector must have shape ({N_PARAMS},), got {params.shape}.")

    times = default_ts() if ts is None else np.asarray(ts, dtype=np.float64)
    w0_ts = 2.0 * np.pi / TF * times

    a0 = params[0]
    cos_ampl = params[1 : N_BASIS + 1]
    phis = params[N_BASIS + 1 :]

    envelope = np.sin(np.pi / TF * times)
    modulation = np.full_like(times, a0, dtype=np.float64)
    for i in range(N_BASIS):
        modulation = modulation + cos_ampl[i] * np.cos((i + 1.0) * w0_ts + phis[i])

    return np.asarray([envelope * modulation], dtype=np.float64)


def pulse_area_numpy(
    control: NDArray[np.float64],
    ts: NDArray[np.float64] | None = None,
) -> float:
    """Compute pulse area with trapezoidal integration using numpy only."""

    times = default_ts() if ts is None else np.asarray(ts, dtype=np.float64)
    ucs_ts = pulse_numpy(control, ts=times)
    dts = np.diff(times)
    return float(np.sum(0.5 * (ucs_ts[:, :-1] + ucs_ts[:, 1:]) * dts[None, :]))


def pulse_area_grad_numpy(
    control: NDArray[np.float64],
    *,
    eps: float = 1e-6,
) -> NDArray[np.float64]:
    """Approximate pulse-area gradient via central finite differences."""

    base = np.asarray(control, dtype=np.float64)
    if base.shape != (N_PARAMS,):
        raise ValueError(f"Control vector must have shape ({N_PARAMS},), got {base.shape}.")

    grad = np.empty_like(base, dtype=np.float64)
    for idx in range(N_PARAMS):
        step = eps * max(1.0, abs(float(base[idx])))
        plus = base.copy()
        minus = base.copy()
        plus[idx] += step
        minus[idx] -= step
        grad[idx] = (pulse_area_numpy(plus) - pulse_area_numpy(minus)) / (2.0 * step)
    return grad
