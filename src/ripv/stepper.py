"""Single-step update rules for RIPV."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def compute_ripv_step(
    g_theta: NDArray[np.float64],
    g_theta_proj: NDArray[np.float64],
    delta_theta: float,
    eps: float,
) -> NDArray[np.float64]:
    """Compute a RIPV control update from projected theta gradient."""

    g_theta = np.asarray(g_theta, dtype=np.float64)
    g_theta_proj = np.asarray(g_theta_proj, dtype=np.float64)

    if g_theta.shape != g_theta_proj.shape:
        raise ValueError(
            f"g_theta and g_theta_proj must share the same shape, got {g_theta.shape} and {g_theta_proj.shape}."
        )

    denom = float(np.dot(g_theta, g_theta_proj))
    if abs(denom) <= eps:
        norm = float(np.linalg.norm(g_theta))
        if norm <= eps:
            raise ValueError(
                "Both projected denominator and ||g_theta|| are too small for RIPV step."
            )
        return (delta_theta * g_theta / norm).astype(np.float64)

    return (delta_theta * g_theta_proj / denom).astype(np.float64)
