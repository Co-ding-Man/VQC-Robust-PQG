"""Projection helpers for RIPV updates."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def project_theta_grad(
    g_cost: NDArray[np.float64],
    g_theta: NDArray[np.float64],
    eps: float,
) -> NDArray[np.float64]:
    """Project theta gradient onto the subspace orthogonal to cost gradient."""

    g_cost = np.asarray(g_cost, dtype=np.float64)
    g_theta = np.asarray(g_theta, dtype=np.float64)

    if g_cost.shape != g_theta.shape:
        raise ValueError(
            f"g_cost and g_theta must share the same shape, got {g_cost.shape} and {g_theta.shape}."
        )

    norm_sq = float(np.dot(g_cost, g_cost))
    if norm_sq <= eps:
        return g_theta.copy()

    coeff = float(np.dot(g_cost, g_theta)) / norm_sq
    return (g_theta - coeff * g_cost).astype(np.float64)
