"""Baseline control family for validation and analysis."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from . import model_config


def baseline_control(theta: float) -> NDArray[np.float64]:
    """Return the DC-envelope baseline control for an RX(theta) target."""

    a0 = theta * np.pi / (2.0 * model_config.Tf)
    return np.asarray([a0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
