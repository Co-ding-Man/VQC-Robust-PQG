"""Helpers for loading and interpolating canonical pulse-family trajectories."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from rpqg.validation import interpolate_params

from ..data.contracts import TrajectoryArtifact
from ..io.canonical_npz import load_trajectory_npz


def load_trajectory(path: str | Path) -> TrajectoryArtifact:
    """Load a canonical trajectory artifact from `.npz`."""

    return load_trajectory_npz(path)


def build_params_fn(
    trajectory: TrajectoryArtifact,
    kind: str = "linear",
) -> Callable[[float], NDArray[np.float64]]:
    """Build an interpolation function mapping theta to control parameters."""

    params_fn = interpolate_params(
        np.asarray(trajectory.theta_path, dtype=np.float64),
        np.asarray(trajectory.controls_path, dtype=np.float64),
        kind=kind,
    )

    def wrapped(theta: float) -> NDArray[np.float64]:
        return np.asarray(params_fn(theta), dtype=np.float64)

    return wrapped
