"""Protocols for theta-related oracle implementations."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


@runtime_checkable
class ThetaOracle(Protocol):
    """Protocol for objects that provide theta and gradient information."""

    def value(self, control: NDArray[np.float64]) -> float:
        """Return the rotation angle induced by a control vector."""

        ...

    def grad(self, control: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the gradient of the induced rotation angle."""

        ...

    def value_and_grad(
        self,
        control: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64]]:
        """Return the induced rotation angle together with its gradient."""

        ...

    def pulse(self, control: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the underlying pulse waveform."""

        ...
