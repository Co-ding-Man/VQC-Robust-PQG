"""Protocols for cost-value and gradient providers used by RIPV."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


@runtime_checkable
class CostGradientProvider(Protocol):
    """Protocol for objects that provide scalar cost values and gradients."""

    cost_name: str

    def value(self, control: NDArray[np.float64]) -> float:
        """Return the scalar cost for a control vector."""

        ...

    def grad(self, control: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the gradient of the scalar cost."""

        ...

    def value_and_grad(
        self,
        control: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64]]:
        """Return the scalar cost together with its gradient."""

        ...
