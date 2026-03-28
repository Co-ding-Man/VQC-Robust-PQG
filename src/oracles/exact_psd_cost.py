"""Exact psd_loss_total cost provider backed by JAX autodiff."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..data.contracts import COST_NAME_PSD_LOSS_TOTAL
from ..reference.sqr.exact_cost import (
    exact_psd_loss_total_grad,
    exact_psd_value_and_grad,
)


class ExactPsdCostProvider:
    """Reference cost provider for exact `psd_loss_total` and its gradient."""

    cost_name = COST_NAME_PSD_LOSS_TOTAL
    name = "exact_psd_cost_provider"

    def value(self, control: NDArray[np.float64]) -> float:
        """Return exact psd_loss_total."""

        value, _ = exact_psd_value_and_grad(control)
        return float(value)

    def grad(self, control: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return gradient of exact psd_loss_total."""

        return np.asarray(exact_psd_loss_total_grad(control), dtype=np.float64)

    def value_and_grad(
        self, control: NDArray[np.float64]
    ) -> tuple[float, NDArray[np.float64]]:
        """Return exact psd_loss_total and its gradient."""

        value, grad = exact_psd_value_and_grad(control)
        return float(value), np.asarray(grad, dtype=np.float64)
