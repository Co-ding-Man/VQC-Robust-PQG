"""Cost provider backed by a trained surrogate predictor."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..data.contracts import COST_NAME_PSD_LOSS_TOTAL
from ..qcrl.model import SurrogateModel


class SurrogateCostProvider:
    """Use a loaded surrogate model as the cost-and-gradient provider for RIPV."""

    cost_name = COST_NAME_PSD_LOSS_TOTAL
    name = "surrogate_cost_provider"

    def __init__(self, model: SurrogateModel):
        self.model = model
        if (
            getattr(model, "cost_name", COST_NAME_PSD_LOSS_TOTAL)
            != COST_NAME_PSD_LOSS_TOTAL
        ):
            raise ValueError(
                f"Surrogate model cost_name must be '{COST_NAME_PSD_LOSS_TOTAL}'."
            )

    def value(self, control: NDArray[np.float64]) -> float:
        """Return surrogate prediction for a single control vector."""

        return float(self.model.predict_single(np.asarray(control, dtype=np.float64)))

    def grad(self, control: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return surrogate gradient with respect to the input control vector."""

        return np.asarray(
            self.model.input_grad(np.asarray(control, dtype=np.float64)),
            dtype=np.float64,
        )

    def value_and_grad(
        self, control: NDArray[np.float64]
    ) -> tuple[float, NDArray[np.float64]]:
        """Return surrogate value and gradient for RIPV."""

        value = self.value(control)
        grad = self.grad(control)
        return value, grad
