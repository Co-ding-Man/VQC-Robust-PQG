"""Predictor scaffolding for trained QCRL surrogate models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from ..data.contracts import COST_NAME_PSD_LOSS_TOTAL
from .model import ModelSpec, SurrogateModel, build_model_spec
from .mq_backend import load_mq_checkpoint
from .scaffold_backend import load_scaffold_checkpoint


@dataclass
class CallableSurrogateModel:
    """Minimal callable-backed surrogate model implementation for scaffolding and tests."""

    model_spec: ModelSpec
    predict_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    input_grad_fn: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    save_fn: Callable[[Path], None] | None = None
    cost_name: str = COST_NAME_PSD_LOSS_TOTAL

    def predict(self, controls: NDArray[np.float64]) -> NDArray[np.float64]:
        controls = np.asarray(controls, dtype=np.float64)
        predictions = np.asarray(self.predict_fn(controls), dtype=np.float64)
        if predictions.ndim == 2 and predictions.shape[1] == 1:
            predictions = predictions[:, 0]
        return predictions.reshape(-1)

    def predict_single(self, control: NDArray[np.float64]) -> float:
        control = np.asarray(control, dtype=np.float64).reshape(1, -1)
        prediction = self.predict(control)
        return float(prediction[0])

    def predict_transformed(
        self, transformed_controls: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        transformed_controls = np.asarray(transformed_controls, dtype=np.float64)
        predictions = np.asarray(
            self.predict_fn(transformed_controls), dtype=np.float64
        )
        if predictions.ndim == 2 and predictions.shape[1] == 1:
            predictions = predictions[:, 0]
        return predictions.reshape(-1)

    def input_grad(self, control: NDArray[np.float64]) -> NDArray[np.float64]:
        grad = np.asarray(
            self.input_grad_fn(np.asarray(control, dtype=np.float64)), dtype=np.float64
        )
        return grad.reshape(-1)

    def save(self, path: str | Path) -> None:
        if self.save_fn is None:
            raise NotImplementedError(
                "This callable surrogate model has no save_fn configured."
            )
        self.save_fn(Path(path))


def load_surrogate_predictor(
    checkpoint_path: str | Path, cfg: dict[str, object]
) -> SurrogateModel:
    """Load a trained surrogate predictor from checkpoint.

    Supported checkpoint backends are resolved from the serialized `backend_name`
    field. For `mq_minimal`, the MindQuantum-backed training loop and checkpoint
    recovery are already implemented.
    """

    checkpoint = Path(checkpoint_path)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Surrogate checkpoint not found: {checkpoint}")
    model_cfg = cfg.get("model")
    if not isinstance(model_cfg, dict):
        raise ValueError("Configuration must contain a 'model' mapping.")
    model_spec = build_model_spec(model_cfg)
    with np.load(checkpoint, allow_pickle=False) as data:
        backend_name = str(data["backend_name"].item())

    if backend_name == "scaffold_tanh_linear":
        return load_scaffold_checkpoint(checkpoint, model_spec)
    if backend_name == "mq_minimal":
        return load_mq_checkpoint(checkpoint, model_spec)
    raise ValueError(f"Unsupported surrogate checkpoint backend: {backend_name!r}")
