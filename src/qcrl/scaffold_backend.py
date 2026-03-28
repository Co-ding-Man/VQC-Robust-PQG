"""A minimal classical scaffold backend for end-to-end QCRL training flows.

This backend is a temporary bridge until the MindSpore Quantum training loop is
implemented. It uses a bounded tanh-linear regressor over transformed inputs so
that the full train/eval/predict/checkpoint pipeline can run.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..data.contracts import COST_NAME_PSD_LOSS_TOTAL
from ..data.transforms import FeaturewiseAffineToPi, MinMaxToMinusOneOne
from .model import ModelSpec, SurrogateModel


def _tanh_forward(
    features: NDArray[np.float64], weights: NDArray[np.float64], bias: float
) -> NDArray[np.float64]:
    z = features @ weights + bias
    return np.tanh(z)


def _tanh_derivative_from_output(outputs: NDArray[np.float64]) -> NDArray[np.float64]:
    return 1.0 - outputs**2


@dataclass
class ScaffoldTanhLinearSurrogateModel:
    """Minimal bounded classical surrogate model used as a training scaffold."""

    model_spec: ModelSpec
    feature_transform: FeaturewiseAffineToPi
    target_transform: MinMaxToMinusOneOne
    weights: NDArray[np.float64]
    bias: float
    cost_name: str = COST_NAME_PSD_LOSS_TOTAL
    backend_name: str = "scaffold_tanh_linear"

    def _predict_transformed(
        self, transformed_controls: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return _tanh_forward(
            np.asarray(transformed_controls, dtype=np.float64), self.weights, self.bias
        )

    def predict(self, controls: NDArray[np.float64]) -> NDArray[np.float64]:
        controls = np.asarray(controls, dtype=np.float64)
        transformed = self.feature_transform.transform(controls)
        return self.predict_transformed(transformed)

    def predict_transformed(
        self, transformed_controls: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        transformed_controls = np.asarray(transformed_controls, dtype=np.float64)
        transformed_predictions = self._predict_transformed(transformed_controls)
        return np.asarray(
            self.target_transform.inverse_transform(transformed_predictions),
            dtype=np.float64,
        )

    def predict_single(self, control: NDArray[np.float64]) -> float:
        control = np.asarray(control, dtype=np.float64).reshape(1, -1)
        return float(self.predict(control)[0])

    def input_grad(self, control: NDArray[np.float64]) -> NDArray[np.float64]:
        control = np.asarray(control, dtype=np.float64).reshape(1, -1)
        transformed = self.feature_transform.transform(control)[0]
        transformed_output = _tanh_forward(
            transformed[None, :], self.weights, self.bias
        )[0]
        d_out_d_pre = float(
            _tanh_derivative_from_output(np.asarray([transformed_output]))[0]
        )
        target_scale = float(self.target_transform.inverse_scale())
        feature_scale = self.feature_transform.transform_scale()
        grad = target_scale * d_out_d_pre * self.weights * feature_scale
        return np.asarray(grad, dtype=np.float64)

    def value(self, control: NDArray[np.float64]) -> float:
        return self.predict_single(control)

    def grad(self, control: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.input_grad(control)

    def value_and_grad(
        self, control: NDArray[np.float64]
    ) -> tuple[float, NDArray[np.float64]]:
        value = self.predict_single(control)
        grad = self.input_grad(control)
        return value, grad

    def save(self, path: str | Path) -> None:
        save_scaffold_checkpoint(path, self)


def save_scaffold_checkpoint(
    path: str | Path, model: ScaffoldTanhLinearSurrogateModel
) -> None:
    """Persist scaffold model weights, transforms, and spec summary."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    model_spec = model.model_spec
    payload: dict[str, Any] = {
        "backend_name": np.asarray(model.backend_name, dtype=str),
        "cost_name": np.asarray(model.cost_name, dtype=str),
        "weights": np.asarray(model.weights, dtype=np.float64),
        "bias": np.asarray(model.bias, dtype=np.float64),
        "model_name": np.asarray(model_spec.ansatz.name, dtype=str),
        "n_qubits": np.asarray(model_spec.ansatz.n_qubits, dtype=np.int64),
        "n_blocks": np.asarray(model_spec.ansatz.n_blocks, dtype=np.int64),
        "feature_transform_name": np.asarray(
            model.feature_transform.to_state()["name"], dtype=str
        ),
        "feature_transform_target_min": np.asarray(
            model.feature_transform.target_min, dtype=np.float64
        ),
        "feature_transform_target_max": np.asarray(
            model.feature_transform.target_max, dtype=np.float64
        ),
        "feature_transform_clip": np.asarray(
            int(model.feature_transform.clip), dtype=np.int64
        ),
        "feature_transform_data_min": np.asarray(
            model.feature_transform.data_min_, dtype=np.float64
        ),
        "feature_transform_data_max": np.asarray(
            model.feature_transform.data_max_, dtype=np.float64
        ),
        "target_transform_name": np.asarray(
            model.target_transform.to_state()["name"], dtype=str
        ),
        "target_transform_data_min": np.asarray(
            model.target_transform.data_min_, dtype=np.float64
        ),
        "target_transform_data_max": np.asarray(
            model.target_transform.data_max_, dtype=np.float64
        ),
        "readout_head_name": np.asarray(model_spec.readout_head.name, dtype=str),
        "readout_observable_count": np.asarray(
            len(model_spec.readout_head.observables), dtype=np.int64
        ),
    }
    np.savez_compressed(resolved, **payload)


def load_scaffold_checkpoint(
    path: str | Path, model_spec: ModelSpec
) -> ScaffoldTanhLinearSurrogateModel:
    """Load a scaffold model from checkpoint."""

    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Scaffold checkpoint not found: {resolved}")

    with np.load(resolved, allow_pickle=False) as data:
        backend_name = str(data["backend_name"].item())
        if backend_name != "scaffold_tanh_linear":
            raise ValueError(f"Unsupported scaffold backend: {backend_name!r}")

        feature_transform = FeaturewiseAffineToPi.from_state(
            {
                "target_min": float(
                    np.asarray(data["feature_transform_target_min"]).item()
                ),
                "target_max": float(
                    np.asarray(data["feature_transform_target_max"]).item()
                ),
                "clip": bool(int(np.asarray(data["feature_transform_clip"]).item())),
                "data_min": np.asarray(
                    data["feature_transform_data_min"], dtype=np.float64
                ),
                "data_max": np.asarray(
                    data["feature_transform_data_max"], dtype=np.float64
                ),
            }
        )
        target_transform = MinMaxToMinusOneOne.from_state(
            {
                "data_min": float(np.asarray(data["target_transform_data_min"]).item()),
                "data_max": float(np.asarray(data["target_transform_data_max"]).item()),
            }
        )
        weights = np.asarray(data["weights"], dtype=np.float64)
        bias = float(np.asarray(data["bias"]).item())
        cost_name = str(data["cost_name"].item())

    return ScaffoldTanhLinearSurrogateModel(
        model_spec=model_spec,
        feature_transform=feature_transform,
        target_transform=target_transform,
        weights=weights,
        bias=bias,
        cost_name=cost_name,
    )


@dataclass(frozen=True)
class TrainingHistory:
    """Scalar history returned by the scaffold training loop."""

    train_loss: NDArray[np.float64]
    val_loss: NDArray[np.float64]
    learning_rate: NDArray[np.float64]
    grad_norm: NDArray[np.float64]


@dataclass(frozen=True)
class TrainingResult:
    """Outputs from the scaffold training loop."""

    model: SurrogateModel
    history: TrainingHistory
    best_epoch: int
    best_val_loss: float
    checkpoint_path: Path | None = None
    metadata: dict[str, Any] | None = None


def _lr_for_epoch(
    initial_lr: float,
    epoch_index: int,
    total_epochs: int,
    scheduler_cfg: dict[str, Any],
) -> float:
    enabled = bool(scheduler_cfg.get("enabled", False))
    if not enabled:
        return initial_lr
    scheduler_name = str(scheduler_cfg.get("name", "cosine_decay"))
    if scheduler_name != "cosine_decay":
        return initial_lr
    min_lr = float(scheduler_cfg.get("min_lr", 0.0))
    warmup_epochs = int(scheduler_cfg.get("warmup_epochs", 0))
    if warmup_epochs > 0 and epoch_index < warmup_epochs:
        return initial_lr * float(epoch_index + 1) / float(warmup_epochs)
    effective_epoch = epoch_index - warmup_epochs
    effective_total = max(total_epochs - warmup_epochs, 1)
    if effective_total == 1:
        return min_lr
    cosine = 0.5 * (1.0 + np.cos(np.pi * effective_epoch / (effective_total - 1)))
    return min_lr + (initial_lr - min_lr) * cosine


def _loss_and_grads(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    weights: NDArray[np.float64],
    bias: float,
    weight_decay: float,
) -> tuple[float, NDArray[np.float64], float, NDArray[np.float64]]:
    preds = _tanh_forward(x, weights, bias)
    errors = preds - y
    loss = float(np.mean(errors**2))
    grad_pre = (2.0 / x.shape[0]) * errors * _tanh_derivative_from_output(preds)
    grad_w = x.T @ grad_pre + weight_decay * weights
    grad_b = float(np.sum(grad_pre))
    return loss, grad_w.astype(np.float64), grad_b, preds.astype(np.float64)


def train_scaffold_tanh_linear_model(
    model_spec: ModelSpec,
    train_x: NDArray[np.float64],
    train_y: NDArray[np.float64],
    val_x: NDArray[np.float64],
    val_y: NDArray[np.float64],
    feature_transform: FeaturewiseAffineToPi,
    target_transform: MinMaxToMinusOneOne,
    train_cfg: dict[str, Any],
    checkpoint_path: str | Path | None = None,
) -> TrainingResult:
    """Train the minimal scaffold model using full-batch gradient descent."""

    input_dim = train_x.shape[1]
    weights = np.zeros(input_dim, dtype=np.float64)
    bias = 0.0

    epochs = int(train_cfg.get("epochs", 1))
    optimizer_cfg = train_cfg.get("optimizer", {})
    initial_lr = float(optimizer_cfg.get("lr", 1e-3))
    weight_decay = float(optimizer_cfg.get("weight_decay", 0.0))
    scheduler_cfg = train_cfg.get("scheduler", {})
    gradient_clip_cfg = train_cfg.get("gradient_clip", {})
    early_stopping_cfg = train_cfg.get("early_stopping", {})

    clip_enabled = bool(gradient_clip_cfg.get("enabled", False))
    max_norm = float(gradient_clip_cfg.get("max_norm", 1.0))
    early_stopping_enabled = bool(early_stopping_cfg.get("enabled", False))
    patience = int(early_stopping_cfg.get("patience", 0))

    train_losses: list[float] = []
    val_losses: list[float] = []
    learning_rates: list[float] = []
    grad_norms: list[float] = []

    best_weights = weights.copy()
    best_bias = bias
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    for epoch in range(epochs):
        lr = _lr_for_epoch(initial_lr, epoch, epochs, scheduler_cfg)
        train_loss, grad_w, grad_b, _ = _loss_and_grads(
            train_x, train_y, weights, bias, weight_decay
        )

        grad_norm = float(np.sqrt(np.sum(grad_w**2) + grad_b**2))
        if clip_enabled and grad_norm > max_norm and grad_norm > 0.0:
            scale = max_norm / grad_norm
            grad_w = grad_w * scale
            grad_b = grad_b * scale
            grad_norm = max_norm

        weights = weights - lr * grad_w
        bias = bias - lr * grad_b

        val_preds = _tanh_forward(val_x, weights, bias)
        val_loss = float(np.mean((val_preds - val_y) ** 2))

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        learning_rates.append(lr)
        grad_norms.append(grad_norm)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_weights = weights.copy()
            best_bias = bias
            patience_counter = 0
        else:
            patience_counter += 1
            if early_stopping_enabled and patience_counter >= patience:
                break

    model = ScaffoldTanhLinearSurrogateModel(
        model_spec=model_spec,
        feature_transform=feature_transform,
        target_transform=target_transform,
        weights=best_weights,
        bias=best_bias,
    )

    resolved_checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    if resolved_checkpoint is not None:
        save_scaffold_checkpoint(resolved_checkpoint, model)

    history = TrainingHistory(
        train_loss=np.asarray(train_losses, dtype=np.float64),
        val_loss=np.asarray(val_losses, dtype=np.float64),
        learning_rate=np.asarray(learning_rates, dtype=np.float64),
        grad_norm=np.asarray(grad_norms, dtype=np.float64),
    )
    return TrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_val_loss=float(best_val_loss),
        checkpoint_path=resolved_checkpoint,
        metadata={
            "backend_name": model.backend_name,
            "epochs_completed": len(train_losses),
            "best_epoch": best_epoch,
            "best_val_loss": float(best_val_loss),
        },
    )
