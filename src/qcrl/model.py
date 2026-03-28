"""QCRL model specifications and readout-head abstractions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from ..data.contracts import COST_NAME_PSD_LOSS_TOTAL
from .ansatz.registry import build_ansatz_spec
from .ansatz.specs import AnsatzSpec


@dataclass(frozen=True)
class ObservableSpec:
    """Single local observable used in a classical readout head."""

    qubit: int
    basis: str = "z"
    coefficient: float = 1.0


@dataclass(frozen=True)
class SingleObservableReadoutHead:
    """Readout head that exposes a single local observable such as `<Z0>`."""

    observables: tuple[ObservableSpec, ...]
    bias: float = 0.0
    trainable_weights: bool = False
    trainable_bias: bool = False
    name: str = "single_observable"


@dataclass(frozen=True)
class LinearZExpectationReadoutHead:
    """Extensible readout head for future weighted sums of local Z expectations."""

    observables: tuple[ObservableSpec, ...]
    bias: float = 0.0
    trainable_weights: bool = True
    trainable_bias: bool = True
    name: str = "linear_z_expectation"


@dataclass(frozen=True)
class ModelSpec:
    """Structured QCRL model specification."""

    ansatz: AnsatzSpec
    readout_head: SingleObservableReadoutHead | LinearZExpectationReadoutHead
    input_dim: int
    output_dim: int = 1
    cost_name: str = COST_NAME_PSD_LOSS_TOTAL


@runtime_checkable
class SurrogateModel(Protocol):
    """Protocol for trained surrogate models used by evaluation and RIPV."""

    model_spec: ModelSpec
    cost_name: str

    def predict(self, controls: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return batched scalar predictions."""

        ...

    def predict_transformed(
        self, transformed_controls: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return predictions for inputs already expressed in transformed feature space."""

        ...

    def predict_single(self, control: NDArray[np.float64]) -> float:
        """Return a scalar prediction for a single control vector."""

        ...

    def input_grad(self, control: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the gradient of the prediction with respect to the input control vector."""

        ...

    def save(self, path: str | Path) -> None:
        """Persist model state or metadata to disk."""

        ...


def _parse_z_observable(observable_raw: object) -> ObservableSpec:
    observable = str(observable_raw).lower()
    if not observable.startswith("z") or not observable[1:].isdigit():
        raise ValueError(f"Unsupported observable specification: {observable_raw!r}")
    return ObservableSpec(qubit=int(observable[1:]), basis="z")


def _parse_observable_list(entries: Iterable[object]) -> tuple[ObservableSpec, ...]:
    observables = tuple(_parse_z_observable(entry) for entry in entries)
    if not observables:
        raise ValueError("At least one observable must be configured.")
    return observables


def _float_cfg(readout_cfg: dict[str, object], key: str, default: float) -> float:
    value = readout_cfg.get(key, default)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    raise ValueError(f"model.readout.{key} must be numeric.")


def _build_single_observable_readout(
    readout_cfg: dict[str, object],
) -> SingleObservableReadoutHead:
    observable = _parse_z_observable(readout_cfg.get("observable", "z0"))
    return SingleObservableReadoutHead(
        observables=(observable,),
        bias=_float_cfg(readout_cfg, "bias", 0.0),
        trainable_weights=bool(readout_cfg.get("trainable_weights", False)),
        trainable_bias=bool(readout_cfg.get("trainable_bias", False)),
    )


def build_linear_z_readout_head(
    n_qubits: int,
    readout_cfg: dict[str, object] | None = None,
) -> LinearZExpectationReadoutHead:
    """Build a future extensible linear-Z readout head over all ansatz qubits."""

    readout_cfg = readout_cfg or {}
    observables_cfg = readout_cfg.get("observables")
    if observables_cfg is None:
        observables = tuple(
            ObservableSpec(qubit=idx, basis="z") for idx in range(n_qubits)
        )
    else:
        if not isinstance(observables_cfg, (list, tuple)):
            raise ValueError(
                "model.readout.observables must be a sequence when provided."
            )
        observables = _parse_observable_list(observables_cfg)

    return LinearZExpectationReadoutHead(
        observables=observables,
        bias=_float_cfg(readout_cfg, "bias", 0.0),
        trainable_weights=bool(readout_cfg.get("trainable_weights", True)),
        trainable_bias=bool(readout_cfg.get("trainable_bias", True)),
    )


def build_readout_head(
    readout_cfg: dict[str, object],
    *,
    n_qubits: int,
) -> SingleObservableReadoutHead | LinearZExpectationReadoutHead:
    """Build the configured readout head.

    The current configuration schema only exposes `<Z0>`, but this factory already
    supports a future `linear_z_expectation` head using all ansatz qubits.
    """

    head_type = str(readout_cfg.get("head_type", "single_observable"))
    if head_type == "single_observable":
        return _build_single_observable_readout(readout_cfg)
    if head_type == "linear_z_expectation":
        return build_linear_z_readout_head(n_qubits, readout_cfg)
    raise ValueError(f"Unsupported readout head type: {head_type}")


def build_model_spec(model_cfg: dict[str, object]) -> ModelSpec:
    """Build a structured model specification from model configuration."""

    ansatz_spec = build_ansatz_spec(model_cfg)
    readout_cfg = model_cfg.get("readout", {})
    if not isinstance(readout_cfg, dict):
        raise ValueError("model.readout must be a mapping.")
    readout_head = build_readout_head(readout_cfg, n_qubits=ansatz_spec.n_qubits)
    input_dim_raw = model_cfg.get("input_dim", 7)
    if not isinstance(input_dim_raw, (int, np.integer)):
        raise ValueError("model.input_dim must be an integer.")
    return ModelSpec(
        ansatz=ansatz_spec,
        readout_head=readout_head,
        input_dim=int(input_dim_raw),
        output_dim=1,
        cost_name=COST_NAME_PSD_LOSS_TOTAL,
    )
