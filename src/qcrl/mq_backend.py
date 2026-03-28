"""MindQuantum-backed QCRL backend.

Current implementation supports:
- `small_reupload_ring` and `medium_reupload_cz`
- `single_observable` with local Z readout
- `linear_z_expectation` over one or more local Z observables
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from mindquantum import Hamiltonian, Simulator
from mindquantum.core.circuit import Circuit
from mindquantum.core.gates import RX, RY, RZ, X, Z
from mindquantum.core.operators import QubitOperator
from numpy.typing import NDArray

from ..data.contracts import COST_NAME_PSD_LOSS_TOTAL, FEATURE_NAMES
from ..data.transforms import FeaturewiseAffineToPi, MinMaxToMinusOneOne
from .ansatz.specs import AnsatzSpec, CircuitStageSpec, GateApplication
from .model import (
    LinearZExpectationReadoutHead,
    ModelSpec,
    ObservableSpec,
    SingleObservableReadoutHead,
)
from .scaffold_backend import TrainingHistory, TrainingResult

MQ_BACKEND_NAME = "mq_minimal"
MQ_CHECKPOINT_VERSION = "1.0"
_SUPPORTED_ANSATZ_NAMES = {
    "small_reupload_ring",
    "medium_reupload_cz",
    "hierarchical_bridge_cnot",
}


def _rotation_gate(gate_name: str):
    gate_name = gate_name.lower()
    if gate_name == "rx":
        return RX
    if gate_name == "ry":
        return RY
    if gate_name == "rz":
        return RZ
    raise ValueError(f"Unsupported rotation gate: {gate_name}")


def _append_gate(circuit: Circuit, gate_name: str, param_name: str, qubit: int) -> None:
    circuit += _rotation_gate(gate_name)(param_name).on(qubit)


def _append_entanglement(circuit: Circuit, gate_name: str, q0: int, q1: int) -> None:
    gate_name = gate_name.lower()
    if gate_name == "cnot":
        circuit += X.on(q1, q0)
        return
    if gate_name == "cz":
        circuit += Z.on(q1, q0)
        return
    raise ValueError(f"Unsupported entanglement gate: {gate_name}")


def _apply_encoding_layout(
    circuit: Circuit, layout: tuple[GateApplication, ...]
) -> None:
    for gate in layout:
        _append_gate(circuit, gate.gate, gate.symbol, gate.qubit)


def _apply_stage(circuit: Circuit, stage: CircuitStageSpec) -> None:
    for gate in stage.local_gates:
        _append_gate(circuit, gate.gate, gate.symbol, gate.qubit)
    for op in stage.entanglement_ops:
        _append_entanglement(circuit, op.gate, op.control, op.target)


def _apply_variational_block(
    circuit: Circuit, spec: AnsatzSpec, block_index: int
) -> None:
    for qubit in range(spec.n_qubits):
        for gate_name in spec.single_qubit_gates:
            param_name = f"{spec.parameter_prefix}_b{block_index}_q{qubit}_{gate_name}"
            _append_gate(circuit, gate_name, param_name, qubit)
    for layer in spec.entanglement_layers:
        for q0, q1 in layer.edges:
            _append_entanglement(circuit, layer.gate, q0, q1)


def build_mq_circuit(ansatz: AnsatzSpec) -> Circuit:
    """Build a parameterized MindQuantum circuit from an ansatz spec."""

    circuit = Circuit()
    if ansatz.construction_mode == "custom_staged":
        for stage_index, stage in enumerate(ansatz.staged_circuit, start=1):
            _apply_stage(circuit, stage)
            if stage_index < len(ansatz.staged_circuit):
                circuit.barrier(show=True)
        return circuit

    if ansatz.encoding_strategy == "reupload":
        for block_index in range(1, ansatz.n_blocks + 1):
            _apply_encoding_layout(circuit, ansatz.encoding_layout)
            _apply_variational_block(circuit, ansatz, block_index)
    elif ansatz.encoding_strategy == "hybrid":
        _apply_encoding_layout(circuit, ansatz.initial_encoding_layout)
        _apply_variational_block(circuit, ansatz, 1)
        for block_index in range(2, ansatz.n_blocks + 1):
            _apply_encoding_layout(circuit, ansatz.reupload_layout)
            _apply_variational_block(circuit, ansatz, block_index)
    else:
        raise ValueError(f"Unsupported encoding strategy: {ansatz.encoding_strategy}")
    return circuit


@dataclass(frozen=True)
class MQRuntimeSpec:
    """Prepared MindQuantum runtime objects for a parameterized circuit."""

    circuit: Circuit
    param_names: tuple[str, ...]
    input_param_names: tuple[str, ...]
    weight_param_names: tuple[str, ...]
    input_indices: tuple[int, ...]
    weight_indices: tuple[int, ...]
    observable_specs: tuple[ObservableSpec, ...]
    observable_grad_ops: tuple[Any, ...]
    readout_mode: str
    n_observables: int
    pack_template: NDArray[np.float64]
    input_index_array: NDArray[np.int64]
    weight_index_array: NDArray[np.int64]


def validate_mq_backend_compatibility(model_spec: ModelSpec) -> None:
    """Validate whether the configured model can be handled by this backend."""

    ansatz = model_spec.ansatz
    if ansatz.name not in _SUPPORTED_ANSATZ_NAMES:
        supported = ", ".join(sorted(_SUPPORTED_ANSATZ_NAMES))
        raise NotImplementedError(
            f"mq_minimal currently supports ansatz {{{supported}}}, got {ansatz.name!r}."
        )

    readout_head = model_spec.readout_head
    if not isinstance(
        readout_head,
        (SingleObservableReadoutHead, LinearZExpectationReadoutHead),
    ):
        raise NotImplementedError(
            f"Unsupported readout head for mq_minimal: {type(readout_head).__name__}."
        )

    if not readout_head.observables:
        raise ValueError("mq_minimal requires at least one observable.")

    for observable in readout_head.observables:
        if observable.basis.lower() != "z":
            raise NotImplementedError(
                "mq_minimal currently only supports Z-basis observables."
            )
        if not (0 <= observable.qubit < ansatz.n_qubits):
            raise ValueError(
                f"Observable qubit {observable.qubit} is out of range for ansatz with {ansatz.n_qubits} qubits."
            )


def _build_runtime(model_spec: ModelSpec) -> MQRuntimeSpec:
    validate_mq_backend_compatibility(model_spec)
    ansatz = model_spec.ansatz

    circuit = build_mq_circuit(ansatz)
    param_names = tuple(circuit.params_name)
    input_param_names = tuple(name for name in FEATURE_NAMES if name in param_names)
    if input_param_names != FEATURE_NAMES:
        raise ValueError(
            f"Circuit input parameters must match FEATURE_NAMES order {FEATURE_NAMES}, got {input_param_names}."
        )
    weight_param_names = tuple(
        name for name in param_names if name not in input_param_names
    )
    if not weight_param_names:
        raise ValueError(
            "MindQuantum circuit must contain trainable variational parameters."
        )

    index_map = {name: idx for idx, name in enumerate(param_names)}
    input_indices = tuple(index_map[name] for name in input_param_names)
    weight_indices = tuple(index_map[name] for name in weight_param_names)

    simulator = Simulator("mqvector", ansatz.n_qubits)
    observable_specs = tuple(model_spec.readout_head.observables)
    observable_grad_ops = tuple(
        simulator.get_expectation_with_grad(
            Hamiltonian(QubitOperator(f"Z{observable.qubit}")),
            circuit,
        )
        for observable in observable_specs
    )

    return MQRuntimeSpec(
        circuit=circuit,
        param_names=param_names,
        input_param_names=input_param_names,
        weight_param_names=weight_param_names,
        input_indices=input_indices,
        weight_indices=weight_indices,
        observable_specs=observable_specs,
        observable_grad_ops=observable_grad_ops,
        readout_mode=model_spec.readout_head.name,
        n_observables=len(observable_specs),
        pack_template=np.zeros(len(param_names), dtype=np.float64),
        input_index_array=np.asarray(input_indices, dtype=np.int64),
        weight_index_array=np.asarray(weight_indices, dtype=np.int64),
    )


def _circuit_summary_text(circuit: Circuit) -> str:
    """Return a printable text summary for a MindQuantum circuit."""

    summary = circuit.summary()
    if isinstance(summary, str):
        return summary
    if summary is None:
        return str(circuit)
    return str(summary)


def _resolve_circuit_output_dir(
    print_cfg: dict[str, Any],
    run_dirs: dict[str, Path] | None,
) -> Path:
    """Resolve output directory for circuit artifacts."""

    save_to = print_cfg.get("save_to")
    if isinstance(save_to, str) and save_to.strip():
        candidate = Path(save_to)
        if candidate.is_absolute():
            return candidate.resolve()
        if run_dirs is not None and "run_dir" in run_dirs:
            return (Path(run_dirs["run_dir"]) / candidate).resolve()
        return candidate.resolve()

    if run_dirs is not None and "run_dir" in run_dirs:
        return (Path(run_dirs["run_dir"]) / "circuits").resolve()
    return Path("outputs/circuits").resolve()


def _save_circuit_svg(circuit: Circuit, svg_path: Path) -> bool:
    """Best-effort save of circuit.svg() output to an SVG file."""

    svg_obj = circuit.svg()
    saveas = getattr(svg_obj, "saveas", None)
    if callable(saveas):
        saveas(str(svg_path))
        return True
    if hasattr(svg_obj, "_repr_svg_"):
        svg_text = svg_obj._repr_svg_()
        if isinstance(svg_text, str) and "<svg" in svg_text:
            svg_path.write_text(svg_text, encoding="utf-8")
            return True
    if isinstance(svg_obj, bytes):
        svg_path.write_bytes(svg_obj)
        return True
    if isinstance(svg_obj, str):
        text = svg_obj
        if "<svg" in text:
            svg_path.write_text(text, encoding="utf-8")
            return True
    return False


def _emit_circuit_artifacts(
    runtime: MQRuntimeSpec,
    model_cfg: dict[str, Any] | None,
    run_dirs: dict[str, Path] | None,
) -> None:
    """Optionally print and persist circuit summary/SVG artifacts."""

    model_cfg = model_cfg or {}
    print_cfg_raw = model_cfg.get("print_circuit", {})
    print_cfg = print_cfg_raw if isinstance(print_cfg_raw, dict) else {}
    if not bool(print_cfg.get("enabled", False)):
        return

    output_dir = _resolve_circuit_output_dir(print_cfg, run_dirs)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_text = _circuit_summary_text(runtime.circuit)
    print("[mq_minimal] MindQuantum circuit summary")
    print(summary_text)
    (output_dir / "circuit_summary.txt").write_text(summary_text, encoding="utf-8")

    svg_saved = False
    try:
        svg_saved = _save_circuit_svg(runtime.circuit, output_dir / "circuit.svg")
    except Exception as exc:
        print(f"[mq_minimal] Failed to export circuit SVG: {exc}")
    if not svg_saved:
        print("[mq_minimal] circuit.svg() did not return writable SVG content.")


def _extract_expectation_and_grads(
    raw_output: tuple[Any, Any], n_params: int
) -> tuple[float, NDArray[np.float64]]:
    expectation_raw, grads_raw = raw_output
    expectation = float(np.real(np.asarray(expectation_raw)).reshape(-1)[0])
    grads = np.real(np.asarray(grads_raw)).reshape(-1, n_params)[0].astype(np.float64)
    return expectation, grads


def _ensure_finite(name: str, value: NDArray[np.float64] | float) -> None:
    array = np.asarray(value)
    if not np.all(np.isfinite(array)):
        raise FloatingPointError(f"Encountered non-finite values in {name}.")


def _observable_names(observables: tuple[ObservableSpec, ...]) -> list[str]:
    return [
        f"{observable.basis.lower()}{observable.qubit}" for observable in observables
    ]


def _select_benchmark_controls(
    feature_transform: FeaturewiseAffineToPi,
    train_x: NDArray[np.float64],
    val_x: NDArray[np.float64],
    *,
    max_samples: int = 8,
) -> NDArray[np.float64]:
    benchmark_source = val_x if val_x.shape[0] > 0 else train_x
    if benchmark_source.shape[0] == 0:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64)
    sample_count = min(int(max_samples), int(benchmark_source.shape[0]))
    return np.asarray(
        feature_transform.inverse_transform(benchmark_source[:sample_count]),
        dtype=np.float64,
    )


def _benchmark_predict_batch_time_ms(
    model: "MQMinimalSurrogateModel",
    raw_controls: NDArray[np.float64],
) -> float:
    if raw_controls.shape[0] == 0:
        return 0.0
    started_at = perf_counter()
    model.predict(raw_controls)
    return float((perf_counter() - started_at) * 1_000.0)


def _benchmark_input_grad_time_ms(
    model: "MQMinimalSurrogateModel",
    raw_controls: NDArray[np.float64],
) -> float:
    if raw_controls.shape[0] == 0:
        return 0.0
    started_at = perf_counter()
    model.input_grad(np.asarray(raw_controls[0], dtype=np.float64))
    return float((perf_counter() - started_at) * 1_000.0)


def _build_training_metadata(
    *,
    model_spec: ModelSpec,
    runtime: MQRuntimeSpec,
    train_x: NDArray[np.float64],
    val_x: NDArray[np.float64],
    batch_size: int,
    training_time_seconds: float,
    total_batch_count: int,
    best_epoch: int,
    best_val_loss: float,
    train_losses: list[float],
    val_losses: list[float],
    learning_rates: list[float],
    grad_norms: list[float],
    epoch_time_seconds: list[float],
    predict_batch_time_ms: float,
    input_grad_time_ms: float,
) -> dict[str, Any]:
    epochs_completed = len(train_losses)
    train_sample_count = int(train_x.shape[0])
    val_sample_count = int(val_x.shape[0])
    total_train_samples_seen = int(train_sample_count * epochs_completed)
    samples_per_second = (
        float(total_train_samples_seen / training_time_seconds)
        if training_time_seconds > 0.0
        else 0.0
    )
    epoch_samples_per_second = [
        float(train_sample_count / duration) if duration > 0.0 else 0.0
        for duration in epoch_time_seconds
    ]
    final_train_loss = float(train_losses[-1]) if train_losses else None
    final_val_loss = float(val_losses[-1]) if val_losses else None
    last_learning_rate = float(learning_rates[-1]) if learning_rates else None
    last_grad_norm = float(grad_norms[-1]) if grad_norms else None
    observable_names = _observable_names(runtime.observable_specs)
    mean_epoch_time_seconds = (
        float(np.mean(epoch_time_seconds)) if epoch_time_seconds else 0.0
    )
    return {
        "backend_name": MQ_BACKEND_NAME,
        "checkpoint_version": MQ_CHECKPOINT_VERSION,
        "ansatz_name": model_spec.ansatz.name,
        "readout_head_name": model_spec.readout_head.name,
        "n_qubits": model_spec.ansatz.n_qubits,
        "n_blocks": model_spec.ansatz.n_blocks,
        "input_dim": len(runtime.input_param_names),
        "variational_parameter_count": len(runtime.weight_param_names),
        "n_observables": runtime.n_observables,
        "observable_names": observable_names,
        "readout_weight_count": len(observable_names),
        "trainable_readout_weights": bool(model_spec.readout_head.trainable_weights),
        "trainable_readout_bias": bool(model_spec.readout_head.trainable_bias),
        "train_sample_count": train_sample_count,
        "val_sample_count": val_sample_count,
        "batch_size": int(batch_size),
        "training_time_seconds": float(training_time_seconds),
        "epoch_time_seconds": [float(value) for value in epoch_time_seconds],
        "mean_epoch_time_seconds": mean_epoch_time_seconds,
        "samples_per_second": samples_per_second,
        "epoch_samples_per_second": epoch_samples_per_second,
        "predict_batch_time_ms": float(predict_batch_time_ms),
        "input_grad_time_ms": float(input_grad_time_ms),
        "epochs_completed": epochs_completed,
        "total_batches": int(total_batch_count),
        "total_train_samples_seen": total_train_samples_seen,
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "final_train_loss": final_train_loss,
        "final_val_loss": final_val_loss,
        "last_learning_rate": last_learning_rate,
        "last_grad_norm": last_grad_norm,
    }


def _readout_trainability(model_spec: ModelSpec) -> tuple[bool, bool]:
    head = model_spec.readout_head
    return bool(head.trainable_weights), bool(head.trainable_bias)


def _init_readout_parameters(
    model_spec: ModelSpec,
    n_observables: int,
) -> tuple[NDArray[np.float64], float]:
    head = model_spec.readout_head
    if isinstance(head, SingleObservableReadoutHead):
        return np.ones(n_observables, dtype=np.float64), float(head.bias)
    weights = np.full(n_observables, 1.0 / max(n_observables, 1), dtype=np.float64)
    return weights, float(head.bias)


def _pack_params(
    runtime: MQRuntimeSpec,
    transformed_control: NDArray[np.float64],
    variational_weights: NDArray[np.float64],
) -> NDArray[np.float64]:
    transformed_control = np.asarray(transformed_control, dtype=np.float64).reshape(-1)
    if transformed_control.shape[0] != len(runtime.input_param_names):
        raise ValueError(
            f"Transformed control must have length {len(runtime.input_param_names)}, got {transformed_control.shape[0]}."
        )
    param_vector = runtime.pack_template.copy()
    param_vector[runtime.input_index_array] = transformed_control
    param_vector[runtime.weight_index_array] = variational_weights
    return param_vector


def _forward_observables_and_grads(
    runtime: MQRuntimeSpec,
    transformed_control: NDArray[np.float64],
    variational_weights: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    packed = _pack_params(runtime, transformed_control, variational_weights)
    observable_values: list[float] = []
    input_grads: list[NDArray[np.float64]] = []
    weight_grads: list[NDArray[np.float64]] = []
    for grad_ops in runtime.observable_grad_ops:
        expectation, grad_all = _extract_expectation_and_grads(
            grad_ops(packed), len(runtime.param_names)
        )
        observable_values.append(expectation)
        input_grads.append(
            np.asarray(grad_all[runtime.input_index_array], dtype=np.float64)
        )
        weight_grads.append(
            np.asarray(grad_all[runtime.weight_index_array], dtype=np.float64)
        )
    return (
        np.asarray(observable_values, dtype=np.float64),
        np.asarray(input_grads, dtype=np.float64),
        np.asarray(weight_grads, dtype=np.float64),
    )


def _combine_readout(
    observable_values: NDArray[np.float64],
    input_grads_per_obs: NDArray[np.float64],
    weight_grads_per_obs: NDArray[np.float64],
    readout_weights: NDArray[np.float64],
    readout_bias: float,
) -> tuple[
    float,
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    float,
]:
    value = float(np.dot(readout_weights, observable_values) + readout_bias)
    input_grad = np.tensordot(readout_weights, input_grads_per_obs, axes=(0, 0))
    variational_grad = np.tensordot(readout_weights, weight_grads_per_obs, axes=(0, 0))
    readout_weight_grad = np.asarray(observable_values, dtype=np.float64)
    readout_bias_grad = 1.0
    return (
        value,
        np.asarray(input_grad, dtype=np.float64),
        np.asarray(variational_grad, dtype=np.float64),
        readout_weight_grad,
        float(readout_bias_grad),
    )


def _combine_readout_value_only(
    observable_values: NDArray[np.float64],
    readout_weights: NDArray[np.float64],
    readout_bias: float,
) -> float:
    return float(np.dot(readout_weights, observable_values) + readout_bias)


def _combine_readout_value_and_weight_grads(
    observable_values: NDArray[np.float64],
    weight_grads_per_obs: NDArray[np.float64],
    readout_weights: NDArray[np.float64],
    readout_bias: float,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64], float]:
    value = _combine_readout_value_only(
        observable_values,
        readout_weights,
        readout_bias,
    )
    variational_grad = np.tensordot(readout_weights, weight_grads_per_obs, axes=(0, 0))
    readout_weight_grad = np.asarray(observable_values, dtype=np.float64)
    return (
        value,
        np.asarray(variational_grad, dtype=np.float64),
        readout_weight_grad,
        1.0,
    )


@dataclass
class MQMinimalSurrogateModel:
    """Minimal real quantum surrogate model using MindQuantum expectation gradients."""

    model_spec: ModelSpec
    feature_transform: FeaturewiseAffineToPi
    target_transform: MinMaxToMinusOneOne
    weights: NDArray[np.float64]
    readout_weights: NDArray[np.float64] | None = None
    readout_bias: float = 0.0
    cost_name: str = COST_NAME_PSD_LOSS_TOTAL
    backend_name: str = MQ_BACKEND_NAME
    runtime: MQRuntimeSpec = field(init=False, repr=False)

    def __post_init__(self) -> None:
        runtime = _build_runtime(self.model_spec)
        if self.weights.shape != (len(runtime.weight_param_names),):
            raise ValueError(
                f"weights must have shape ({len(runtime.weight_param_names)},), got {self.weights.shape}."
            )
        readout_weights = self.readout_weights
        if readout_weights is None:
            readout_weights = np.ones(runtime.n_observables, dtype=np.float64)
        readout_weights = np.asarray(readout_weights, dtype=np.float64).reshape(-1)
        if readout_weights.shape != (runtime.n_observables,):
            raise ValueError(
                f"readout_weights must have shape ({runtime.n_observables},), got {readout_weights.shape}."
            )
        object.__setattr__(self, "runtime", runtime)
        object.__setattr__(self, "readout_weights", readout_weights)
        object.__setattr__(self, "readout_bias", float(self.readout_bias))

    def _forward_and_grads(
        self, transformed_control: NDArray[np.float64]
    ) -> tuple[
        float,
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        float,
    ]:
        observable_values, input_grads_per_obs, weight_grads_per_obs = (
            _forward_observables_and_grads(
                self.runtime,
                transformed_control,
                self.weights,
            )
        )
        return _combine_readout(
            observable_values,
            input_grads_per_obs,
            weight_grads_per_obs,
            np.asarray(self.readout_weights, dtype=np.float64),
            float(self.readout_bias),
        )

    def predict(self, controls: NDArray[np.float64]) -> NDArray[np.float64]:
        controls = np.asarray(controls, dtype=np.float64)
        transformed_controls = self.feature_transform.transform(controls)
        return self.predict_transformed(transformed_controls)

    def predict_transformed(
        self, transformed_controls: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        transformed_controls = np.asarray(transformed_controls, dtype=np.float64)
        readout_weights = np.asarray(self.readout_weights, dtype=np.float64)
        readout_bias = float(self.readout_bias)
        outputs = []
        for sample in transformed_controls:
            observable_values, _, _ = _forward_observables_and_grads(
                self.runtime,
                sample,
                self.weights,
            )
            value = _combine_readout_value_only(
                observable_values,
                readout_weights,
                readout_bias,
            )
            outputs.append(value)
        outputs_array = np.asarray(outputs, dtype=np.float64)
        return np.asarray(
            self.target_transform.inverse_transform(outputs_array), dtype=np.float64
        )

    def predict_single(self, control: NDArray[np.float64]) -> float:
        control = np.asarray(control, dtype=np.float64).reshape(1, -1)
        return float(self.predict(control)[0])

    def input_grad(self, control: NDArray[np.float64]) -> NDArray[np.float64]:
        control = np.asarray(control, dtype=np.float64).reshape(1, -1)
        transformed_control = self.feature_transform.transform(control)[0]
        _, input_grad_transformed, _, _, _ = self._forward_and_grads(
            transformed_control
        )
        return np.asarray(
            self.target_transform.inverse_scale()
            * input_grad_transformed
            * self.feature_transform.transform_scale(),
            dtype=np.float64,
        )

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
        save_mq_checkpoint(path, self)


def _checkpoint_manifest_path(path: str | Path) -> Path:
    resolved = Path(path)
    return resolved.with_name(f"{resolved.stem}.manifest.json")


def _build_checkpoint_manifest(model: MQMinimalSurrogateModel) -> dict[str, Any]:
    runtime = model.runtime
    spec = model.model_spec
    return {
        "checkpoint_version": MQ_CHECKPOINT_VERSION,
        "backend_name": model.backend_name,
        "cost_name": model.cost_name,
        "checkpoint_file": None,
        "model_name": spec.ansatz.name,
        "n_qubits": spec.ansatz.n_qubits,
        "n_blocks": spec.ansatz.n_blocks,
        "input_dim": len(runtime.input_param_names),
        "variational_parameter_count": len(runtime.weight_param_names),
        "input_param_names": list(runtime.input_param_names),
        "weight_param_names": list(runtime.weight_param_names),
        "readout_head_name": spec.readout_head.name,
        "n_observables": runtime.n_observables,
        "observable_names": _observable_names(runtime.observable_specs),
        "readout_weight_count": len(
            np.asarray(model.readout_weights, dtype=np.float64)
        ),
        "trainable_readout_weights": bool(spec.readout_head.trainable_weights),
        "trainable_readout_bias": bool(spec.readout_head.trainable_bias),
        "feature_transform_name": model.feature_transform.to_state()["name"],
        "target_transform_name": model.target_transform.to_state()["name"],
    }


def _write_checkpoint_manifest(
    path: str | Path, model: MQMinimalSurrogateModel
) -> None:
    manifest_path = _checkpoint_manifest_path(path)
    payload = _build_checkpoint_manifest(model)
    payload["checkpoint_file"] = Path(path).name
    import json

    manifest_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def save_mq_checkpoint(path: str | Path, model: MQMinimalSurrogateModel) -> None:
    """Persist a MindQuantum-backed minimal surrogate checkpoint."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    spec = model.model_spec
    payload: dict[str, Any] = {
        "checkpoint_version": np.asarray(MQ_CHECKPOINT_VERSION, dtype=str),
        "backend_name": np.asarray(model.backend_name, dtype=str),
        "cost_name": np.asarray(model.cost_name, dtype=str),
        "weights": np.asarray(model.weights, dtype=np.float64),
        "readout_weights": np.asarray(model.readout_weights, dtype=np.float64),
        "readout_bias": np.asarray(model.readout_bias, dtype=np.float64),
        "model_name": np.asarray(spec.ansatz.name, dtype=str),
        "n_qubits": np.asarray(spec.ansatz.n_qubits, dtype=np.int64),
        "n_blocks": np.asarray(spec.ansatz.n_blocks, dtype=np.int64),
        "input_param_names": np.asarray(model.runtime.input_param_names, dtype=str),
        "weight_param_names": np.asarray(model.runtime.weight_param_names, dtype=str),
        "readout_head_name": np.asarray(spec.readout_head.name, dtype=str),
        "readout_observable_count": np.asarray(
            len(spec.readout_head.observables), dtype=np.int64
        ),
        "readout_trainable_weights": np.asarray(
            int(spec.readout_head.trainable_weights), dtype=np.int64
        ),
        "readout_trainable_bias": np.asarray(
            int(spec.readout_head.trainable_bias), dtype=np.int64
        ),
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
    }
    np.savez_compressed(resolved, **payload)
    _write_checkpoint_manifest(resolved, model)


def load_mq_checkpoint(
    path: str | Path, model_spec: ModelSpec
) -> MQMinimalSurrogateModel:
    """Load a MindQuantum minimal surrogate checkpoint."""

    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"MindQuantum checkpoint not found: {resolved}")

    with np.load(resolved, allow_pickle=False) as data:
        checkpoint_version = str(
            data["checkpoint_version"].item()
            if "checkpoint_version" in data.files
            else "0.0"
        )
        if checkpoint_version not in {"0.0", MQ_CHECKPOINT_VERSION}:
            raise ValueError(
                f"Unsupported mq_minimal checkpoint version: {checkpoint_version!r}"
            )
        backend_name = str(data["backend_name"].item())
        if backend_name != MQ_BACKEND_NAME:
            raise ValueError(f"Unsupported MQ backend checkpoint: {backend_name!r}")
        weights = np.asarray(data["weights"], dtype=np.float64)
        readout_weights = (
            np.asarray(data["readout_weights"], dtype=np.float64)
            if "readout_weights" in data.files
            else None
        )
        readout_bias = (
            float(np.asarray(data["readout_bias"]).item())
            if "readout_bias" in data.files
            else float(model_spec.readout_head.bias)
        )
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
        cost_name = str(data["cost_name"].item())

    validate_mq_backend_compatibility(model_spec)

    return MQMinimalSurrogateModel(
        model_spec=model_spec,
        feature_transform=feature_transform,
        target_transform=target_transform,
        weights=weights,
        readout_weights=readout_weights,
        readout_bias=readout_bias,
        cost_name=cost_name,
    )


def train_mq_minimal_model(
    model_spec: ModelSpec,
    train_x: NDArray[np.float64],
    train_y: NDArray[np.float64],
    val_x: NDArray[np.float64],
    val_y: NDArray[np.float64],
    feature_transform: FeaturewiseAffineToPi,
    target_transform: MinMaxToMinusOneOne,
    train_cfg: dict[str, Any],
    checkpoint_path: str | Path | None = None,
    model_cfg: dict[str, Any] | None = None,
    run_dirs: dict[str, Path] | None = None,
) -> TrainingResult:
    """Train the MindQuantum backend using Adam on variational and readout parameters."""

    validate_mq_backend_compatibility(model_spec)
    _ensure_finite("train_x", train_x)
    _ensure_finite("train_y", train_y)
    _ensure_finite("val_x", val_x)
    _ensure_finite("val_y", val_y)

    runtime = _build_runtime(model_spec)
    _emit_circuit_artifacts(runtime, model_cfg, run_dirs)
    rng = np.random.default_rng(int(train_cfg.get("seed", 42)))
    init_cfg = train_cfg.get("init", {})
    init_std = float(init_cfg.get("std", 0.02)) if isinstance(init_cfg, dict) else 0.02
    weights = rng.normal(
        loc=0.0, scale=init_std, size=len(runtime.weight_param_names)
    ).astype(np.float64)
    readout_weights, readout_bias = _init_readout_parameters(
        model_spec, runtime.n_observables
    )
    train_readout_weights, train_readout_bias = _readout_trainability(model_spec)

    epochs = int(train_cfg.get("epochs", 1))
    batch_size = int(train_cfg.get("batch_size", max(train_x.shape[0], 1)))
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

    beta1, beta2 = 0.9, 0.999
    adam_eps = 1e-8
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    m_readout = np.zeros_like(readout_weights)
    v_readout = np.zeros_like(readout_weights)
    m_bias = 0.0
    v_bias = 0.0
    global_step = 0

    train_losses: list[float] = []
    val_losses: list[float] = []
    learning_rates: list[float] = []
    grad_norms: list[float] = []
    epoch_time_seconds: list[float] = []

    best_weights = weights.copy()
    best_readout_weights = readout_weights.copy()
    best_readout_bias = float(readout_bias)
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    training_started_at = perf_counter()
    total_batch_count = 0

    def compute_batch_grad(
        current_weights: NDArray[np.float64],
        current_readout_weights: NDArray[np.float64],
        current_readout_bias: float,
        batch_x: NDArray[np.float64],
        batch_y: NDArray[np.float64],
    ) -> tuple[
        float,
        NDArray[np.float64],
        NDArray[np.float64],
        float,
    ]:
        losses = []
        grad_acc = np.zeros_like(current_weights)
        grad_readout_acc = np.zeros_like(current_readout_weights)
        grad_bias_acc = 0.0
        for sample_x, sample_y in zip(batch_x, batch_y):
            observable_values, _, weight_grads_per_obs = _forward_observables_and_grads(
                runtime,
                sample_x,
                current_weights,
            )
            pred, grad_variational, grad_readout, grad_bias = (
                _combine_readout_value_and_weight_grads(
                    observable_values,
                    weight_grads_per_obs,
                    current_readout_weights,
                    current_readout_bias,
                )
            )
            error = pred - float(sample_y)
            losses.append(error**2)
            grad_acc += 2.0 * error * grad_variational
            grad_readout_acc += 2.0 * error * grad_readout
            grad_bias_acc += 2.0 * error * grad_bias
        grad_acc = grad_acc / max(len(batch_x), 1)
        grad_acc = grad_acc + weight_decay * current_weights
        grad_readout_acc = grad_readout_acc / max(len(batch_x), 1)
        grad_bias_acc = grad_bias_acc / max(len(batch_x), 1)
        return (
            float(np.mean(losses) if losses else 0.0),
            np.asarray(grad_acc, dtype=np.float64),
            np.asarray(grad_readout_acc, dtype=np.float64),
            float(grad_bias_acc),
        )

    def compute_dataset_loss(
        current_weights: NDArray[np.float64],
        current_readout_weights: NDArray[np.float64],
        current_readout_bias: float,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
    ) -> float:
        losses = []
        for sample_x, sample_y in zip(x, y):
            observable_values, _, _ = _forward_observables_and_grads(
                runtime,
                sample_x,
                current_weights,
            )
            pred = _combine_readout_value_only(
                observable_values,
                current_readout_weights,
                current_readout_bias,
            )
            error = pred - float(sample_y)
            losses.append(error**2)
        return float(np.mean(losses) if losses else 0.0)

    for epoch in range(epochs):
        epoch_started_at = perf_counter()
        lr = initial_lr
        if scheduler_cfg:
            from .scaffold_backend import _lr_for_epoch

            lr = _lr_for_epoch(initial_lr, epoch, epochs, scheduler_cfg)

        permutation = rng.permutation(train_x.shape[0])
        epoch_loss_sum = 0.0
        epoch_batches = 0
        epoch_grad_norm = 0.0
        for start in range(0, train_x.shape[0], batch_size):
            batch_idx = permutation[start : start + batch_size]
            batch_x = train_x[batch_idx]
            batch_y = train_y[batch_idx]
            batch_loss, grad_w, grad_rw, grad_rb = compute_batch_grad(
                weights,
                readout_weights,
                readout_bias,
                batch_x,
                batch_y,
            )
            _ensure_finite("batch_loss", batch_loss)
            _ensure_finite("grad_w", grad_w)
            _ensure_finite("grad_rw", grad_rw)
            _ensure_finite("grad_rb", grad_rb)
            grad_norm = float(np.linalg.norm(grad_w))
            if clip_enabled and grad_norm > max_norm and grad_norm > 0.0:
                grad_w = grad_w * (max_norm / grad_norm)
                grad_norm = max_norm

            global_step += 1
            m = beta1 * m + (1.0 - beta1) * grad_w
            v = beta2 * v + (1.0 - beta2) * (grad_w**2)
            m_hat = m / (1.0 - beta1**global_step)
            v_hat = v / (1.0 - beta2**global_step)
            weights = weights - lr * m_hat / (np.sqrt(v_hat) + adam_eps)

            if train_readout_weights:
                m_readout = beta1 * m_readout + (1.0 - beta1) * grad_rw
                v_readout = beta2 * v_readout + (1.0 - beta2) * (grad_rw**2)
                m_readout_hat = m_readout / (1.0 - beta1**global_step)
                v_readout_hat = v_readout / (1.0 - beta2**global_step)
                readout_weights = readout_weights - lr * m_readout_hat / (
                    np.sqrt(v_readout_hat) + adam_eps
                )
            if train_readout_bias:
                m_bias = beta1 * m_bias + (1.0 - beta1) * grad_rb
                v_bias = beta2 * v_bias + (1.0 - beta2) * (grad_rb**2)
                m_bias_hat = m_bias / (1.0 - beta1**global_step)
                v_bias_hat = v_bias / (1.0 - beta2**global_step)
                readout_bias = readout_bias - lr * m_bias_hat / (
                    np.sqrt(v_bias_hat) + adam_eps
                )

            _ensure_finite("weights", weights)
            _ensure_finite("readout_weights", readout_weights)
            _ensure_finite("readout_bias", readout_bias)

            epoch_loss_sum += batch_loss
            epoch_batches += 1
            total_batch_count += 1
            epoch_grad_norm = grad_norm

        train_loss = epoch_loss_sum / max(epoch_batches, 1)
        val_loss = compute_dataset_loss(
            weights,
            readout_weights,
            readout_bias,
            val_x,
            val_y,
        )
        train_losses.append(float(train_loss))
        val_losses.append(float(val_loss))
        learning_rates.append(float(lr))
        grad_norms.append(float(epoch_grad_norm))
        epoch_time_seconds.append(float(perf_counter() - epoch_started_at))

        if val_loss < best_val_loss:
            best_val_loss = float(val_loss)
            best_epoch = epoch
            best_weights = weights.copy()
            best_readout_weights = readout_weights.copy()
            best_readout_bias = float(readout_bias)
            patience_counter = 0
        else:
            patience_counter += 1
            if early_stopping_enabled and patience_counter >= patience:
                break

    if "best_readout_weights" not in locals():
        best_readout_weights = readout_weights.copy()
        best_readout_bias = float(readout_bias)

    training_time_seconds = float(perf_counter() - training_started_at)

    model = MQMinimalSurrogateModel(
        model_spec=model_spec,
        feature_transform=feature_transform,
        target_transform=target_transform,
        weights=best_weights,
        readout_weights=best_readout_weights,
        readout_bias=best_readout_bias,
    )
    benchmark_controls = _select_benchmark_controls(feature_transform, train_x, val_x)
    predict_batch_time_ms = _benchmark_predict_batch_time_ms(model, benchmark_controls)
    input_grad_time_ms = _benchmark_input_grad_time_ms(model, benchmark_controls)
    metadata = _build_training_metadata(
        model_spec=model_spec,
        runtime=runtime,
        train_x=train_x,
        val_x=val_x,
        batch_size=batch_size,
        training_time_seconds=training_time_seconds,
        total_batch_count=total_batch_count,
        best_epoch=best_epoch,
        best_val_loss=float(best_val_loss),
        train_losses=train_losses,
        val_losses=val_losses,
        learning_rates=learning_rates,
        grad_norms=grad_norms,
        epoch_time_seconds=epoch_time_seconds,
        predict_batch_time_ms=predict_batch_time_ms,
        input_grad_time_ms=input_grad_time_ms,
    )
    resolved_checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    if resolved_checkpoint is not None:
        save_mq_checkpoint(resolved_checkpoint, model)

    history = TrainingHistory(
        train_loss=np.asarray(train_losses, dtype=np.float64),
        val_loss=np.asarray(val_losses, dtype=np.float64),
        learning_rate=np.asarray(learning_rates, dtype=np.float64),
        grad_norm=np.asarray(grad_norms, dtype=np.float64),
    )
    if resolved_checkpoint is not None:
        summary_path = resolved_checkpoint.with_name("mq_backend_summary.json")
        import json

        summary_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return TrainingResult(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_val_loss=float(best_val_loss),
        checkpoint_path=resolved_checkpoint,
        metadata=metadata,
    )
