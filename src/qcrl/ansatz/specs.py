"""Structured ansatz specifications used by the QCRL scaffold."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


def normalize_qubit(qubit: int | str) -> int:
    """Normalize integer or `qN` qubit labels to integer indices."""

    if isinstance(qubit, int):
        return qubit
    if isinstance(qubit, str) and qubit.startswith("q") and qubit[1:].isdigit():
        return int(qubit[1:])
    raise ValueError(f"Invalid qubit label: {qubit!r}")


@dataclass(frozen=True)
class GateApplication:
    """Single symbolic gate application used in encoding layouts."""

    qubit: int
    symbol: str
    gate: str

    def render(self) -> str:
        return f"q{self.qubit}: {self.gate.upper()}({self.symbol})"


@dataclass(frozen=True)
class EntanglementLayer:
    """Single entanglement layer with a gate type and list of edges."""

    gate: str
    edges: tuple[tuple[int, int], ...]

    def render(self) -> str:
        return ", ".join(f"{self.gate.upper()}(q{q0},q{q1})" for q0, q1 in self.edges)


@dataclass(frozen=True)
class LocalGateSpec:
    """Single local gate application for staged/custom circuits."""

    qubit: int
    gate: str
    symbol: str

    def render(self) -> str:
        return f"q{self.qubit}: {self.gate.upper()}({self.symbol})"


@dataclass(frozen=True)
class EntanglementOpSpec:
    """Single entanglement operation for staged/custom circuits."""

    gate: str
    control: int
    target: int

    def render(self) -> str:
        return f"{self.gate.upper()}(q{self.control},q{self.target})"


@dataclass(frozen=True)
class CircuitStageSpec:
    """Single stage in a custom staged circuit."""

    name: str
    local_gates: tuple[LocalGateSpec, ...] = ()
    entanglement_ops: tuple[EntanglementOpSpec, ...] = ()

    def render(self) -> tuple[str, ...]:
        lines = [f"Stage: {self.name}"]
        if self.local_gates:
            lines.append("  Local gates:")
            lines.extend(f"    {gate.render()}" for gate in self.local_gates)
        if self.entanglement_ops:
            lines.append("  Entanglement ops:")
            lines.extend(f"    {op.render()}" for op in self.entanglement_ops)
        return tuple(lines)


@dataclass(frozen=True)
class AnsatzSpec:
    """Structured, printable ansatz specification."""

    name: str
    n_qubits: int
    n_blocks: int
    encoding_strategy: str
    encoding_layout: tuple[GateApplication, ...] = ()
    initial_encoding_layout: tuple[GateApplication, ...] = ()
    reupload_layout: tuple[GateApplication, ...] = ()
    single_qubit_gates: tuple[str, ...] = ()
    entanglement_name: str = ""
    entanglement_layers: tuple[EntanglementLayer, ...] = ()
    construction_mode: str = "blockwise"
    staged_circuit: tuple[CircuitStageSpec, ...] = ()
    parameter_prefix: str = "theta"
    readout_observable: str = "z0"
    description: str = ""

    def render_text(self) -> str:
        """Render a human-readable text description of the ansatz."""

        lines = [
            f"Ansatz: {self.name}",
            f"Qubits: {self.n_qubits}",
            f"Blocks: {self.n_blocks}",
            f"Readout: <{self.readout_observable.upper()}>",
        ]
        if self.description:
            lines.append(f"Description: {self.description}")

        if self.construction_mode == "custom_staged":
            lines.append("Construction mode: custom_staged")
            for stage in self.staged_circuit:
                lines.extend(stage.render())
            return "\n".join(lines)

        if self.encoding_strategy == "reupload":
            lines.append("Encoding layout:")
            lines.extend(f"  {gate.render()}" for gate in self.encoding_layout)
        else:
            lines.append("Initial encoding layout:")
            lines.extend(f"  {gate.render()}" for gate in self.initial_encoding_layout)
            lines.append("Re-upload layout:")
            lines.extend(f"  {gate.render()}" for gate in self.reupload_layout)

        lines.append(
            f"Single-qubit gates: {', '.join(g.upper() for g in self.single_qubit_gates)}"
        )
        for idx, layer in enumerate(self.entanglement_layers, start=1):
            lines.append(f"Entanglement layer {idx}: {layer.render()}")
        return "\n".join(lines)


def parse_layout_entries(
    entries: Iterable[Iterable[Any]],
) -> tuple[GateApplication, ...]:
    """Parse raw config layout entries into structured gate applications."""

    parsed: list[GateApplication] = []
    for entry in entries:
        qubit, symbol, gate = entry
        parsed.append(
            GateApplication(
                qubit=normalize_qubit(qubit), symbol=str(symbol), gate=str(gate)
            )
        )
    return tuple(parsed)


def parse_entanglement_layers(
    *,
    gate: str,
    edges: Iterable[Iterable[Any]] | None = None,
    layers: Iterable[Iterable[Iterable[Any]]] | None = None,
) -> tuple[EntanglementLayer, ...]:
    """Parse config entanglement edges/layers into structured layers."""

    if layers is not None:
        parsed_layers = []
        for layer in layers:
            parsed_layers.append(
                EntanglementLayer(
                    gate=gate,
                    edges=tuple(
                        (normalize_qubit(q0), normalize_qubit(q1)) for q0, q1 in layer
                    ),
                )
            )
        return tuple(parsed_layers)

    edge_list = tuple(
        (normalize_qubit(q0), normalize_qubit(q1)) for q0, q1 in (edges or [])
    )
    if not edge_list:
        return ()
    return (EntanglementLayer(gate=gate, edges=edge_list),)


def parse_local_gate_specs(
    entries: Iterable[Iterable[Any]],
) -> tuple[LocalGateSpec, ...]:
    """Parse raw staged local gate entries into structured gate specs."""

    parsed: list[LocalGateSpec] = []
    for entry in entries:
        qubit, gate, symbol = entry
        parsed.append(
            LocalGateSpec(
                qubit=normalize_qubit(qubit),
                gate=str(gate),
                symbol=str(symbol),
            )
        )
    return tuple(parsed)


def parse_entanglement_ops(
    entries: Iterable[Iterable[Any]],
    *,
    gate: str,
) -> tuple[EntanglementOpSpec, ...]:
    """Parse raw staged entanglement entries into structured ops."""

    parsed: list[EntanglementOpSpec] = []
    for entry in entries:
        control, target = entry
        parsed.append(
            EntanglementOpSpec(
                gate=gate,
                control=normalize_qubit(control),
                target=normalize_qubit(target),
            )
        )
    return tuple(parsed)
