"""Structured specification for the `small_reupload_ring` ansatz."""

from __future__ import annotations

from typing import Any

from .specs import AnsatzSpec, parse_entanglement_layers, parse_layout_entries

DEFAULT_LAYOUT = (
    ("q0", "a0", "ry"),
    ("q0", "a1", "rz"),
    ("q1", "a2", "ry"),
    ("q1", "a3", "rz"),
    ("q2", "phi1", "ry"),
    ("q2", "phi2", "rz"),
    ("q3", "phi3", "ry"),
    ("q3", "a0", "rz"),
)

DEFAULT_EDGES = (("q0", "q1"), ("q1", "q2"), ("q2", "q3"), ("q3", "q0"))


def build_small_reupload_ring_spec(model_cfg: dict[str, Any]) -> AnsatzSpec:
    """Build the structured specification for `small_reupload_ring`."""

    encoding_cfg = model_cfg.get("encoding", {})
    variational_cfg = model_cfg.get("variational", {})
    readout_cfg = model_cfg.get("readout", {})

    layout = parse_layout_entries(encoding_cfg.get("layout", DEFAULT_LAYOUT))
    entanglement_layers = parse_entanglement_layers(
        gate="cnot",
        edges=variational_cfg.get("entanglement_edges", DEFAULT_EDGES),
        layers=variational_cfg.get("entanglement_layers") or None,
    )

    return AnsatzSpec(
        name="small_reupload_ring",
        n_qubits=int(model_cfg.get("n_qubits", 4)),
        n_blocks=int(model_cfg.get("n_blocks", 2)),
        encoding_strategy="reupload",
        encoding_layout=layout,
        single_qubit_gates=tuple(
            variational_cfg.get("single_qubit_gates", ["rx", "ry", "rz"])
        ),
        entanglement_name=str(variational_cfg.get("entanglement", "ring_cnot")),
        entanglement_layers=entanglement_layers,
        parameter_prefix=str(variational_cfg.get("parameter_prefix", "theta")),
        readout_observable=str(readout_cfg.get("observable", "z0")),
        description="Small smoke-run baseline with re-uploaded angle encoding and ring CNOT entanglement.",
    )
