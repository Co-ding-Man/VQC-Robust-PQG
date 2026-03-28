"""Structured specification for the `control_lightreuse_cross` ansatz."""

from __future__ import annotations

from typing import Any

from .specs import AnsatzSpec, parse_entanglement_layers, parse_layout_entries

DEFAULT_INITIAL_LAYOUT = (
    ("q0", "a0", "ry"),
    ("q0", "a1", "rz"),
    ("q1", "a2", "ry"),
    ("q1", "a3", "rz"),
    ("q2", "phi1", "ry"),
    ("q2", "phi2", "rz"),
    ("q3", "phi3", "ry"),
)

DEFAULT_REUPLOAD_LAYOUT = (
    ("q0", "a0", "ry"),
    ("q1", "phi1", "ry"),
    ("q2", "a2", "ry"),
    ("q3", "phi3", "ry"),
)

DEFAULT_EDGES = (("q0", "q2"), ("q1", "q3"), ("q0", "q1"), ("q2", "q3"))


def build_control_lightreuse_cross_spec(model_cfg: dict[str, Any]) -> AnsatzSpec:
    """Build the structured specification for `control_lightreuse_cross`."""

    encoding_cfg = model_cfg.get("encoding", {})
    variational_cfg = model_cfg.get("variational", {})
    readout_cfg = model_cfg.get("readout", {})

    initial_layout = parse_layout_entries(
        encoding_cfg.get("initial_layout", DEFAULT_INITIAL_LAYOUT)
    )
    reupload_layout = parse_layout_entries(
        encoding_cfg.get("reupload_layout", DEFAULT_REUPLOAD_LAYOUT)
    )
    entanglement_layers = parse_entanglement_layers(
        gate="cnot",
        edges=variational_cfg.get("entanglement_edges", DEFAULT_EDGES),
        layers=variational_cfg.get("entanglement_layers") or None,
    )

    return AnsatzSpec(
        name="control_lightreuse_cross",
        n_qubits=int(model_cfg.get("n_qubits", 4)),
        n_blocks=int(model_cfg.get("n_blocks", 3)),
        encoding_strategy="hybrid",
        initial_encoding_layout=initial_layout,
        reupload_layout=reupload_layout,
        single_qubit_gates=tuple(
            variational_cfg.get("single_qubit_gates", ["ry", "rz"])
        ),
        entanglement_name=str(variational_cfg.get("entanglement", "cross_cnot")),
        entanglement_layers=entanglement_layers,
        parameter_prefix=str(variational_cfg.get("parameter_prefix", "theta")),
        readout_observable=str(readout_cfg.get("observable", "z0")),
        description="Control candidate with full initial encoding and lighter re-uploads between blocks.",
    )
