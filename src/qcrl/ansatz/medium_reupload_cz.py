"""Structured specification for the `medium_reupload_cz` ansatz."""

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
    ("q4", "a1", "ry"),
    ("q4", "a2", "rz"),
    ("q5", "a3", "ry"),
    ("q5", "phi1", "rz"),
)

DEFAULT_LAYERS = (
    (("q0", "q1"), ("q2", "q3"), ("q4", "q5")),
    (("q1", "q2"), ("q3", "q4"), ("q5", "q0")),
)


def build_medium_reupload_cz_spec(model_cfg: dict[str, Any]) -> AnsatzSpec:
    """Build the structured specification for `medium_reupload_cz`."""

    encoding_cfg = model_cfg.get("encoding", {})
    variational_cfg = model_cfg.get("variational", {})
    readout_cfg = model_cfg.get("readout", {})

    layout = parse_layout_entries(encoding_cfg.get("layout", DEFAULT_LAYOUT))
    entanglement_layers = parse_entanglement_layers(
        gate="cz",
        layers=variational_cfg.get("entanglement_layers", DEFAULT_LAYERS),
    )

    return AnsatzSpec(
        name="medium_reupload_cz",
        n_qubits=int(model_cfg.get("n_qubits", 6)),
        n_blocks=int(model_cfg.get("n_blocks", 4)),
        encoding_strategy="reupload",
        encoding_layout=layout,
        single_qubit_gates=tuple(
            variational_cfg.get("single_qubit_gates", ["rx", "ry", "rz"])
        ),
        entanglement_name=str(variational_cfg.get("entanglement", "staggered_cz")),
        entanglement_layers=entanglement_layers,
        parameter_prefix=str(variational_cfg.get("parameter_prefix", "theta")),
        readout_observable=str(readout_cfg.get("observable", "z0")),
        description="Medium-capacity candidate with re-uploaded inputs and staggered CZ entanglement.",
    )
