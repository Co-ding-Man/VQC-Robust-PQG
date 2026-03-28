"""Structured specification for the staged `hierarchical_bridge_cnot` ansatz."""

from __future__ import annotations

from typing import Any

from .specs import (
    AnsatzSpec,
    CircuitStageSpec,
    parse_entanglement_ops,
    parse_local_gate_specs,
)

DEFAULT_FEATURE_MAP = (
    ("q0", "rx", "a1"),
    ("q1", "rx", "a2"),
    ("q2", "rx", "a3"),
    ("q3", "rx", "phi1"),
    ("q4", "rx", "phi2"),
    ("q5", "rx", "phi3"),
    ("q5", "rz", "a0"),
)

DEFAULT_LAYER1 = (
    ("q0", "ry", "theta_l1_q0_ry"),
    ("q0", "rz", "theta_l1_q0_rz"),
    ("q1", "ry", "theta_l1_q1_ry"),
    ("q1", "rz", "theta_l1_q1_rz"),
    ("q2", "ry", "theta_l1_q2_ry"),
    ("q2", "rz", "theta_l1_q2_rz"),
    ("q3", "ry", "theta_l1_q3_ry"),
    ("q3", "rz", "theta_l1_q3_rz"),
    ("q4", "ry", "theta_l1_q4_ry"),
    ("q4", "rz", "theta_l1_q4_rz"),
    ("q5", "ry", "theta_l1_q5_ry"),
    ("q5", "rz", "theta_l1_q5_rz"),
)

DEFAULT_LOCAL_GROUP_EDGES = (("q1", "q0"), ("q3", "q2"), ("q5", "q4"))

DEFAULT_LAYER2 = (
    ("q1", "ry", "theta_l2_q1_ry"),
    ("q1", "rz", "theta_l2_q1_rz"),
    ("q2", "ry", "theta_l2_q2_ry"),
    ("q2", "rz", "theta_l2_q2_rz"),
    ("q3", "ry", "theta_l2_q3_ry"),
    ("q3", "rz", "theta_l2_q3_rz"),
    ("q4", "ry", "theta_l2_q4_ry"),
    ("q4", "rz", "theta_l2_q4_rz"),
)

DEFAULT_BRIDGE_EDGES = (("q2", "q1"), ("q4", "q3"))


def _build_layer1_entries(block_index: int) -> tuple[tuple[str, str, str], ...]:
    return tuple(
        entry
        for qubit in range(6)
        for entry in (
            (f"q{qubit}", "ry", f"theta_b{block_index}_l1_q{qubit}_ry"),
            (f"q{qubit}", "rz", f"theta_b{block_index}_l1_q{qubit}_rz"),
        )
    )


def _build_layer2_entries(block_index: int) -> tuple[tuple[str, str, str], ...]:
    return tuple(
        entry
        for qubit in (1, 2, 3, 4)
        for entry in (
            (f"q{qubit}", "ry", f"theta_b{block_index}_l2_q{qubit}_ry"),
            (f"q{qubit}", "rz", f"theta_b{block_index}_l2_q{qubit}_rz"),
        )
    )


def _build_block_stages(block_index: int) -> tuple[CircuitStageSpec, ...]:
    return (
        CircuitStageSpec(
            name=f"block{block_index}_layer1_local",
            local_gates=parse_local_gate_specs(_build_layer1_entries(block_index)),
        ),
        CircuitStageSpec(
            name=f"block{block_index}_layer1_group_entanglement",
            entanglement_ops=parse_entanglement_ops(
                DEFAULT_LOCAL_GROUP_EDGES,
                gate="cnot",
            ),
        ),
        CircuitStageSpec(
            name=f"block{block_index}_layer2_bridge_local",
            local_gates=parse_local_gate_specs(_build_layer2_entries(block_index)),
        ),
        CircuitStageSpec(
            name=f"block{block_index}_layer2_bridge_entanglement",
            entanglement_ops=parse_entanglement_ops(
                DEFAULT_BRIDGE_EDGES,
                gate="cnot",
            ),
        ),
    )


def _resolve_reupload_cfg(
    model_cfg: dict[str, Any],
) -> tuple[bool, int, tuple[tuple[str, str, str], ...]]:
    encoding_cfg = model_cfg.get("encoding", {})
    if not isinstance(encoding_cfg, dict):
        return False, 0, ()

    reupload_cfg_raw = encoding_cfg.get("reupload", {})
    reupload_cfg = reupload_cfg_raw if isinstance(reupload_cfg_raw, dict) else {}
    enabled = bool(reupload_cfg.get("enabled", False))
    if not enabled:
        return False, 0, ()

    n_layers = int(reupload_cfg.get("n_reupload_layers", 1))
    if n_layers < 1:
        raise ValueError(
            "hierarchical_bridge_cnot requires model.encoding.reupload.n_reupload_layers >= 1 when enabled."
        )

    scope = str(reupload_cfg.get("scope", "full")).lower()
    if scope != "full":
        raise ValueError(
            "hierarchical_bridge_cnot model.encoding.reupload.scope currently only supports 'full'."
        )

    layout_raw = reupload_cfg.get("layout")
    if layout_raw is not None:
        if not isinstance(layout_raw, (list, tuple)):
            raise ValueError(
                "hierarchical_bridge_cnot model.encoding.reupload.layout must be a sequence when provided."
            )
        layout = tuple(
            (str(qubit), str(gate), str(symbol)) for qubit, gate, symbol in layout_raw
        )
        return True, n_layers, layout

    return True, n_layers, DEFAULT_FEATURE_MAP


def _build_reupload_stages(
    gap_index: int,
    n_reupload_layers: int,
    reupload_layout: tuple[tuple[str, str, str], ...],
) -> tuple[CircuitStageSpec, ...]:
    return tuple(
        CircuitStageSpec(
            name=f"gap{gap_index}_reupload{layer_index}",
            local_gates=parse_local_gate_specs(reupload_layout),
        )
        for layer_index in range(1, n_reupload_layers + 1)
    )


def build_hierarchical_bridge_cnot_spec(model_cfg: dict[str, Any]) -> AnsatzSpec:
    """Build the staged 6-qubit hierarchical bridge CNOT ansatz."""

    readout_cfg = model_cfg.get("readout", {})
    n_blocks = int(model_cfg.get("n_blocks", 1))
    if n_blocks < 1:
        raise ValueError("hierarchical_bridge_cnot requires model.n_blocks >= 1.")
    reupload_enabled, n_reupload_layers, reupload_layout = _resolve_reupload_cfg(
        model_cfg
    )

    stages = [
        CircuitStageSpec(
            name="feature_map",
            local_gates=parse_local_gate_specs(DEFAULT_FEATURE_MAP),
        ),
    ]
    for block_index in range(1, n_blocks + 1):
        stages.extend(_build_block_stages(block_index))
        if reupload_enabled and block_index < n_blocks:
            stages.extend(
                _build_reupload_stages(
                    gap_index=block_index,
                    n_reupload_layers=n_reupload_layers,
                    reupload_layout=reupload_layout,
                )
            )

    return AnsatzSpec(
        name="hierarchical_bridge_cnot",
        n_qubits=int(model_cfg.get("n_qubits", 6)),
        n_blocks=n_blocks,
        encoding_strategy="custom_staged",
        construction_mode="custom_staged",
        staged_circuit=tuple(stages),
        single_qubit_gates=("rx", "ry", "rz"),
        entanglement_name="hierarchical_bridge_cnot",
        parameter_prefix="theta",
        readout_observable=str(readout_cfg.get("observable", "z0")),
        description=(
            "Six-qubit staged ansatz with seven-feature map and repeated "
            "hierarchical bridge-refinement blocks via CNOT couplings."
        ),
    )
