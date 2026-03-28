"""Registry for structured QCRL ansatz specifications."""

from __future__ import annotations

from typing import Any, Callable

from .control_lightreuse_cross import build_control_lightreuse_cross_spec
from .hierarchical_bridge_cnot import build_hierarchical_bridge_cnot_spec
from .medium_reupload_cz import build_medium_reupload_cz_spec
from .small_reupload_ring import build_small_reupload_ring_spec
from .specs import AnsatzSpec

AnsatzBuilder = Callable[[dict[str, Any]], AnsatzSpec]

_ANSATZ_BUILDERS: dict[str, AnsatzBuilder] = {
    "small_reupload_ring": build_small_reupload_ring_spec,
    "medium_reupload_cz": build_medium_reupload_cz_spec,
    "control_lightreuse_cross": build_control_lightreuse_cross_spec,
    "hierarchical_bridge_cnot": build_hierarchical_bridge_cnot_spec,
}


def get_ansatz_builder(name: str) -> AnsatzBuilder:
    """Return the registered builder for a named ansatz."""

    try:
        return _ANSATZ_BUILDERS[name]
    except KeyError as exc:
        available = ", ".join(sorted(_ANSATZ_BUILDERS))
        raise KeyError(f"Unknown ansatz '{name}'. Available: {available}") from exc


def list_ansatz_names() -> list[str]:
    """Return all registered ansatz names."""

    return sorted(_ANSATZ_BUILDERS)


def build_ansatz_spec(model_cfg: dict[str, Any]) -> AnsatzSpec:
    """Build a structured ansatz spec from model configuration."""

    name = str(model_cfg.get("name", ""))
    builder = get_ansatz_builder(name)
    return builder(model_cfg)
