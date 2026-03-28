"""Canonical seed loading and persistence helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .contracts import CONTROL_DIM, ControlSeed, validate_control_seed

if TYPE_CHECKING:
    from ..oracles.theta_oracle import ThetaOracle


def _decode_optional_json(value: np.ndarray | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if value.shape == ():
        raw = value.item()
    else:
        raw = value.tolist()
    if raw in (None, ""):
        return None
    return json.loads(raw)


def _decode_optional_string(value: np.ndarray | None) -> str | None:
    if value is None:
        return None
    if value.shape == ():
        raw = value.item()
    else:
        raw = value.tolist()
    return None if raw in (None, "") else str(raw)


def _load_from_npy(path: Path, theta_oracle: "ThetaOracle | None") -> ControlSeed:
    control = np.asarray(np.load(path), dtype=np.float64)
    if control.shape != (CONTROL_DIM,):
        raise ValueError(
            f"Control seed in {path} must have shape ({CONTROL_DIM},), got {control.shape}."
        )
    theta0 = float(theta_oracle.value(control)) if theta_oracle is not None else None
    seed = ControlSeed(control=control, theta0=theta0, label=path.stem)
    validate_control_seed(seed)
    return seed


def _load_inline_control(
    inline_control: Any,
    *,
    theta0: float | None,
    theta_oracle: "ThetaOracle | None",
    label: str = "inline_control",
    metadata: dict[str, Any] | None = None,
) -> ControlSeed:
    control = np.asarray(inline_control, dtype=np.float64)
    if control.shape != (CONTROL_DIM,):
        raise ValueError(
            "Inline control seed must have shape "
            f"({CONTROL_DIM},), got {control.shape}."
        )
    resolved_theta0 = (
        float(theta0)
        if theta0 is not None
        else float(theta_oracle.value(control)) if theta_oracle is not None else None
    )
    seed = ControlSeed(
        control=control,
        theta0=resolved_theta0,
        label=label,
        metadata=metadata,
    )
    validate_control_seed(seed)
    return seed


def _load_from_npz(path: Path, theta_oracle: "ThetaOracle | None") -> ControlSeed:
    with np.load(path, allow_pickle=False) as data:
        if "control" not in data:
            raise KeyError(f"Missing required key 'control' in seed file: {path}")
        control = np.asarray(data["control"], dtype=np.float64)
        theta0 = float(np.asarray(data["theta0"]).item()) if "theta0" in data else None
        label = _decode_optional_string(data["label"]) if "label" in data else path.stem
        metadata = (
            _decode_optional_json(data["meta_json"]) if "meta_json" in data else None
        )

    if control.shape != (CONTROL_DIM,):
        raise ValueError(
            f"Control seed in {path} must have shape ({CONTROL_DIM},), got {control.shape}."
        )
    if theta0 is None and theta_oracle is not None:
        theta0 = float(theta_oracle.value(control))

    seed = ControlSeed(control=control, theta0=theta0, label=label, metadata=metadata)
    validate_control_seed(seed)
    return seed


def load_control_seed(
    path: str | Path, theta_oracle: "ThetaOracle | None" = None
) -> ControlSeed:
    """Load a control seed from `.npy` or canonical `.npz`."""

    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Control seed not found: {resolved}")
    if resolved.suffix.lower() == ".npy":
        return _load_from_npy(resolved, theta_oracle)
    if resolved.suffix.lower() == ".npz":
        return _load_from_npz(resolved, theta_oracle)
    raise ValueError(f"Unsupported control seed format: {resolved.suffix}")


def load_control_seed_from_config(
    initial_control_cfg: dict[str, Any],
    theta_oracle: "ThetaOracle | None" = None,
) -> ControlSeed:
    """Load a control seed from the `ripv.initial_control` config block."""

    source = str(initial_control_cfg.get("source", "inline")).lower()
    if source == "inline":
        return _load_inline_control(
            initial_control_cfg.get("inline_control"),
            theta0=initial_control_cfg.get("theta0"),
            theta_oracle=theta_oracle,
            metadata={"source": "inline"},
        )
    if source in {"npy", "npz"}:
        file_path = initial_control_cfg.get("file_path")
        if file_path in (None, ""):
            raise ValueError(
                "ripv.initial_control.file_path must be provided for npy/npz sources."
            )
        return load_control_seed(file_path, theta_oracle=theta_oracle)
    raise ValueError(
        "ripv.initial_control.source must be one of 'inline', 'npy', or 'npz'."
    )


def save_control_seed(path: str | Path, seed: ControlSeed) -> None:
    """Persist a canonical control seed as `.npz`."""

    validate_control_seed(seed)
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "control": np.asarray(seed.control, dtype=np.float64),
        "label": np.asarray(seed.label or "", dtype=str),
        "meta_json": np.asarray(
            json.dumps(seed.metadata, ensure_ascii=False)
            if seed.metadata is not None
            else "",
            dtype=str,
        ),
    }
    if seed.theta0 is not None:
        payload["theta0"] = np.asarray(seed.theta0, dtype=np.float64)

    np.savez_compressed(resolved, **payload)
