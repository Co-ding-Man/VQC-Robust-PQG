"""Validation helpers for experiment configuration dictionaries."""

from __future__ import annotations

from typing import Any

from ..data.contracts import CONTROL_DIM, COST_NAME_PSD_LOSS_TOTAL


def _require_mapping(cfg: dict[str, Any], key: str) -> dict[str, Any]:
    value = cfg.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section '{key}' must be a mapping.")
    return value


def validate_config(cfg: dict[str, Any]) -> None:
    """Validate essential structural and semantic constraints of the config."""

    if not isinstance(cfg, dict):
        raise TypeError("Configuration must be a dictionary.")

    required_sections = [
        "experiment",
        "data",
        "transforms",
        "model",
        "train",
        "eval",
        "oracles",
        "ripv",
        "validation",
        "viz",
        "runtime",
        "artifacts",
    ]
    for section in required_sections:
        _require_mapping(cfg, section)

    data_cfg = _require_mapping(cfg, "data")
    model_cfg = _require_mapping(cfg, "model")
    transforms_cfg = _require_mapping(cfg, "transforms")
    train_cfg = _require_mapping(cfg, "train")
    oracles_cfg = _require_mapping(cfg, "oracles")
    ripv_cfg = _require_mapping(cfg, "ripv")
    validation_cfg = _require_mapping(cfg, "validation")
    runtime_cfg = _require_mapping(cfg, "runtime")

    dataset_files = data_cfg.get("qcrl_dataset_files")
    if not isinstance(dataset_files, list) or not dataset_files:
        raise ValueError("data.qcrl_dataset_files must be a non-empty list.")

    if data_cfg.get("cost_name_expected") != COST_NAME_PSD_LOSS_TOTAL:
        raise ValueError(
            f"data.cost_name_expected must be '{COST_NAME_PSD_LOSS_TOTAL}'."
        )

    required_keys = _require_mapping(data_cfg, "required_keys")
    if required_keys.get("controls") != "controls":
        raise ValueError("data.required_keys.controls must be 'controls'.")
    if required_keys.get("costs") != "costs":
        raise ValueError("data.required_keys.costs must be 'costs'.")

    schema_cfg = _require_mapping(data_cfg, "schema")
    if schema_cfg.get("control_dim") != CONTROL_DIM:
        raise ValueError(f"data.schema.control_dim must equal {CONTROL_DIM}.")
    if schema_cfg.get("controls_dtype") != "float64":
        raise ValueError("data.schema.controls_dtype must be 'float64'.")
    if schema_cfg.get("costs_dtype") != "float64":
        raise ValueError("data.schema.costs_dtype must be 'float64'.")

    split_cfg = _require_mapping(data_cfg, "split")
    ratios = [
        split_cfg.get("train_ratio"),
        split_cfg.get("val_ratio"),
        split_cfg.get("test_ratio"),
    ]
    if not all(isinstance(value, (int, float)) for value in ratios):
        raise ValueError("data.split ratios must be numeric.")
    if abs(sum(float(value) for value in ratios) - 1.0) > 1e-8:
        raise ValueError("data.split ratios must sum to 1.0.")

    input_transform = _require_mapping(transforms_cfg, "input")
    target_transform = _require_mapping(transforms_cfg, "target")
    if input_transform.get("name") != "featurewise_affine_to_pi":
        raise ValueError("transforms.input.name must be 'featurewise_affine_to_pi'.")
    if target_transform.get("name") != "minmax_to_minus_one_one":
        raise ValueError("transforms.target.name must be 'minmax_to_minus_one_one'.")

    if model_cfg.get("input_dim") != CONTROL_DIM:
        raise ValueError(f"model.input_dim must equal {CONTROL_DIM}.")
    if model_cfg.get("framework") != "mindquantum":
        raise ValueError("model.framework must be 'mindquantum'.")
    if model_cfg.get("dtype") != "float64":
        raise ValueError("model.dtype must be 'float64'.")

    readout_cfg = _require_mapping(model_cfg, "readout")
    head_type = str(readout_cfg.get("head_type", "single_observable"))
    if head_type not in {"single_observable", "linear_z_expectation"}:
        raise ValueError(
            "model.readout.head_type must be 'single_observable' or 'linear_z_expectation'."
        )
    if head_type == "single_observable":
        observable = readout_cfg.get("observable", "z0")
        if not isinstance(observable, str):
            raise ValueError(
                "model.readout.observable must be a string for single_observable head."
            )
    observables = readout_cfg.get("observables")
    if observables is not None and not isinstance(observables, (list, tuple)):
        raise ValueError("model.readout.observables must be a sequence when provided.")

    loss_cfg = _require_mapping(train_cfg, "loss")
    if loss_cfg.get("name") != "mse":
        raise ValueError("train.loss.name must be 'mse'.")

    theta_cfg = _require_mapping(oracles_cfg, "theta")
    if theta_cfg.get("enabled") is not True:
        raise ValueError("oracles.theta.enabled must be true for the current pipeline.")

    reference_cost_cfg = _require_mapping(oracles_cfg, "reference_cost")
    objective_name = reference_cost_cfg.get("objective_name")
    if objective_name not in (None, COST_NAME_PSD_LOSS_TOTAL):
        raise ValueError(
            f"oracles.reference_cost.objective_name must be '{COST_NAME_PSD_LOSS_TOTAL}' when provided."
        )

    projector_cfg = _require_mapping(ripv_cfg, "projector")
    if projector_cfg.get("orthogonalization") != "gram_schmidt":
        raise ValueError("ripv.projector.orthogonalization must be 'gram_schmidt'.")

    initial_control_cfg = _require_mapping(ripv_cfg, "initial_control")
    initial_source = str(initial_control_cfg.get("source", "inline")).lower()
    if initial_source not in {"inline", "npy", "npz"}:
        raise ValueError(
            "ripv.initial_control.source must be 'inline', 'npy', or 'npz'."
        )
    if initial_source == "inline":
        inline_control = initial_control_cfg.get("inline_control")
        if not isinstance(inline_control, list) or len(inline_control) != CONTROL_DIM:
            raise ValueError(
                f"ripv.initial_control.inline_control must be a length-{CONTROL_DIM} list."
            )
    else:
        file_path = initial_control_cfg.get("file_path")
        if not isinstance(file_path, str) or not file_path:
            raise ValueError(
                "ripv.initial_control.file_path must be a non-empty string for npy/npz sources."
            )

    theta_scan_cfg = _require_mapping(ripv_cfg, "theta_scan")
    start = theta_scan_cfg.get("start")
    target = theta_scan_cfg.get("target")
    delta = theta_scan_cfg.get("delta")
    if not all(isinstance(value, (int, float)) for value in (start, target, delta)):
        raise ValueError("ripv.theta_scan.{start,target,delta} must be numeric.")
    if float(target) <= float(start):
        raise ValueError("ripv.theta_scan.target must be greater than start.")
    if float(delta) <= 0.0:
        raise ValueError("ripv.theta_scan.delta must be positive.")

    validation_export_cfg = _require_mapping(validation_cfg, "export")
    if not isinstance(validation_export_cfg.get("landscape_npz"), bool):
        raise ValueError("validation.export.landscape_npz must be boolean.")

    if runtime_cfg.get("default_float_dtype") != "float64":
        raise ValueError("runtime.default_float_dtype must be 'float64'.")
