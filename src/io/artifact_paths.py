"""Helpers for standardizing output artifact directories."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any


def create_run_directories(
    cfg: dict[str, Any],
    run_dir_override: str | Path | None = None,
) -> dict[str, Path]:
    """Create standard output directories for a single experiment run.

    When ``run_dir_override`` is provided, all stage artifacts are written into the
    same explicitly selected run directory. This is the recommended way to keep a
    multi-step workflow inside one shared output tree.
    """

    artifacts_cfg = cfg["artifacts"]
    experiment_cfg = cfg["experiment"]
    model_cfg = cfg["model"]

    root_dir = Path(artifacts_cfg["root_dir"])
    if run_dir_override is not None:
        run_dir = Path(run_dir_override)
    else:
        run_name_pattern = artifacts_cfg["run_name_pattern"]
        run_name = run_name_pattern.format(
            date=datetime.now().strftime("%Y%m%d-%H%M%S"),
            experiment_name=experiment_cfg["name"],
            model_name=model_cfg["name"],
        )
        run_dir = root_dir / run_name

    directories_cfg = artifacts_cfg.get("directories", {})
    default_directories = {
        "run_dir": Path("."),
        "checkpoints": Path("checkpoints"),
        "metrics": Path("metrics"),
        "predictions": Path("predictions"),
        "ripv": Path("ripv"),
        "plots": Path("plots"),
        "configs": Path("configs"),
        "logs": Path("logs"),
    }

    resolved: dict[str, Path] = {"root_dir": root_dir, "run_dir": run_dir}
    run_dir.mkdir(parents=True, exist_ok=True)

    for key, default_subdir in default_directories.items():
        if key == "run_dir":
            continue
        subdir = Path(directories_cfg.get(key, str(default_subdir)))
        full_path = run_dir / subdir
        full_path.mkdir(parents=True, exist_ok=True)
        resolved[key] = full_path

    return resolved
