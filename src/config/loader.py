"""YAML configuration loading and path resolution utilities."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

_PATH_LIKE_SUFFIXES = ("_path", "_dir", "_file", "_files")


def load_experiment_config(path: str | Path) -> dict[str, Any]:
    """Load an experiment configuration YAML file."""

    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    if not isinstance(config, dict):
        raise TypeError("Experiment configuration root must be a mapping.")
    return config


def _looks_like_relative_path(value: str) -> bool:
    if value == "":
        return False
    return not Path(value).is_absolute()


def _resolve_value(value: Any, base_dir: Path, key_name: str | None = None) -> Any:
    if isinstance(value, dict):
        return {
            key: _resolve_value(sub_value, base_dir, key)
            for key, sub_value in value.items()
        }
    if isinstance(value, list):
        if key_name and key_name.endswith("_files"):
            return [
                str((base_dir / item).resolve())
                if isinstance(item, str) and _looks_like_relative_path(item)
                else item
                for item in value
            ]
        return [_resolve_value(item, base_dir, None) for item in value]
    if (
        isinstance(value, str)
        and key_name
        and key_name.endswith(("_path", "_dir", "_file"))
    ):
        return (
            str((base_dir / value).resolve())
            if _looks_like_relative_path(value)
            else value
        )
    return value


def resolve_config_paths(
    cfg: dict[str, Any], config_path: str | Path
) -> dict[str, Any]:
    """Resolve relative path-like fields in configuration against config location."""

    base_dir = Path(config_path).resolve().parent
    resolved = copy.deepcopy(cfg)
    return {
        key: _resolve_value(value, base_dir, key) for key, value in resolved.items()
    }


def dump_config_snapshot(cfg: dict[str, Any], output_path: str | Path) -> None:
    """Persist a fully resolved config snapshot as YAML."""

    resolved = Path(output_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, allow_unicode=True, sort_keys=False)
