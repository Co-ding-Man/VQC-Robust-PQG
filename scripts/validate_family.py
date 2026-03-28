"""Validate a canonical trajectory via fidelity landscapes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    dump_config_snapshot,
    load_experiment_config,
    resolve_config_paths,
    validate_config,
)
from src.io.artifact_paths import create_run_directories
from src.io.canonical_npz import load_trajectory_npz, save_landscape_npz
from src.validation.landscape import (
    validate_baseline_landscape,
    validate_trajectory_landscape,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a canonical RIPV trajectory."
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="Path to experiment YAML config."
    )
    parser.add_argument(
        "--trajectory",
        type=Path,
        required=False,
        help="Optional override path to trajectory.npz.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=False,
        help="Optional explicit run directory. Use this to write validation artifacts into an existing workflow directory.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = load_experiment_config(args.config)
    cfg = resolve_config_paths(cfg, args.config)
    validate_config(cfg)

    run_dirs = create_run_directories(cfg, run_dir_override=args.run_dir)
    dump_config_snapshot(cfg, run_dirs["configs"] / "config_snapshot.yaml")

    trajectory_path = args.trajectory or (run_dirs["ripv"] / "trajectory.npz")
    trajectory = load_trajectory_npz(trajectory_path)

    robust_artifact = validate_trajectory_landscape(trajectory, cfg)
    save_landscape_npz(
        run_dirs["metrics"] / "fidelity_landscape_robust.npz", robust_artifact
    )

    summary = {
        "robust_method": robust_artifact.method,
        "noise_strength_count": int(robust_artifact.noise_strengths.size),
        "robust_has_std": robust_artifact.std_fidelities is not None,
    }

    if bool(cfg["validation"]["baseline"]["enabled"]):
        baseline_artifact = validate_baseline_landscape(cfg)
        save_landscape_npz(
            run_dirs["metrics"] / "fidelity_landscape_baseline.npz", baseline_artifact
        )
        summary["baseline_method"] = baseline_artifact.method
        summary["baseline_has_std"] = baseline_artifact.std_fidelities is not None

    summary_path = run_dirs["metrics"] / "validation_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
