"""Analyze filter functions for a canonical RIPV trajectory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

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
from src.io.canonical_npz import load_trajectory_npz, save_filter_analysis_npz
from src.validation.filter_analysis import analyze_single_theta, analyze_theta_grid


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze filter functions from a canonical RIPV trajectory."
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
        "--theta",
        type=float,
        required=False,
        help="Optional single-theta override. Defaults to the midpoint of the trajectory theta range.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=False,
        help="Optional explicit run directory. Use this to write filter-analysis artifacts into an existing workflow directory.",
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

    if args.theta is None:
        theta = float(
            0.5 * (np.min(trajectory.theta_path) + np.max(trajectory.theta_path))
        )
    else:
        theta = float(args.theta)

    artifact = analyze_single_theta(trajectory, theta, cfg)
    save_filter_analysis_npz(
        run_dirs["metrics"] / "filter_analysis_single.npz", artifact
    )

    grid_summary = analyze_theta_grid(trajectory, cfg)
    summary_path = run_dirs["metrics"] / "filter_analysis_summary.json"
    summary_payload = {
        "theta_samples": np.asarray(
            grid_summary["theta_samples"], dtype=np.float64
        ).tolist(),
        "robust_roi": np.asarray(grid_summary["robust_roi"], dtype=np.float64).tolist(),
        "baseline_roi": np.asarray(
            grid_summary["baseline_roi"], dtype=np.float64
        ).tolist(),
    }
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
