"""Validate RIPV ablation trajectories at a single theta across noise strengths."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate RIPV ablation trajectories at one target theta across the "
            "configured noise strengths."
        )
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="Path to experiment YAML config."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=False,
        help="Optional shared run directory. Defaults to the config-derived run dir.",
    )
    parser.add_argument(
        "--analysis-root",
        type=Path,
        required=False,
        help="Optional override for the ablation analysis root. Defaults to <run_dir>/analysis/ripv_ablation.",
    )
    parser.add_argument(
        "--theta",
        type=float,
        required=True,
        help="Single target theta used for pulse validation.",
    )
    parser.add_argument(
        "--include-baseline",
        action="store_true",
        help="Whether to include the baseline control family at the same theta.",
    )
    parser.add_argument(
        "--aggregate-random",
        action="store_true",
        help="Whether to aggregate random_projected seeds into one summary artifact.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from src.config import load_experiment_config, resolve_config_paths, validate_config
    from src.io.artifact_paths import create_run_directories
    from src.validation import (
        aggregate_single_theta_landscapes,
        discover_ablation_trajectory_paths,
        save_single_theta_landscape_npz,
        summarize_single_theta_landscapes,
        validate_ablation_single_theta_landscape,
        validate_baseline_single_theta_landscape,
    )

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = load_experiment_config(args.config)
    cfg = resolve_config_paths(cfg, args.config)
    validate_config(cfg)

    run_dirs = create_run_directories(cfg, run_dir_override=args.run_dir)
    ablation_root = (
        args.analysis_root
        if args.analysis_root is not None
        else run_dirs["run_dir"] / "analysis" / "ripv_ablation"
    )
    output_root = run_dirs["run_dir"] / "analysis" / "ripv_ablation_validation"
    output_root.mkdir(parents=True, exist_ok=True)

    discovered = discover_ablation_trajectory_paths(ablation_root)
    artifacts: dict[str, object] = {}
    random_artifacts = []

    for label, trajectory_path in discovered.items():
        artifact = validate_ablation_single_theta_landscape(
            trajectory_path,
            theta=float(args.theta),
            cfg=cfg,
        )
        save_single_theta_landscape_npz(
            output_root / label / "single_theta_landscape.npz",
            artifact,
        )
        artifacts[label] = artifact
        if label.startswith("random_projected/"):
            random_artifacts.append(artifact)

    if args.aggregate_random and random_artifacts:
        aggregate = aggregate_single_theta_landscapes(
            random_artifacts,
            label="random_projected/aggregate",
            mode="random_projected",
        )
        save_single_theta_landscape_npz(
            output_root / "random_projected" / "aggregate_single_theta_landscape.npz",
            aggregate,
        )
        artifacts["random_projected/aggregate"] = aggregate

    if args.include_baseline:
        baseline_artifact = validate_baseline_single_theta_landscape(
            float(args.theta),
            cfg,
        )
        save_single_theta_landscape_npz(
            output_root / "baseline" / "single_theta_landscape.npz",
            baseline_artifact,
        )
        artifacts["baseline"] = baseline_artifact

    summary = summarize_single_theta_landscapes(artifacts)  # type: ignore[arg-type]
    summary["theta"] = float(args.theta)
    summary["ablation_root"] = str(Path(ablation_root).resolve())
    summary["output_root"] = str(output_root.resolve())
    summary["config_path"] = str(args.config.resolve())

    summary_path = output_root / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("RIPV ablation single-theta validation completed.")
    print(f"Output root: {output_root}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
