"""Minimal RIPV runner entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a RIPV scan using exact or surrogate cost provider."
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="Path to experiment YAML config."
    )
    parser.add_argument(
        "--seed",
        type=Path,
        required=False,
        help="Optional override path for control seed (.npy or canonical .npz).",
    )
    parser.add_argument(
        "--provider",
        choices=("exact", "surrogate"),
        default="exact",
        help="Cost provider backend used during RIPV.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=False,
        help="Optional surrogate checkpoint path when --provider surrogate is used.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=False,
        help="Optional explicit run directory. Use this to write RIPV artifacts into an existing workflow directory.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from src.config import load_experiment_config, resolve_config_paths, validate_config
    from src.data.seed_io import load_control_seed, load_control_seed_from_config
    from src.io.artifact_paths import create_run_directories
    from src.io.canonical_npz import save_trajectory_npz
    from src.oracles.pulse_area_theta import PulseAreaThetaOracle
    from src.qcrl.evaluator import (
        compare_ripv_gradients,
        compare_ripv_values,
        save_ripv_gradient_comparison_artifact,
        save_ripv_value_comparison_artifact,
    )
    from src.qcrl.predictor import load_surrogate_predictor
    from src.ripv.runner import run_ripv_scan

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = load_experiment_config(args.config)
    cfg = resolve_config_paths(cfg, args.config)
    validate_config(cfg)

    theta_oracle = PulseAreaThetaOracle()
    if args.seed is not None:
        seed = load_control_seed(args.seed, theta_oracle=theta_oracle)
    else:
        seed = load_control_seed_from_config(
            cfg["ripv"]["initial_control"],
            theta_oracle=theta_oracle,
        )
    run_dirs = create_run_directories(cfg, run_dir_override=args.run_dir)

    if args.provider == "exact":
        from src.oracles.exact_psd_cost import ExactPsdCostProvider

        cost_provider = ExactPsdCostProvider()
    else:
        from src.oracles.surrogate_cost import SurrogateCostProvider

        checkpoint_path = args.checkpoint or cfg["ripv"].get("model_checkpoint")
        if checkpoint_path is None:
            raise ValueError(
                "A surrogate checkpoint must be provided via --checkpoint or ripv.model_checkpoint."
            )
        surrogate_model = load_surrogate_predictor(checkpoint_path, cfg)
        cost_provider = SurrogateCostProvider(surrogate_model)

    trajectory = run_ripv_scan(
        cost_provider=cost_provider,
        theta_oracle=theta_oracle,
        seed=seed,
        cfg=cfg,
    )
    save_trajectory_npz(run_dirs["ripv"] / "trajectory.npz", trajectory)

    gradient_compare_cfg = cfg.get("ripv", {}).get("gradient_compare", {})
    gradient_compare_enabled = bool(
        isinstance(gradient_compare_cfg, dict)
        and gradient_compare_cfg.get("enabled", False)
    )
    if args.provider == "surrogate" and gradient_compare_enabled:
        value_comparison = compare_ripv_values(
            surrogate_model,
            trajectory.controls_path,
        )
        save_ripv_value_comparison_artifact(
            run_dirs["ripv"] / "value_comparison.npz",
            value_comparison,
            metadata={
                "provider": args.provider,
                "checkpoint_path": str(checkpoint_path),
            },
        )
        comparison = compare_ripv_gradients(
            surrogate_model,
            trajectory.controls_path,
        )
        save_ripv_gradient_comparison_artifact(
            run_dirs["ripv"] / "gradient_comparison.npz",
            comparison,
            metadata={
                "provider": args.provider,
                "checkpoint_path": str(checkpoint_path),
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
