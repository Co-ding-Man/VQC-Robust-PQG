"""Run independent RIPV ablation analyses without affecting the main workflow."""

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
            "Run independent RIPV ablation analyses for projected, random, and "
            "direct-theta update modes."
        )
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="Path to experiment YAML config."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=False,
        help="Optional shared run directory. Results are written under analysis/ripv_ablation.",
    )
    parser.add_argument(
        "--seed",
        type=Path,
        required=False,
        help="Optional override path for control seed (.npy or canonical .npz).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=False,
        help="Optional surrogate checkpoint path required when surrogate_projected is selected.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=[
            "exact_projected",
            "surrogate_projected",
            "random_projected",
            "theta_direct",
        ],
        help="Ablation modes to run.",
    )
    parser.add_argument(
        "--random-seeds",
        nargs="*",
        type=int,
        default=[0, 1, 2, 3],
        help="Random seeds for random_projected mode.",
    )
    parser.add_argument(
        "--reference-label",
        type=str,
        default="exact_projected",
        help="Reference label used for summary comparisons.",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=64,
        help="Interpolation grid size when comparing trajectories against the reference.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from src.config import load_experiment_config, resolve_config_paths, validate_config
    from src.data.seed_io import load_control_seed, load_control_seed_from_config
    from src.io.artifact_paths import create_run_directories
    from src.oracles.exact_psd_cost import ExactPsdCostProvider
    from src.oracles.pulse_area_theta import PulseAreaThetaOracle
    from src.oracles.surrogate_cost import SurrogateCostProvider
    from src.qcrl.predictor import load_surrogate_predictor
    from src.ripv import (
        SUPPORTED_ABLATION_MODES,
        evaluate_ablation_trajectory,
        run_ripv_ablation_mode,
        save_ablation_evaluation_npz,
        save_ablation_trajectory_npz,
        summarize_ablation_suite,
    )

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = load_experiment_config(args.config)
    cfg = resolve_config_paths(cfg, args.config)
    validate_config(cfg)

    resolved_modes = [str(mode).strip().lower() for mode in args.modes]
    for mode in resolved_modes:
        if mode not in SUPPORTED_ABLATION_MODES:
            raise ValueError(
                f"Unsupported ablation mode '{mode}'. Expected one of {SUPPORTED_ABLATION_MODES}."
            )

    theta_oracle = PulseAreaThetaOracle()
    if args.seed is not None:
        seed = load_control_seed(args.seed, theta_oracle=theta_oracle)
    else:
        seed = load_control_seed_from_config(
            cfg["ripv"]["initial_control"],
            theta_oracle=theta_oracle,
        )

    run_dirs = create_run_directories(cfg, run_dir_override=args.run_dir)
    analysis_root = run_dirs["run_dir"] / "analysis" / "ripv_ablation"
    analysis_root.mkdir(parents=True, exist_ok=True)

    exact_provider = ExactPsdCostProvider()
    surrogate_provider = None
    if "surrogate_projected" in resolved_modes:
        checkpoint_path = args.checkpoint or cfg["ripv"].get("model_checkpoint")
        if checkpoint_path is None:
            raise ValueError(
                "surrogate_projected mode requires --checkpoint or ripv.model_checkpoint."
            )
        surrogate_model = load_surrogate_predictor(checkpoint_path, cfg)
        surrogate_provider = SurrogateCostProvider(surrogate_model)
    else:
        checkpoint_path = args.checkpoint

    trajectories = []
    evaluations = []

    for mode in resolved_modes:
        if mode == "random_projected":
            if not args.random_seeds:
                raise ValueError(
                    "random_projected mode requires at least one --random-seeds value."
                )
            for random_seed in args.random_seeds:
                label = f"random_projected/seed-{int(random_seed):03d}"
                trajectory = run_ripv_ablation_mode(
                    mode,
                    theta_oracle,
                    seed,
                    cfg,
                    random_seed=int(random_seed),
                    label=label,
                )
                evaluation = evaluate_ablation_trajectory(
                    trajectory,
                    cfg,
                    exact_cost_provider=exact_provider,
                )
                mode_root = (
                    analysis_root / "random_projected" / f"seed-{int(random_seed):03d}"
                )
                save_ablation_trajectory_npz(mode_root / "trajectory.npz", trajectory)
                save_ablation_evaluation_npz(mode_root / "exact_eval.npz", evaluation)
                trajectories.append(trajectory)
                evaluations.append(evaluation)
            continue

        provider = None
        if mode == "exact_projected":
            provider = exact_provider
        elif mode == "surrogate_projected":
            provider = surrogate_provider
        trajectory = run_ripv_ablation_mode(
            mode,
            theta_oracle,
            seed,
            cfg,
            cost_provider=provider,
            label=mode,
        )
        evaluation = evaluate_ablation_trajectory(
            trajectory,
            cfg,
            exact_cost_provider=exact_provider,
        )
        mode_root = analysis_root / mode
        save_ablation_trajectory_npz(mode_root / "trajectory.npz", trajectory)
        save_ablation_evaluation_npz(mode_root / "exact_eval.npz", evaluation)
        trajectories.append(trajectory)
        evaluations.append(evaluation)

    summary = summarize_ablation_suite(
        trajectories,
        evaluations,
        reference_label=args.reference_label,
        grid_size=args.grid_size,
    )
    summary["config_path"] = str(args.config.resolve())
    summary["run_dir"] = str(run_dirs["run_dir"].resolve())
    summary["analysis_root"] = str(analysis_root.resolve())
    if checkpoint_path is not None:
        summary["checkpoint_path"] = str(Path(checkpoint_path).resolve())

    summary_path = analysis_root / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("RIPV ablation analysis completed.")
    print(f"Analysis root: {analysis_root}")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
