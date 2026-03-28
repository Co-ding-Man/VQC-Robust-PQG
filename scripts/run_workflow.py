"""Run the canonical train -> RIPV -> validation -> filter workflow in one shared run dir."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import analyze_filter, run_ripv, train_qcrl, validate_family
from src.config import load_experiment_config, resolve_config_paths, validate_config
from src.io.artifact_paths import create_run_directories


StepMain = Callable[[list[str] | None], int]


def _shared_run_dir(config_path: Path, explicit_run_dir: Path | None) -> Path:
    cfg = load_experiment_config(config_path)
    cfg = resolve_config_paths(cfg, config_path)
    validate_config(cfg)

    run_dirs = create_run_directories(
        cfg,
        run_dir_override=explicit_run_dir.resolve() if explicit_run_dir is not None else None,
    )
    return run_dirs["run_dir"].resolve()


def _run_step(step_name: str, step_main: StepMain, argv: list[str]) -> None:
    exit_code = step_main(argv)
    if exit_code != 0:
        raise RuntimeError(f"Workflow step '{step_name}' failed with exit code {exit_code}.")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the canonical workflow in one shared run directory: "
            "train -> RIPV -> validation -> filter analysis."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to experiment YAML config.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=False,
        help="Optional explicit shared run directory for the whole workflow.",
    )
    parser.add_argument(
        "--provider",
        choices=("exact", "surrogate"),
        default="surrogate",
        help="Cost provider used by RIPV. Default is surrogate.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=False,
        help="Optional checkpoint override for RIPV. Defaults to the shared run checkpoint.",
    )
    parser.add_argument(
        "--seed",
        type=Path,
        required=False,
        help="Optional seed override for RIPV (.npy or canonical .npz).",
    )
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-ripv", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--skip-filter", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    config_path = args.config.resolve()
    run_dir = _shared_run_dir(config_path, args.run_dir)
    checkpoint_path = (
        args.checkpoint.resolve()
        if args.checkpoint is not None
        else run_dir / "checkpoints" / "surrogate_checkpoint.npz"
    )
    trajectory_path = run_dir / "ripv" / "trajectory.npz"

    if args.skip_ripv and (not args.skip_validation or not args.skip_filter) and not trajectory_path.exists():
        raise ValueError(
            "Validation/filter steps require an existing trajectory when --skip-ripv is used."
        )
    if args.provider == "surrogate" and args.skip_train and not checkpoint_path.exists():
        raise ValueError(
            "Surrogate RIPV requires an existing checkpoint when --skip-train is used."
        )

    if not args.skip_train:
        _run_step(
            "train",
            train_qcrl.main,
            ["--config", str(config_path), "--run-dir", str(run_dir)],
        )

    if not args.skip_ripv:
        ripv_argv = [
            "--config",
            str(config_path),
            "--provider",
            args.provider,
            "--run-dir",
            str(run_dir),
        ]
        if args.seed is not None:
            ripv_argv.extend(["--seed", str(args.seed.resolve())])
        if args.provider == "surrogate":
            ripv_argv.extend(["--checkpoint", str(checkpoint_path)])
        _run_step("ripv", run_ripv.main, ripv_argv)

    if not args.skip_validation:
        _run_step(
            "validation",
            validate_family.main,
            [
                "--config",
                str(config_path),
                "--trajectory",
                str(trajectory_path),
                "--run-dir",
                str(run_dir),
            ],
        )

    if not args.skip_filter:
        _run_step(
            "filter",
            analyze_filter.main,
            [
                "--config",
                str(config_path),
                "--trajectory",
                str(trajectory_path),
                "--run-dir",
                str(run_dir),
            ],
        )

    summary = {
        "config_path": str(config_path),
        "run_dir": str(run_dir),
        "provider": args.provider,
        "steps": {
            "train": not args.skip_train,
            "ripv": not args.skip_ripv,
            "validation": not args.skip_validation,
            "filter": not args.skip_filter,
        },
        "checkpoint_path": str(checkpoint_path),
        "trajectory_path": str(trajectory_path),
    }
    summary_path = run_dir / "metrics" / "workflow_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Workflow completed.")
    print(f"Run directory: {run_dir}")
    print(f"Workflow summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
