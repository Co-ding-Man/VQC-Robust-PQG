"""Minimal QCRL training-context preparation entry point."""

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
        description="Prepare QCRL training context from canonical dataset files."
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="Path to experiment YAML config."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=False,
        help="Optional explicit run directory. Use this to keep a multi-step workflow in one shared output tree.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from src.config import (
        dump_config_snapshot,
        load_experiment_config,
        resolve_config_paths,
        validate_config,
    )
    from src.data.canonical_dataset import load_canonical_datasets
    from src.io.artifact_paths import create_run_directories
    from src.io.training_artifacts import (
        build_training_artifact_manifest,
        build_training_summary_payload,
        save_training_artifact_manifest,
        save_training_history_artifact,
    )
    from src.qcrl.evaluator import (
        evaluate_qcrl_gradients,
        evaluate_qcrl_model,
        save_gradient_artifact,
        save_prediction_artifact,
    )
    from src.qcrl.trainer import (
        prepare_training_context,
        summarize_training_context,
        train_qcrl_model,
    )

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg = load_experiment_config(args.config)
    cfg = resolve_config_paths(cfg, args.config)
    validate_config(cfg)

    run_dirs = create_run_directories(cfg, run_dir_override=args.run_dir)
    config_snapshot_path = run_dirs["configs"] / "config_snapshot.yaml"
    dump_config_snapshot(cfg, config_snapshot_path)

    dataset = load_canonical_datasets(cfg["data"]["qcrl_dataset_files"])
    context = prepare_training_context(cfg, dataset, run_dirs=run_dirs)
    summary = summarize_training_context(context)
    training_result = train_qcrl_model(cfg, context)
    test_result = evaluate_qcrl_model(training_result.model, context.test_dataset)
    gradient_result = None
    gradient_cfg = cfg.get("eval", {}).get("export_gradients", {})
    if isinstance(gradient_cfg, dict) and bool(gradient_cfg.get("enabled", False)):
        sample_count_raw = gradient_cfg.get("sample_count")
        sample_count = (
            int(sample_count_raw)
            if isinstance(sample_count_raw, int) and sample_count_raw > 0
            else None
        )
        gradient_result = evaluate_qcrl_gradients(
            training_result.model,
            context.test_dataset,
            sample_count=sample_count,
        )

    summary_path = run_dirs["metrics"] / "training_context_summary.json"
    summary_payload = build_training_summary_payload(
        summary,
        training_result,
        test_result,
    )
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    metrics_path = run_dirs["metrics"] / "training_history.npz"
    save_training_history_artifact(
        metrics_path,
        training_result.history,
        metadata=training_result.metadata,
    )

    predictions_path = run_dirs["predictions"] / "test_predictions.npz"
    save_prediction_artifact(
        predictions_path,
        context.test_dataset,
        test_result,
        metadata={
            "checkpoint_path": str(training_result.checkpoint_path)
            if training_result.checkpoint_path
            else None
        },
    )
    if gradient_result is not None:
        gradient_path = run_dirs["predictions"] / "test_gradient_comparison.npz"
        save_gradient_artifact(
            gradient_path,
            gradient_result,
            metadata={
                "checkpoint_path": str(training_result.checkpoint_path)
                if training_result.checkpoint_path
                else None
            },
        )
    manifest_path = run_dirs["metrics"] / "training_artifacts_manifest.json"
    manifest_payload = build_training_artifact_manifest(
        cfg=cfg,
        training_result=training_result,
        evaluation_result=test_result,
        config_snapshot_path=config_snapshot_path,
        summary_path=summary_path,
        history_path=metrics_path,
        predictions_path=predictions_path,
    )
    save_training_artifact_manifest(manifest_path, manifest_payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
