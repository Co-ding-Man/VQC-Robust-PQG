"""Print/export MindQuantum circuit from config without running the workflow."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _save_svg(circuit: Any, output_path: Path) -> bool:
    """Best-effort save for circuit.svg() output."""

    svg_obj = circuit.svg()
    saveas = getattr(svg_obj, "saveas", None)
    if callable(saveas):
        saveas(str(output_path))
        return True

    repr_svg = getattr(svg_obj, "_repr_svg_", None)
    if callable(repr_svg):
        svg_text = repr_svg()
        if isinstance(svg_text, str) and "<svg" in svg_text:
            output_path.write_text(svg_text, encoding="utf-8")
            return True

    if isinstance(svg_obj, bytes):
        output_path.write_bytes(svg_obj)
        return True

    if isinstance(svg_obj, str) and "<svg" in svg_obj:
        output_path.write_text(svg_obj, encoding="utf-8")
        return True

    return False


def _summary_text(circuit: Any) -> str:
    summary = circuit.summary()
    if isinstance(summary, str):
        return summary
    if summary is None:
        return str(circuit)
    return str(summary)


def _resolve_output_dir(
    config_path: Path,
    explicit_output_dir: Path | None,
    model_cfg: dict[str, Any],
) -> Path:
    if explicit_output_dir is not None:
        return explicit_output_dir.resolve()

    print_cfg_raw = model_cfg.get("print_circuit", {})
    print_cfg = print_cfg_raw if isinstance(print_cfg_raw, dict) else {}
    save_to = print_cfg.get("save_to")
    if isinstance(save_to, str) and save_to.strip():
        candidate = Path(save_to)
        if candidate.is_absolute():
            return candidate.resolve()
        return (config_path.parent / candidate).resolve()

    return (config_path.parent / "outputs" / "circuits").resolve()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Print/export MindQuantum circuit directly from config without "
            "running train/RIPV workflow."
        )
    )
    parser.add_argument(
        "--config", type=Path, required=True, help="Path to experiment YAML config."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=False,
        help="Optional output directory for circuit_summary.txt and circuit.svg.",
    )
    parser.add_argument(
        "--no-svg",
        action="store_true",
        help="Skip exporting circuit.svg and only print/save summary.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from src.config import load_experiment_config, resolve_config_paths, validate_config
    from src.qcrl.model import build_model_spec
    from src.qcrl.mq_backend import build_mq_circuit, validate_mq_backend_compatibility

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    config_path = args.config.resolve()
    cfg = load_experiment_config(config_path)
    cfg = resolve_config_paths(cfg, config_path)
    validate_config(cfg)

    model_cfg = cfg.get("model")
    if not isinstance(model_cfg, dict):
        raise ValueError("Configuration must contain a 'model' mapping.")

    model_spec = build_model_spec(model_cfg)
    validate_mq_backend_compatibility(model_spec)
    circuit = build_mq_circuit(model_spec.ansatz)

    output_dir = _resolve_output_dir(config_path, args.output_dir, model_cfg)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = _summary_text(circuit)
    print("[print_circuit] MindQuantum circuit summary")
    print(summary)

    summary_path = output_dir / "circuit_summary.txt"
    summary_path.write_text(summary, encoding="utf-8")

    svg_path = output_dir / "circuit.svg"
    svg_saved = False
    if not args.no_svg:
        try:
            svg_saved = _save_svg(circuit, svg_path)
        except Exception as exc:
            print(f"[print_circuit] Failed to export SVG: {exc}")

    print(f"Summary file: {summary_path}")
    if args.no_svg:
        print("SVG export skipped by --no-svg.")
    elif svg_saved:
        print(f"SVG file: {svg_path}")
    else:
        print("SVG export not available for current MindQuantum svg() return type.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
