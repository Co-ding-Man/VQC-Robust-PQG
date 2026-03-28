"""Canonical dataset generation for the migrated single-qubit reference model."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from rpqg.filter_function import calcu_robust_infide_Vns
from rpqg.optimization import amplitude_penalty, smoothness_penalty

from ...data.canonical_dataset import save_canonical_dataset
from ...data.contracts import (
    COST_NAME_PSD_LOSS_TOTAL,
    FEATURE_NAMES,
    QCRLDatasetBundle,
)
from . import model_config, pulse_model

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "scratch" / "generated_sqr_dataset"
DEFAULT_REFERENCE_PARAMS_PATH = (
    Path(__file__).resolve().parent / "assets" / "Rx_robust_params.npy"
)

MANDATORY_EXTRA_METRICS: tuple[str, ...] = (
    "total_loss",
    "psd_loss_weighted",
    "psd_loss_components",
)

OPTIONAL_EXTRA_METRICS: tuple[str, ...] = (
    "pulse_area",
    "pulse_area_loss",
    "smooth_loss",
    "amp_loss",
)


@dataclass(frozen=True)
class SamplingInfo:
    """Sampled controls together with the effective sampling bounds."""

    samples: np.ndarray
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    mode: str


@dataclass(frozen=True)
class CanonicalDatasetArtifacts:
    """Generated canonical dataset artifacts."""

    output_dir: Path
    metadata_path: Path
    full_dataset_path: Path
    split_dataset_paths: dict[str, Path]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class DatasetGenerationOptions:
    """Options for generating canonical SQR datasets."""

    num_samples: int = 10_000
    batch_size: int = 128
    random_seed: int = 42
    sampling_mode: str = "local-gaussian"
    split_ratios: Sequence[float] = (0.8, 0.1, 0.1)
    output_dir: Path = DEFAULT_OUTPUT_DIR
    reference_params_path: Path | None = DEFAULT_REFERENCE_PARAMS_PATH
    save_splits: bool = True
    save_components: bool = True
    target_area: float = float(model_config.TARGET_AREA)
    alpha: float = float(model_config.ALPHA)
    beta: float = float(model_config.BETA)
    gamma: float = float(model_config.GAMMA)
    local_sigma: np.ndarray | None = None
    local_uniform_delta: np.ndarray | None = None
    lower_bounds: np.ndarray | None = None
    upper_bounds: np.ndarray | None = None
    verbose: bool = True


def _vector_to_numpy(
    values: Sequence[float] | np.ndarray | None,
    *,
    name: str,
) -> np.ndarray | None:
    if values is None:
        return None
    array = np.asarray(values, dtype=float)
    if array.shape != (model_config.N_PARAMS,):
        raise ValueError(
            f"{name} must contain exactly {model_config.N_PARAMS} values."
        )
    return array


def _to_serializable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {key: _to_serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serializable(item) for item in value]
    return value


def load_reference_params(reference_params_path: Path | None = None) -> np.ndarray:
    """Load the local sampling center, with a safe fallback to PARAMS_INIT."""

    candidate = reference_params_path
    if candidate is not None and candidate.exists():
        return np.asarray(np.load(candidate), dtype=np.float64)
    return np.asarray(model_config.PARAMS_INIT, dtype=np.float64)


def sample_parameter_sets(
    num_samples: int,
    *,
    rng: np.random.Generator,
    reference_params: np.ndarray,
    sampling_mode: str,
    local_sigma: Sequence[float] | np.ndarray | None = None,
    local_uniform_delta: Sequence[float] | np.ndarray | None = None,
    lower_bounds: Sequence[float] | np.ndarray | None = None,
    upper_bounds: Sequence[float] | np.ndarray | None = None,
) -> SamplingInfo:
    """Sample Fourier control parameters around the reference control."""

    if sampling_mode not in model_config.SAMPLING_MODES:
        raise ValueError(f"Unsupported sampling_mode: {sampling_mode}")

    reference = np.asarray(reference_params, dtype=float)
    sigma = _vector_to_numpy(local_sigma, name="local_sigma")
    delta = _vector_to_numpy(local_uniform_delta, name="local_uniform_delta")
    lower = _vector_to_numpy(lower_bounds, name="lower_bounds")
    upper = _vector_to_numpy(upper_bounds, name="upper_bounds")

    if sigma is None:
        sigma = model_config.DEFAULT_LOCAL_SIGMA.copy()
    if delta is None:
        delta = model_config.DEFAULT_LOCAL_UNIFORM_DELTA.copy()

    if sampling_mode == "local-gaussian":
        samples = rng.normal(
            loc=reference,
            scale=sigma,
            size=(num_samples, model_config.N_PARAMS),
        )
        effective_lower = reference - 3.0 * sigma
        effective_upper = reference + 3.0 * sigma
    elif sampling_mode == "local-uniform":
        effective_lower = reference - delta
        effective_upper = reference + delta
        samples = rng.uniform(
            effective_lower,
            effective_upper,
            size=(num_samples, model_config.N_PARAMS),
        )
    else:
        default_lower, default_upper = model_config.default_global_bounds(reference)
        effective_lower = default_lower if lower is None else lower
        effective_upper = default_upper if upper is None else upper
        samples = rng.uniform(
            effective_lower,
            effective_upper,
            size=(num_samples, model_config.N_PARAMS),
        )

    if lower is not None:
        effective_lower = lower
    if upper is not None:
        effective_upper = upper

    samples = model_config.wrap_phase_values(samples)
    samples = np.clip(samples, effective_lower, effective_upper)
    samples = model_config.wrap_phase_values(samples)

    return SamplingInfo(
        samples=np.asarray(samples, dtype=np.float64),
        lower_bounds=np.asarray(effective_lower, dtype=np.float64),
        upper_bounds=np.asarray(effective_upper, dtype=np.float64),
        mode=sampling_mode,
    )


def create_batched_evaluator(
    *,
    target_area: float,
    alpha: float,
    beta: float,
    gamma: float,
):
    """Create a JIT-compiled batched evaluator for reference metrics."""

    dynm_config = model_config.DYNAMICS_CONFIG_ROI
    ts = dynm_config["ts"]
    dts = jnp.diff(ts)
    gamma_weights = (
        jnp.ones(dynm_config["Vns"].shape[0], dtype=jnp.float64) * gamma
    )

    def evaluate_single(control: jnp.ndarray):
        ucs_ts = pulse_model.pulse(control)
        psd_result = calcu_robust_infide_Vns(
            ucs_ts=ucs_ts,
            dim=dynm_config["dim"],
            P=dynm_config["P"],
            ts=ts,
            dts=dts,
            ws=dynm_config["ws"],
            H0=dynm_config["H0"],
            Hcs=dynm_config["Hcs"],
            Vns=dynm_config["Vns"],
            S_Vns_ws=model_config.S_Vns_ws_roi,
            return_structured=False,
        )
        psd_components = psd_result[1]
        pulse_area = jnp.sum(0.5 * (ucs_ts[:, :-1] + ucs_ts[:, 1:]) * dts[None, :])
        pulse_area_loss = (pulse_area - target_area) ** 2
        smooth_loss = smoothness_penalty(ucs_ts, dts)
        amp_loss = amplitude_penalty(ucs_ts)
        psd_loss_total = jnp.sum(psd_components)
        psd_loss_weighted = gamma_weights @ psd_components
        total_loss = (
            pulse_area_loss
            + alpha * smooth_loss
            + beta * amp_loss
            + psd_loss_weighted
        )

        return (
            total_loss,
            pulse_area,
            pulse_area_loss,
            smooth_loss,
            amp_loss,
            psd_loss_total,
            psd_loss_weighted,
            psd_components,
        )

    return jax.jit(jax.vmap(evaluate_single))


def evaluate_parameter_sets(
    controls: np.ndarray,
    *,
    batch_size: int,
    target_area: float,
    alpha: float,
    beta: float,
    gamma: float,
    verbose: bool,
) -> dict[str, np.ndarray]:
    """Evaluate all metrics required by the canonical dataset bundle."""

    evaluator = create_batched_evaluator(
        target_area=target_area,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )

    num_samples = controls.shape[0]
    num_noise_channels = int(model_config.Vns.shape[0])
    metrics = {
        "total_loss": np.empty(num_samples, dtype=np.float64),
        "pulse_area": np.empty(num_samples, dtype=np.float64),
        "pulse_area_loss": np.empty(num_samples, dtype=np.float64),
        "smooth_loss": np.empty(num_samples, dtype=np.float64),
        "amp_loss": np.empty(num_samples, dtype=np.float64),
        COST_NAME_PSD_LOSS_TOTAL: np.empty(num_samples, dtype=np.float64),
        "psd_loss_weighted": np.empty(num_samples, dtype=np.float64),
        "psd_loss_components": np.empty(
            (num_samples, num_noise_channels),
            dtype=np.float64,
        ),
    }

    batch_starts = range(0, num_samples, batch_size)
    progress = tqdm(batch_starts, desc="Evaluating batches", disable=not verbose)

    for start in progress:
        end = min(start + batch_size, num_samples)
        batch = jnp.asarray(controls[start:end], dtype=jnp.float64)
        (
            total_loss,
            pulse_area,
            pulse_area_loss,
            smooth_loss,
            amp_loss,
            psd_loss_total,
            psd_loss_weighted,
            psd_loss_components,
        ) = evaluator(batch)

        metrics["total_loss"][start:end] = np.asarray(
            jax.device_get(total_loss),
            dtype=np.float64,
        )
        metrics["pulse_area"][start:end] = np.asarray(
            jax.device_get(pulse_area),
            dtype=np.float64,
        )
        metrics["pulse_area_loss"][start:end] = np.asarray(
            jax.device_get(pulse_area_loss),
            dtype=np.float64,
        )
        metrics["smooth_loss"][start:end] = np.asarray(
            jax.device_get(smooth_loss),
            dtype=np.float64,
        )
        metrics["amp_loss"][start:end] = np.asarray(
            jax.device_get(amp_loss),
            dtype=np.float64,
        )
        metrics[COST_NAME_PSD_LOSS_TOTAL][start:end] = np.asarray(
            jax.device_get(psd_loss_total),
            dtype=np.float64,
        )
        metrics["psd_loss_weighted"][start:end] = np.asarray(
            jax.device_get(psd_loss_weighted),
            dtype=np.float64,
        )
        metrics["psd_loss_components"][start:end] = np.asarray(
            jax.device_get(psd_loss_components),
            dtype=np.float64,
        )

    return metrics


def create_split_indices(
    num_samples: int,
    split_ratios: Sequence[float],
    *,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Create deterministic train/val/test split indices."""

    if len(split_ratios) != 3:
        raise ValueError(
            "split_ratios must contain exactly three values: train, val, test."
        )

    ratios = np.asarray(split_ratios, dtype=float)
    if not np.isclose(np.sum(ratios), 1.0, atol=1e-8):
        raise ValueError("split_ratios must sum to 1.0")

    permutation = rng.permutation(num_samples)
    n_train = int(num_samples * ratios[0])
    n_val = int(num_samples * ratios[1])
    n_test = num_samples - n_train - n_val

    return {
        "train": permutation[:n_train],
        "val": permutation[n_train : n_train + n_val],
        "test": permutation[n_train + n_val : n_train + n_val + n_test],
    }


def select_extra_metrics(
    all_metrics: Mapping[str, np.ndarray],
    *,
    save_components: bool,
) -> dict[str, np.ndarray]:
    """Select which non-cost metrics should be embedded in the canonical bundle."""

    metric_names: set[str] = set(MANDATORY_EXTRA_METRICS)
    if save_components:
        metric_names.update(OPTIONAL_EXTRA_METRICS)
    return {
        name: np.asarray(all_metrics[name], dtype=np.float64)
        for name in metric_names
    }


def build_dataset_bundle(
    *,
    controls: np.ndarray,
    metrics: Mapping[str, np.ndarray],
    metadata: dict[str, Any] | None,
    indices: np.ndarray | None = None,
) -> QCRLDatasetBundle:
    """Build a validated canonical dataset bundle."""

    selected_controls = controls if indices is None else controls[indices]
    selected_costs = (
        np.asarray(metrics[COST_NAME_PSD_LOSS_TOTAL], dtype=np.float64)
        if indices is None
        else np.asarray(metrics[COST_NAME_PSD_LOSS_TOTAL], dtype=np.float64)[indices]
    )
    selected_indices = None if indices is None else np.asarray(indices, dtype=np.int64)
    extra_metrics = {
        name: (
            np.asarray(values, dtype=np.float64)
            if indices is None
            else np.asarray(values, dtype=np.float64)[indices]
        )
        for name, values in metrics.items()
        if name != COST_NAME_PSD_LOSS_TOTAL
    }

    return QCRLDatasetBundle(
        controls=np.asarray(selected_controls, dtype=np.float64),
        costs=selected_costs,
        feature_names=FEATURE_NAMES,
        cost_name=COST_NAME_PSD_LOSS_TOTAL,
        indices=selected_indices,
        extra_metrics=extra_metrics,
        metadata=metadata,
    )


def _metric_summary(values: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }


def build_metadata(
    *,
    options: DatasetGenerationOptions,
    reference_params: np.ndarray,
    sampling_info: SamplingInfo,
    metrics: Mapping[str, np.ndarray],
    split_indices: Mapping[str, np.ndarray],
    artifacts: Mapping[str, Any],
) -> dict[str, Any]:
    """Build project-facing metadata for generated canonical datasets."""

    metric_summary = {
        name: _metric_summary(np.asarray(values))
        for name, values in metrics.items()
        if name != "psd_loss_components"
    }
    control_summary = {
        feature_name: _metric_summary(sampling_info.samples[:, idx])
        for idx, feature_name in enumerate(FEATURE_NAMES)
    }

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "generator": "src.reference.sqr.dataset_generation",
        "artifact_format": "canonical_qcrl_dataset_npz",
        "reference_model": "src.reference.sqr",
        "feature_names": list(FEATURE_NAMES),
        "n_params": model_config.N_PARAMS,
        "dataset_size": options.num_samples,
        "batch_size": options.batch_size,
        "random_seed": options.random_seed,
        "save_components": options.save_components,
        "sampling": {
            "mode": sampling_info.mode,
            "reference_params_path": options.reference_params_path,
            "reference_params": reference_params,
            "lower_bounds": sampling_info.lower_bounds,
            "upper_bounds": sampling_info.upper_bounds,
            "local_sigma": options.local_sigma,
            "local_uniform_delta": options.local_uniform_delta,
        },
        "split_ratios": {
            "train": float(options.split_ratios[0]),
            "val": float(options.split_ratios[1]),
            "test": float(options.split_ratios[2]),
        },
        "split_sizes": {
            split_name: int(len(indices))
            for split_name, indices in split_indices.items()
        },
        "loss": {
            "target_area": options.target_area,
            "alpha": options.alpha,
            "beta": options.beta,
            "gamma": options.gamma,
            "cost_name": COST_NAME_PSD_LOSS_TOTAL,
        },
        "dynamics": {
            "num_noise_channels": int(model_config.Vns.shape[0]),
            "num_frequency_points_roi": int(model_config.ws_roi.shape[0]),
            "num_frequency_points_env": int(model_config.ws_env.shape[0]),
            "num_time_steps": int(model_config.Nt),
            "time_horizon": float(model_config.Tf),
        },
        "controls_summary": control_summary,
        "metrics_summary": metric_summary,
        "artifacts": dict(artifacts),
    }
    return _to_serializable(metadata)


def _metadata_for_partition(
    metadata: Mapping[str, Any],
    *,
    split_name: str,
    dataset_path: Path,
    num_samples: int,
) -> dict[str, Any]:
    payload = dict(metadata)
    payload["dataset_role"] = split_name
    payload["dataset_path"] = str(dataset_path)
    payload["dataset_size"] = int(num_samples)
    return payload


def generate_canonical_dataset(
    options: DatasetGenerationOptions | None = None,
) -> CanonicalDatasetArtifacts:
    """Generate canonical SQR datasets directly from the migrated reference model."""

    options = options or DatasetGenerationOptions()
    output_dir = Path(options.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_params = load_reference_params(options.reference_params_path)
    sampling_rng = np.random.default_rng(options.random_seed)
    split_rng = np.random.default_rng(options.random_seed + 1)

    sampling_info = sample_parameter_sets(
        options.num_samples,
        rng=sampling_rng,
        reference_params=reference_params,
        sampling_mode=options.sampling_mode,
        local_sigma=options.local_sigma,
        local_uniform_delta=options.local_uniform_delta,
        lower_bounds=options.lower_bounds,
        upper_bounds=options.upper_bounds,
    )
    all_metrics = evaluate_parameter_sets(
        sampling_info.samples,
        batch_size=options.batch_size,
        target_area=options.target_area,
        alpha=options.alpha,
        beta=options.beta,
        gamma=options.gamma,
        verbose=options.verbose,
    )
    metrics_to_save = {
        COST_NAME_PSD_LOSS_TOTAL: np.asarray(
            all_metrics[COST_NAME_PSD_LOSS_TOTAL],
            dtype=np.float64,
        ),
        **select_extra_metrics(
            all_metrics,
            save_components=options.save_components,
        ),
    }
    split_indices = create_split_indices(
        options.num_samples,
        options.split_ratios,
        rng=split_rng,
    )

    full_dataset_path = output_dir / "dataset_full.npz"
    split_dataset_paths = {
        split_name: output_dir / f"{split_name}.npz"
        for split_name in split_indices
    }

    metadata_path = output_dir / "metadata.json"
    metadata = build_metadata(
        options=options,
        reference_params=reference_params,
        sampling_info=sampling_info,
        metrics=metrics_to_save,
        split_indices=split_indices,
        artifacts={
            "full_dataset_npz": full_dataset_path,
            "split_dataset_npz": split_dataset_paths if options.save_splits else {},
            "metadata_json": metadata_path,
        },
    )

    full_bundle = build_dataset_bundle(
        controls=sampling_info.samples,
        metrics=metrics_to_save,
        metadata=_metadata_for_partition(
            metadata,
            split_name="full",
            dataset_path=full_dataset_path,
            num_samples=options.num_samples,
        ),
    )
    save_canonical_dataset(full_dataset_path, full_bundle)

    persisted_split_paths: dict[str, Path] = {}
    if options.save_splits:
        for split_name, indices in split_indices.items():
            split_path = split_dataset_paths[split_name]
            split_bundle = build_dataset_bundle(
                controls=sampling_info.samples,
                metrics=metrics_to_save,
                indices=indices,
                metadata=_metadata_for_partition(
                    metadata,
                    split_name=split_name,
                    dataset_path=split_path,
                    num_samples=len(indices),
                ),
            )
            save_canonical_dataset(split_path, split_bundle)
            persisted_split_paths[split_name] = split_path

    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return CanonicalDatasetArtifacts(
        output_dir=output_dir,
        metadata_path=metadata_path,
        full_dataset_path=full_dataset_path,
        split_dataset_paths=persisted_split_paths,
        metadata=metadata,
    )


def parse_vector_argument(raw_value: str | None, *, name: str) -> np.ndarray | None:
    """Parse a comma-separated control vector argument."""

    if raw_value is None or raw_value.strip() == "":
        return None
    values = [float(item.strip()) for item in raw_value.split(",")]
    vector = np.asarray(values, dtype=float)
    if vector.shape != (model_config.N_PARAMS,):
        raise argparse.ArgumentTypeError(
            f"{name} must contain exactly {model_config.N_PARAMS} comma-separated values."
        )
    return vector


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for canonical dataset generation."""

    parser = argparse.ArgumentParser(
        description=(
            "Generate canonical QCRL datasets directly from the migrated "
            "single-qubit reference model."
        )
    )
    parser.add_argument("--num-samples", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--sampling-mode",
        choices=model_config.SAMPLING_MODES,
        default="local-gaussian",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--reference-params",
        type=Path,
        default=DEFAULT_REFERENCE_PARAMS_PATH,
        help="Optional path to the optimized reference control used for local sampling.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--target-area", type=float, default=float(model_config.TARGET_AREA))
    parser.add_argument("--alpha", type=float, default=float(model_config.ALPHA))
    parser.add_argument("--beta", type=float, default=float(model_config.BETA))
    parser.add_argument("--gamma", type=float, default=float(model_config.GAMMA))
    parser.add_argument(
        "--local-sigma",
        type=str,
        default=None,
        help="7 comma-separated values for Gaussian local sampling scales.",
    )
    parser.add_argument(
        "--local-delta",
        type=str,
        default=None,
        help="7 comma-separated values for local uniform half-ranges.",
    )
    parser.add_argument(
        "--lower-bounds",
        type=str,
        default=None,
        help="7 comma-separated lower bounds applied after sampling.",
    )
    parser.add_argument(
        "--upper-bounds",
        type=str,
        default=None,
        help="7 comma-separated upper bounds applied after sampling.",
    )
    parser.add_argument("--no-save-splits", action="store_true")
    parser.add_argument("--no-save-components", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def dataset_options_from_args(args: argparse.Namespace) -> DatasetGenerationOptions:
    """Convert parsed CLI arguments into DatasetGenerationOptions."""

    return DatasetGenerationOptions(
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        random_seed=args.seed,
        sampling_mode=args.sampling_mode,
        split_ratios=(args.train_ratio, args.val_ratio, args.test_ratio),
        output_dir=args.output_dir,
        reference_params_path=args.reference_params,
        save_splits=not args.no_save_splits,
        save_components=not args.no_save_components,
        target_area=args.target_area,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        local_sigma=parse_vector_argument(args.local_sigma, name="local_sigma"),
        local_uniform_delta=parse_vector_argument(args.local_delta, name="local_delta"),
        lower_bounds=parse_vector_argument(args.lower_bounds, name="lower_bounds"),
        upper_bounds=parse_vector_argument(args.upper_bounds, name="upper_bounds"),
        verbose=not args.quiet,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    options = dataset_options_from_args(args)
    artifacts = generate_canonical_dataset(options)

    if options.verbose:
        print("\nCanonical dataset generation completed.")
        print(f"Output directory: {artifacts.output_dir}")
        print(f"Full dataset: {artifacts.full_dataset_path}")
        if artifacts.split_dataset_paths:
            for split_name, split_path in artifacts.split_dataset_paths.items():
                print(f"{split_name} split: {split_path}")
        print(f"Metadata: {artifacts.metadata_path}")

    return 0
