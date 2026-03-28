"""
Validate pulse family using Monte Carlo simulation.

This script validates the effectiveness of robust control pulses by:
1. Loading pre-computed pulse parameters
2. Generating noise samples from the noise PSD
3. Running Monte Carlo simulations of noisy evolution
4. Computing fidelity landscapes (θ vs noise strength)
5. Comparing robust pulses with baseline (DC-only) pulses
6. Visualizing results using rpqg.visualization module

Usage:
    python -m examples.example1.validate_pulses

Corresponds to: examples3/Rx_landscape_all.py
"""

import os
from pathlib import Path

# Configure JAX memory management
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

# Enable 64-bit precision for accuracy
jax.config.update("jax_enable_x64", True)

# Import from rpqg validation and visualization modules
from rpqg.noise import generate_noise_batch
from rpqg.validation import (
    generate_fidelity_landscape,
    generate_noise_sweep,
    interpolate_params,
    save_landscape_results,
)
from rpqg.visualization import (
    plot_fidelity_curves,
    plot_fidelity_heatmap,
    plot_infidelity_heatmap,
    plot_method_comparison,
    plot_params_vs_angle,
    plot_pulse_comparison,
    plot_pulse_family,
)

# Import local modules
from . import config
from .pulse import circ_pulse

# =============================================================================
# Helper Functions
# =============================================================================


def load_pulse_family(data_dir: Path) -> dict:
    """
    Load pre-computed pulse family parameters.

    Returns
    -------
    dict
        Dictionary with 'thetas' and 'cparams' arrays
    """
    thetas_file = data_dir / "thetas.npy"
    cparams_file = data_dir / "cparams.npy"

    if not thetas_file.exists() or not cparams_file.exists():
        raise FileNotFoundError(
            f"Pulse family data not found in {data_dir}.\n"
            "Please run 'python -m examples.example1.generate_pulse_family' first."
        )

    thetas = np.load(thetas_file)
    cparams = np.load(cparams_file)

    print(f"Loaded pulse family from {data_dir}")
    print(f"  - θ range: [{thetas[0]:.4f}, {thetas[-1]:.4f}] ({len(thetas)} points)")
    print(f"  - Parameters shape: {cparams.shape}")

    return {"thetas": thetas, "cparams": cparams}


def generate_noise_samples(n_samples: int = 500, seed: int = 42) -> jnp.ndarray:
    """
    Generate normalized noise samples from the configured PSD.

    Parameters
    ----------
    n_samples : int
        Number of noise realizations
    seed : int
        Random seed for reproducibility

    Returns
    -------
    jnp.ndarray
        Normalized noise samples, shape (n_samples, Nt)
        Note: Returns Nt points to match dts length for evolution
    """
    print(f"\nGenerating {n_samples} noise samples...")

    # Use rpqg.noise module to generate noise
    noise_batch = generate_noise_batch(
        target_psd_func=config.noise_psd_normalized,
        freq_range=(config.omega_min, config.omega_max),
        fs=config.Nt / config.Tf,  # Sampling frequency
        duration=config.Tf,
        num_samples=n_samples,
        num_freqs=500,
        seed=seed,
        normalize_rms=True,
    )

    # Take midpoint values to match Nt length (for evolution with dts)
    # noise_batch has shape (n_samples, Nt+1), we need (n_samples, Nt)
    noise_mid = (noise_batch[:, :-1] + noise_batch[:, 1:]) / 2

    print(f"  - Generated shape: {noise_batch.shape}")
    print(f"  - Output shape: {noise_mid.shape} (midpoint values for evolution)")
    print(f"  - Normalized std: {np.std(noise_mid):.4f}")

    return jnp.asarray(noise_mid)


def get_target_state(theta: float) -> jnp.ndarray:
    """
    Get target state projector for rotation angle θ.

    For Rx(θ)|0⟩ = cos(θ/2)|0⟩ - i·sin(θ/2)|1⟩

    Returns
    -------
    jnp.ndarray
        Target state projector |ψ⟩⟨ψ|
    """
    psi = jnp.array([jnp.cos(theta / 2), -1j * jnp.sin(theta / 2)], dtype=complex)
    return jnp.outer(psi, jnp.conj(psi))


def get_baseline_params(theta: float) -> jnp.ndarray:
    """
    Get baseline (DC-only) pulse parameters for target angle θ.

    The DC amplitude is set to achieve the target pulse area.
    """
    # a0 such that pulse area equals theta
    # For sin envelope: ∫sin(πt/T)dt = 2T/π, so a0 = θπ/(2T)
    a0 = theta * jnp.pi / (2 * config.Tf)
    return jnp.array([a0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


# =============================================================================
# Validation Functions
# =============================================================================


def validate_single_pulse(
    theta: float,
    params: jnp.ndarray,
    noise_samples: jnp.ndarray,
    noise_strengths: jnp.ndarray,
    verbose: bool = True,
) -> dict:
    """
    Validate a single pulse at various noise strengths.

    Parameters
    ----------
    theta : float
        Target rotation angle
    params : jnp.ndarray
        Pulse parameters
    noise_samples : jnp.ndarray
        Normalized noise samples
    noise_strengths : jnp.ndarray
        Array of noise strength multipliers

    Returns
    -------
    dict
        Validation results including fidelities and statistics
    """
    ucs_ts = circ_pulse(params)
    target = get_target_state(theta)
    rho0 = jnp.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)  # |0⟩⟨0|

    results = generate_noise_sweep(
        ucs_ts=ucs_ts,
        target=target,
        noise_strengths=noise_strengths,
        noise_samples=noise_samples,
        rho0=rho0,
        dts=jnp.diff(config.ts),
        H0=config.H0,
        Hcs=config.Hcs,
        Vns=config.Vns,
    )

    if verbose:
        print(
            f"  θ = {theta:.4f}: "
            f"F(σ=0) = {results['avg_fidelities'][0]:.6f}, "
            f"F(σ=max) = {results['avg_fidelities'][-1]:.6f}"
        )

    return results


def validate_pulse_family(
    pulse_family: dict,
    noise_samples: jnp.ndarray,
    noise_strengths: jnp.ndarray,
    n_thetas: int = 50,
    save_results_flag: bool = True,
    output_dir: Path = None,
) -> dict:
    """
    Validate entire pulse family across θ range and noise strengths.

    Generates fidelity landscape for robust pulses.
    """
    if output_dir is None:
        output_dir = Path(__file__).parent

    thetas = pulse_family["thetas"]
    cparams = pulse_family["cparams"]

    # Create interpolation function
    params_fn = interpolate_params(thetas, cparams, kind="linear")

    # Determine theta range
    theta_min = max(thetas.min(), np.pi)  # Start from π
    theta_max = min(thetas.max(), 2 * np.pi)  # End at 2π

    print("\nGenerating fidelity landscape for ROBUST pulses...")
    print(f"  θ range: [{theta_min:.4f}, {theta_max:.4f}]")
    print(
        f"  Noise strengths: {len(noise_strengths)} values, max = {noise_strengths.max():.3f}"
    )

    rho0 = jnp.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)

    results = generate_fidelity_landscape(
        pulse_fn=circ_pulse,
        params_fn=params_fn,
        target_fn=get_target_state,
        theta_range=(theta_min, theta_max),
        noise_strengths=noise_strengths,
        noise_samples=noise_samples,
        rho0=rho0,
        dts=jnp.diff(config.ts),
        H0=config.H0,
        Hcs=config.Hcs,
        Vns=config.Vns,
        n_thetas=n_thetas,
        verbose=True,
    )

    results["method"] = "robust"

    if save_results_flag:
        save_landscape_results(results, output_dir / "fidelity_landscape_robust.npz")
        print(f"  Saved to {output_dir / 'fidelity_landscape_robust.npz'}")

    return results


def validate_baseline(
    noise_samples: jnp.ndarray,
    noise_strengths: jnp.ndarray,
    theta_range: tuple = (np.pi, 2 * np.pi),
    n_thetas: int = 50,
    save_results_flag: bool = True,
    output_dir: Path = None,
) -> dict:
    """
    Validate baseline (DC-only) pulses for comparison.

    The baseline pulse has only the DC component, providing a reference
    for evaluating the improvement from robust optimization.
    """
    if output_dir is None:
        output_dir = Path(__file__).parent

    print("\nGenerating fidelity landscape for BASELINE pulses...")
    print(f"  θ range: [{theta_range[0]:.4f}, {theta_range[1]:.4f}]")

    rho0 = jnp.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)

    results = generate_fidelity_landscape(
        pulse_fn=circ_pulse,
        params_fn=get_baseline_params,
        target_fn=get_target_state,
        theta_range=theta_range,
        noise_strengths=noise_strengths,
        noise_samples=noise_samples,
        rho0=rho0,
        dts=jnp.diff(config.ts),
        H0=config.H0,
        Hcs=config.Hcs,
        Vns=config.Vns,
        n_thetas=n_thetas,
        verbose=True,
    )

    results["method"] = "baseline"

    if save_results_flag:
        save_landscape_results(results, output_dir / "fidelity_landscape_baseline.npz")
        print(f"  Saved to {output_dir / 'fidelity_landscape_baseline.npz'}")

    return results


# =============================================================================
# Visualization Functions
# =============================================================================


def visualize_comparison(
    robust_results: dict,
    baseline_results: dict,
    pulse_family: dict,
    output_dir: Path = None,
    save_figs: bool = True,
):
    """
    Create comprehensive visualization comparing robust and baseline pulses.
    """
    if output_dir is None:
        output_dir = Path(__file__).parent

    figs_dir = output_dir / "figs"
    figs_dir.mkdir(exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Fidelity Heatmaps (side-by-side)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Robust heatmap
    plot_fidelity_heatmap(
        robust_results["target_angles"],
        robust_results["noise_strengths"],
        robust_results["avg_fidelities"],
        ax=axes[0],
        title="Robust Pulse Fidelity",
        xlabel=r"Target Angle $\theta$",
        ylabel="Noise Strength",
        show_colorbar=True,
    )

    # Baseline heatmap
    plot_fidelity_heatmap(
        baseline_results["target_angles"],
        baseline_results["noise_strengths"],
        baseline_results["avg_fidelities"],
        ax=axes[1],
        title="Baseline Pulse Fidelity",
        xlabel=r"Target Angle $\theta$",
        ylabel="Noise Strength",
        show_colorbar=True,
    )

    plt.tight_layout()
    if save_figs:
        fig.savefig(figs_dir / "fidelity_heatmaps_comparison.png", dpi=150)
        print(f"  Saved: {figs_dir / 'fidelity_heatmaps_comparison.png'}")
    plt.show()

    # -------------------------------------------------------------------------
    # 2. Infidelity Heatmaps (log scale)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    plot_infidelity_heatmap(
        robust_results["target_angles"],
        robust_results["noise_strengths"],
        robust_results["avg_infidelities"],
        ax=axes[0],
        title="Robust Pulse Infidelity (log)",
        xlabel=r"Target Angle $\theta$",
        ylabel="Noise Strength",
        log_scale=True,
    )

    plot_infidelity_heatmap(
        baseline_results["target_angles"],
        baseline_results["noise_strengths"],
        baseline_results["avg_infidelities"],
        ax=axes[1],
        title="Baseline Pulse Infidelity (log)",
        xlabel=r"Target Angle $\theta$",
        ylabel="Noise Strength",
        log_scale=True,
    )

    plt.tight_layout()
    if save_figs:
        fig.savefig(figs_dir / "infidelity_heatmaps_comparison.png", dpi=150)
        print(f"  Saved: {figs_dir / 'infidelity_heatmaps_comparison.png'}")
    plt.show()

    # -------------------------------------------------------------------------
    # 3. Fidelity Curves at fixed noise strengths
    # -------------------------------------------------------------------------
    # Select a few representative noise strengths
    noise_indices = [
        0,
        len(robust_results["noise_strengths"]) // 4,
        len(robust_results["noise_strengths"]) // 2,
        -1,
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, noise_idx in enumerate(noise_indices):
        noise_val = robust_results["noise_strengths"][noise_idx]

        # Extract fidelity curves
        robust_curve = robust_results["avg_fidelities"][:, noise_idx]
        baseline_curve = baseline_results["avg_fidelities"][:, noise_idx]

        curves_data = {
            "Robust": robust_curve,
            "Baseline": baseline_curve,
        }

        plot_fidelity_curves(
            robust_results["target_angles"],
            curves_data,
            ax=axes[idx],
            title=f"Noise Strength = {noise_val:.3f}",
            xlabel=r"Target Angle $\theta$",
            ylabel="Average Fidelity",
        )

    plt.tight_layout()
    if save_figs:
        fig.savefig(figs_dir / "fidelity_curves_comparison.png", dpi=150)
        print(f"  Saved: {figs_dir / 'fidelity_curves_comparison.png'}")
    plt.show()

    # -------------------------------------------------------------------------
    # 4. Method Comparison (average over θ)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6))

    # Average fidelity over all θ values
    comparison_data = {
        "Robust": np.mean(robust_results["avg_fidelities"], axis=0),
        "Baseline": np.mean(baseline_results["avg_fidelities"], axis=0),
    }

    plot_method_comparison(
        robust_results["noise_strengths"],
        comparison_data,
        ax=ax,
        title="Robust vs Baseline: Average Fidelity",
        xlabel="Noise Strength",
        ylabel="Average Fidelity (mean over θ)",
    )

    plt.tight_layout()
    if save_figs:
        fig.savefig(figs_dir / "method_comparison.png", dpi=150)
        print(f"  Saved: {figs_dir / 'method_comparison.png'}")
    plt.show()

    # -------------------------------------------------------------------------
    # 5. Parameter Evolution
    # -------------------------------------------------------------------------
    fig, ax = plot_params_vs_angle(
        pulse_family["thetas"],
        pulse_family["cparams"],
        param_names=[
            r"$a_0$",
            r"$a_1$",
            r"$a_2$",
            r"$a_3$",
            r"$\phi_1$",
            r"$\phi_2$",
            r"$\phi_3$",
        ],
        title="Pulse Parameters vs Rotation Angle",
    )

    plt.tight_layout()
    if save_figs:
        fig.savefig(figs_dir / "params_vs_theta.png", dpi=150)
        print(f"  Saved: {figs_dir / 'params_vs_theta.png'}")
    plt.show()

    # -------------------------------------------------------------------------
    # 6. Pulse Waveform Comparison
    # -------------------------------------------------------------------------
    # Select representative θ values
    thetas_demo = [np.pi, 1.5 * np.pi, 2 * np.pi]
    params_fn = interpolate_params(pulse_family["thetas"], pulse_family["cparams"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for idx, theta in enumerate(thetas_demo):
        robust_params = params_fn(theta)
        baseline_params = get_baseline_params(theta)

        robust_pulse = circ_pulse(robust_params)[0]
        baseline_pulse = circ_pulse(baseline_params)[0]

        pulse_data = {
            "Robust": np.array(robust_pulse),
            "Baseline": np.array(baseline_pulse),
        }

        plot_pulse_comparison(
            np.array(config.ts),
            pulse_data,
            ax=axes[idx],
            title=rf"$\theta = {theta / np.pi:.2f}\pi$",
            xlabel="Time (ns)",
            ylabel=r"$\Omega(t)$",
        )

    plt.tight_layout()
    if save_figs:
        fig.savefig(figs_dir / "pulse_waveforms_comparison.png", dpi=150)
        print(f"  Saved: {figs_dir / 'pulse_waveforms_comparison.png'}")
    plt.show()

    # -------------------------------------------------------------------------
    # 7. Pulse Family Rainbow Plot
    # -------------------------------------------------------------------------
    # Sample pulses at different θ values
    n_sample = 20
    theta_samples = np.linspace(
        pulse_family["thetas"].min(), pulse_family["thetas"].max(), n_sample
    )

    pulses_list = []
    for theta in theta_samples:
        params = params_fn(theta)
        pulse = circ_pulse(params)[0]
        pulses_list.append(np.array(pulse))

    pulses_array = np.array(pulses_list)

    fig, ax = plot_pulse_family(
        np.array(config.ts),
        pulses_array,
        theta_samples,
        cmap="viridis",
        title="Pulse Family (π to 2π)",
        xlabel="Time (ns)",
        ylabel=r"$\Omega(t)$",
        colorbar_label=r"$\theta$",
    )

    plt.tight_layout()
    if save_figs:
        fig.savefig(figs_dir / "pulse_family_rainbow.png", dpi=150)
        print(f"  Saved: {figs_dir / 'pulse_family_rainbow.png'}")
    plt.show()

    print("\nAll visualizations completed!")


def print_summary(robust_results: dict, baseline_results: dict):
    """Print summary statistics comparing robust and baseline methods."""
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    # Average fidelity at different noise levels
    noise_levels = [0, len(robust_results["noise_strengths"]) // 2, -1]
    labels = ["Zero noise", "Medium noise", "Max noise"]

    print(
        "\n{:<15} {:>15} {:>15} {:>12}".format(
            "Noise Level", "Robust (avg)", "Baseline (avg)", "Improvement"
        )
    )
    print("-" * 60)

    for noise_idx, label in zip(noise_levels, labels):
        noise_val = robust_results["noise_strengths"][noise_idx]
        robust_fid = np.mean(robust_results["avg_fidelities"][:, noise_idx])
        baseline_fid = np.mean(baseline_results["avg_fidelities"][:, noise_idx])

        # Improvement in infidelity reduction
        robust_infid = 1 - robust_fid
        baseline_infid = 1 - baseline_fid
        if baseline_infid > 0:
            improvement = (baseline_infid - robust_infid) / baseline_infid * 100
        else:
            improvement = 0

        print(
            f"{label:<15} {robust_fid:>15.6f} {baseline_fid:>15.6f} {improvement:>11.1f}%"
        )

    # Overall statistics
    print("\n" + "-" * 60)
    print("Overall Statistics:")
    print(f"  Robust avg fidelity:   {np.mean(robust_results['avg_fidelities']):.6f}")
    print(f"  Baseline avg fidelity: {np.mean(baseline_results['avg_fidelities']):.6f}")
    print(f"  Robust min fidelity:   {np.min(robust_results['avg_fidelities']):.6f}")
    print(f"  Baseline min fidelity: {np.min(baseline_results['avg_fidelities']):.6f}")
    print("=" * 60)


# =============================================================================
# Main Execution
# =============================================================================


def main(
    n_noise_samples: int = 200,
    n_noise_strengths: int = 20,
    n_thetas: int = 50,
    max_noise_strength: float = 0.3,
    save_results: bool = True,
    show_plots: bool = True,
):
    """
    Main validation workflow.

    Parameters
    ----------
    n_noise_samples : int
        Number of Monte Carlo noise realizations
    n_noise_strengths : int
        Number of noise strength levels
    n_thetas : int
        Number of θ points for landscape
    max_noise_strength : float
        Maximum noise strength multiplier
    save_results : bool
        Whether to save results to files
    show_plots : bool
        Whether to display plots
    """
    print("=" * 60)
    print("Pulse Validation using rpqg.validation and rpqg.visualization")
    print("=" * 60)

    output_dir = Path(__file__).parent

    # -------------------------------------------------------------------------
    # Step 1: Load pulse family
    # -------------------------------------------------------------------------
    print("\n[Step 1] Loading pulse family...")
    try:
        pulse_family = load_pulse_family(output_dir)
    except FileNotFoundError as e:
        print(str(e))
        return

    # -------------------------------------------------------------------------
    # Step 2: Generate noise samples
    # -------------------------------------------------------------------------
    print("\n[Step 2] Generating noise samples...")
    noise_samples = generate_noise_samples(n_samples=n_noise_samples, seed=42)

    # Define noise strength sweep
    noise_strengths = jnp.linspace(0, max_noise_strength, n_noise_strengths)

    # -------------------------------------------------------------------------
    # Step 3: Validate robust pulses
    # -------------------------------------------------------------------------
    print("\n[Step 3] Validating robust pulses...")
    robust_results = validate_pulse_family(
        pulse_family=pulse_family,
        noise_samples=noise_samples,
        noise_strengths=noise_strengths,
        n_thetas=n_thetas,
        save_results_flag=save_results,
        output_dir=output_dir,
    )

    # -------------------------------------------------------------------------
    # Step 4: Validate baseline pulses
    # -------------------------------------------------------------------------
    print("\n[Step 4] Validating baseline pulses...")
    theta_range = (
        max(pulse_family["thetas"].min(), np.pi),
        min(pulse_family["thetas"].max(), 2 * np.pi),
    )
    baseline_results = validate_baseline(
        noise_samples=noise_samples,
        noise_strengths=noise_strengths,
        theta_range=theta_range,
        n_thetas=n_thetas,
        save_results_flag=save_results,
        output_dir=output_dir,
    )

    # -------------------------------------------------------------------------
    # Step 5: Print summary
    # -------------------------------------------------------------------------
    print_summary(robust_results, baseline_results)

    # -------------------------------------------------------------------------
    # Step 6: Visualize results
    # -------------------------------------------------------------------------
    if show_plots:
        print("\n[Step 6] Generating visualizations...")
        visualize_comparison(
            robust_results=robust_results,
            baseline_results=baseline_results,
            pulse_family=pulse_family,
            output_dir=output_dir,
            save_figs=save_results,
        )

    print("\n[*] Validation complete!")


if __name__ == "__main__":
    main(
        n_noise_samples=200,
        n_noise_strengths=20,
        n_thetas=50,
        max_noise_strength=0.3,
        save_results=True,
        show_plots=True,
    )
