"""
Run full validation workflow and save logs to file.

This script runs the complete validation pipeline including:
1. Pulse validation using Monte Carlo simulation
2. Filter function analysis

Usage:
    python -m examples.example1.run_validation

Output:
    - validation_log.txt: Complete execution log
    - fidelity_landscape_robust.npz: Robust pulse fidelity data
    - fidelity_landscape_baseline.npz: Baseline pulse fidelity data
    - figs/: Visualization figures
"""

import os
import sys
from datetime import datetime
from pathlib import Path

# Configure JAX before importing
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

# Setup output directory
OUTPUT_DIR = Path(__file__).parent
LOG_FILE = OUTPUT_DIR / "validation_log.txt"


# Setup logging to both file and console
class TeeStream:
    """Write to both file and stdout."""

    def __init__(self, file_path):
        self.file = open(file_path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, data):
        self.file.write(data)
        self.stdout.write(data)
        self.flush()

    def flush(self):
        self.file.flush()
        self.stdout.flush()

    def close(self):
        self.file.close()


def run_validation():
    """Run the full validation workflow."""
    import jax

    jax.config.update("jax_enable_x64", True)

    import jax.numpy as jnp
    import numpy as np

    from rpqg.noise import generate_noise_batch
    from rpqg.validation import (
        generate_fidelity_landscape,
        interpolate_params,
        save_landscape_results,
    )

    from . import config
    from .pulse import circ_pulse

    print("=" * 70)
    print("ROBUST PULSE VALIDATION")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # ==========================================================================
    # Configuration
    # ==========================================================================
    N_NOISE_SAMPLES = 100  # Number of Monte Carlo samples
    N_NOISE_STRENGTHS = 15  # Number of noise strength levels
    N_THETAS = 30  # Number of theta points
    MAX_NOISE_STRENGTH = 0.25  # Maximum noise multiplier

    print("\n[Configuration]")
    print(f"  Monte Carlo samples: {N_NOISE_SAMPLES}")
    print(f"  Noise strength levels: {N_NOISE_STRENGTHS}")
    print(f"  Theta points: {N_THETAS}")
    print(f"  Max noise strength: {MAX_NOISE_STRENGTH}")

    # ==========================================================================
    # Step 1: Load pulse family
    # ==========================================================================
    print("\n" + "=" * 70)
    print("[Step 1] Loading pulse family...")
    print("=" * 70)

    thetas_file = OUTPUT_DIR / "thetas.npy"
    cparams_file = OUTPUT_DIR / "cparams.npy"

    if not thetas_file.exists() or not cparams_file.exists():
        print("ERROR: Pulse family data not found!")
        print("Please run: python -m examples.example1.generate_pulse_family")
        return False

    thetas = np.load(thetas_file)
    cparams = np.load(cparams_file)

    print(
        f"  Loaded thetas: shape={thetas.shape}, range=[{thetas.min():.4f}, {thetas.max():.4f}]"
    )
    print(f"  Loaded cparams: shape={cparams.shape}")

    # Create interpolation function
    params_fn = interpolate_params(thetas, cparams, kind="linear")

    # Determine theta range for validation
    theta_min = max(thetas.min(), np.pi)
    theta_max = min(thetas.max(), 2 * np.pi)
    print(f"  Validation theta range: [{theta_min:.4f}, {theta_max:.4f}]")

    # ==========================================================================
    # Step 2: Generate noise samples
    # ==========================================================================
    print("\n" + "=" * 70)
    print("[Step 2] Generating noise samples...")
    print("=" * 70)

    noise_batch = generate_noise_batch(
        target_psd_func=config.noise_psd_normalized,
        freq_range=(config.omega_min, config.omega_max),
        fs=config.Nt / config.Tf,
        duration=config.Tf,
        num_samples=N_NOISE_SAMPLES,
        num_freqs=500,
        seed=42,
        normalize_rms=True,
    )

    # Take midpoint values to match Nt length
    noise_samples = (noise_batch[:, :-1] + noise_batch[:, 1:]) / 2
    noise_samples = jnp.asarray(noise_samples)

    print(f"  Generated noise: shape={noise_samples.shape}")
    print(f"  Noise std: {float(jnp.std(noise_samples)):.4f}")

    # Define noise strengths
    noise_strengths = jnp.linspace(0, MAX_NOISE_STRENGTH, N_NOISE_STRENGTHS)
    print(
        f"  Noise strengths: {N_NOISE_STRENGTHS} values from 0 to {MAX_NOISE_STRENGTH}"
    )

    # ==========================================================================
    # Step 3: Define helper functions
    # ==========================================================================

    def get_target_state(theta):
        """Get target state projector for Rx(theta)|0>."""
        psi = jnp.array([jnp.cos(theta / 2), -1j * jnp.sin(theta / 2)], dtype=complex)
        return jnp.outer(psi, jnp.conj(psi))

    def get_baseline_params(theta):
        """Get baseline (DC-only) pulse parameters."""
        a0 = theta * jnp.pi / (2 * config.Tf)
        return jnp.array([a0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    rho0 = jnp.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    dts = jnp.diff(config.ts)

    # ==========================================================================
    # Step 4: Validate robust pulses
    # ==========================================================================
    print("\n" + "=" * 70)
    print("[Step 3] Validating ROBUST pulses...")
    print("=" * 70)

    robust_results = generate_fidelity_landscape(
        pulse_fn=circ_pulse,
        params_fn=params_fn,
        target_fn=get_target_state,
        theta_range=(theta_min, theta_max),
        noise_strengths=noise_strengths,
        noise_samples=noise_samples,
        rho0=rho0,
        dts=dts,
        H0=config.H0,
        Hcs=config.Hcs,
        Vns=config.Vns,
        n_thetas=N_THETAS,
        verbose=True,
    )

    robust_results["method"] = "robust"

    # Save robust results
    save_landscape_results(robust_results, OUTPUT_DIR / "fidelity_landscape_robust.npz")
    print("  Saved to: fidelity_landscape_robust.npz")

    # Print statistics
    print("\n  Robust pulse statistics:")
    print(f"    Mean fidelity: {np.mean(robust_results['avg_fidelities']):.6f}")
    print(f"    Min fidelity:  {np.min(robust_results['avg_fidelities']):.6f}")
    print(f"    Max fidelity:  {np.max(robust_results['avg_fidelities']):.6f}")

    # ==========================================================================
    # Step 5: Validate baseline pulses
    # ==========================================================================
    print("\n" + "=" * 70)
    print("[Step 4] Validating BASELINE pulses...")
    print("=" * 70)

    baseline_results = generate_fidelity_landscape(
        pulse_fn=circ_pulse,
        params_fn=get_baseline_params,
        target_fn=get_target_state,
        theta_range=(theta_min, theta_max),
        noise_strengths=noise_strengths,
        noise_samples=noise_samples,
        rho0=rho0,
        dts=dts,
        H0=config.H0,
        Hcs=config.Hcs,
        Vns=config.Vns,
        n_thetas=N_THETAS,
        verbose=True,
    )

    baseline_results["method"] = "baseline"

    # Save baseline results
    save_landscape_results(
        baseline_results, OUTPUT_DIR / "fidelity_landscape_baseline.npz"
    )
    print("  Saved to: fidelity_landscape_baseline.npz")

    # Print statistics
    print("\n  Baseline pulse statistics:")
    print(f"    Mean fidelity: {np.mean(baseline_results['avg_fidelities']):.6f}")
    print(f"    Min fidelity:  {np.min(baseline_results['avg_fidelities']):.6f}")
    print(f"    Max fidelity:  {np.max(baseline_results['avg_fidelities']):.6f}")

    # ==========================================================================
    # Step 6: Summary comparison
    # ==========================================================================
    print("\n" + "=" * 70)
    print("[Step 5] COMPARISON SUMMARY")
    print("=" * 70)

    print(
        "\n{:<20} {:>15} {:>15} {:>12}".format(
            "Noise Level", "Robust (avg)", "Baseline (avg)", "Improvement"
        )
    )
    print("-" * 65)

    noise_indices = [0, len(noise_strengths) // 2, -1]
    labels = ["Zero noise", "Medium noise", "Max noise"]

    for noise_idx, label in zip(noise_indices, labels):
        noise_val = float(noise_strengths[noise_idx])
        robust_fid = np.mean(robust_results["avg_fidelities"][:, noise_idx])
        baseline_fid = np.mean(baseline_results["avg_fidelities"][:, noise_idx])

        robust_infid = 1 - robust_fid
        baseline_infid = 1 - baseline_fid

        if baseline_infid > 1e-10:
            improvement = (baseline_infid - robust_infid) / baseline_infid * 100
        else:
            improvement = 0

        print(
            f"{label:<20} {robust_fid:>15.6f} {baseline_fid:>15.6f} {improvement:>11.1f}%"
        )

    print("-" * 65)
    print(
        f"{'Overall':<20} {np.mean(robust_results['avg_fidelities']):>15.6f} "
        f"{np.mean(baseline_results['avg_fidelities']):>15.6f}"
    )

    # ==========================================================================
    # Done
    # ==========================================================================
    print("\n" + "=" * 70)
    print(f"Validation completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    print("\nOutput files:")
    print(f"  - {OUTPUT_DIR / 'fidelity_landscape_robust.npz'}")
    print(f"  - {OUTPUT_DIR / 'fidelity_landscape_baseline.npz'}")
    print(f"  - {LOG_FILE}")

    return True


def run_filter_function_analysis():
    """Run filter function analysis."""
    import jax

    jax.config.update("jax_enable_x64", True)

    import jax.numpy as jnp
    import numpy as np

    from rpqg.filter_function import calcu_robust_infide_Vns
    from rpqg.validation import interpolate_params

    from . import config
    from .pulse import circ_pulse

    print("\n" + "=" * 70)
    print("FILTER FUNCTION ANALYSIS")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Load pulse family
    thetas = np.load(OUTPUT_DIR / "thetas.npy")
    cparams = np.load(OUTPUT_DIR / "cparams.npy")
    params_fn = interpolate_params(thetas, cparams, kind="linear")

    def get_baseline_params(theta):
        a0 = theta * jnp.pi / (2 * config.Tf)
        return jnp.array([a0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Use reduced frequency grid for faster computation
    ws = config.ws_env[::5]  # Every 5th point
    print(f"  Frequency grid: {len(ws)} points")

    # Analyze at representative theta values
    theta_samples = [np.pi, 1.25 * np.pi, 1.5 * np.pi, 1.75 * np.pi, 2 * np.pi]

    print(
        "\n{:<15} {:>15} {:>15} {:>12}".format(
            "Theta/pi", "Robust ROI", "Baseline ROI", "Improvement"
        )
    )
    print("-" * 60)

    for theta in theta_samples:
        robust_params = params_fn(theta)
        baseline_params = get_baseline_params(theta)

        # Compute robust infidelity
        robust_ucs = circ_pulse(robust_params)
        baseline_ucs = circ_pulse(baseline_params)

        S_ws = jnp.array([config.noise_psd_normalized(ws)])

        _, robust_psd_loss = calcu_robust_infide_Vns(
            ucs_ts=robust_ucs,
            dim=config.DYNAMICS_CONFIG_ENV["dim"],
            P=config.DYNAMICS_CONFIG_ENV["P"],
            ts=config.ts,
            dts=jnp.diff(config.ts),
            ws=ws,
            H0=config.H0,
            Hcs=config.Hcs,
            Vns=config.Vns,
            S_Vns_ws=S_ws,
        )

        _, baseline_psd_loss = calcu_robust_infide_Vns(
            ucs_ts=baseline_ucs,
            dim=config.DYNAMICS_CONFIG_ENV["dim"],
            P=config.DYNAMICS_CONFIG_ENV["P"],
            ts=config.ts,
            dts=jnp.diff(config.ts),
            ws=ws,
            H0=config.H0,
            Hcs=config.Hcs,
            Vns=config.Vns,
            S_Vns_ws=S_ws,
        )

        robust_roi = float(robust_psd_loss[0])
        baseline_roi = float(baseline_psd_loss[0])

        if baseline_roi > 1e-15:
            improvement = (baseline_roi - robust_roi) / baseline_roi * 100
        else:
            improvement = 0

        print(
            f"{theta / np.pi:<15.2f} {robust_roi:>15.6e} {baseline_roi:>15.6e} {improvement:>11.1f}%"
        )

    print("-" * 60)
    print(
        f"\nFilter function analysis completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    return True


if __name__ == "__main__":
    # Setup logging
    tee = TeeStream(LOG_FILE)
    sys.stdout = tee
    sys.stderr = tee

    try:
        print(f"Log file: {LOG_FILE}")
        print(f"Python: {sys.executable}")
        print(f"Working directory: {os.getcwd()}")
        print()

        # Run validation
        success = run_validation()

        if success:
            # Run filter function analysis
            run_filter_function_analysis()

        print("\n[DONE] All tasks completed successfully!")

    except Exception as e:
        print(f"\n[ERROR] {type(e).__name__}: {e}")
        import traceback

        traceback.print_exc()

    finally:
        sys.stdout = tee.stdout
        sys.stderr = tee.stdout
        tee.close()
        print(f"\nLog saved to: {LOG_FILE}")
