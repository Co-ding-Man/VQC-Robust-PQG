"""
Analyze filter functions of robust pulses.

This script computes and visualizes filter functions to understand
how robust pulses suppress noise in the frequency domain:
1. Compute filter functions for robust and baseline pulses
2. Compare with noise PSD to show noise suppression
3. Analyze robust infidelity breakdown by frequency

Usage:
    python -m examples.example1.analyze_filter_function

Corresponds to: examples3/static_plot.py (filter function analysis)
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

# Enable 64-bit precision
jax.config.update("jax_enable_x64", True)

# Import from rpqg
from rpqg.filter_function import calcu_psd_Vns, calcu_robust_infide_Vns
from rpqg.validation import interpolate_params
from rpqg.visualization import (
    plot_ff_comparison,
)

# Import local modules
from . import config
from .pulse import circ_pulse


def load_pulse_family(data_dir: Path) -> dict:
    """Load pre-computed pulse family parameters."""
    thetas = np.load(data_dir / "thetas.npy")
    cparams = np.load(data_dir / "cparams.npy")
    return {"thetas": thetas, "cparams": cparams}


def get_baseline_params(theta: float) -> jnp.ndarray:
    """Get baseline (DC-only) pulse parameters."""
    a0 = theta * jnp.pi / (2 * config.Tf)
    return jnp.array([a0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


def compute_filter_function(params: jnp.ndarray, ws: jnp.ndarray) -> tuple:
    """
    Compute filter function for given pulse parameters.

    Parameters
    ----------
    params : jnp.ndarray
        Pulse parameters
    ws : jnp.ndarray
        Frequency grid

    Returns
    -------
    tuple
        (robust_infidelity, filter_function_values)
    """
    ucs_ts = circ_pulse(params)

    # Compute robust infidelity
    # calcu_robust_infide_Vns returns (UT, psd_loss) where:
    # - UT is the final unitary matrix
    # - psd_loss is the array of robust infidelities for each noise channel
    _, psd_loss = calcu_robust_infide_Vns(
        ucs_ts=ucs_ts,
        dim=config.DYNAMICS_CONFIG_ENV["dim"],
        P=config.DYNAMICS_CONFIG_ENV["P"],
        ts=config.ts,
        dts=jnp.diff(config.ts),
        ws=ws,
        H0=config.H0,
        Hcs=config.Hcs,
        Vns=config.Vns,
        S_Vns_ws=jnp.array([config.noise_psd_normalized(ws)]),
    )

    # Get filter function values
    # calcu_psd_Vns returns (UT, F_Vns_ws) where F_Vns_ws is shape (n_noise, n_freqs)
    _, F_ws = calcu_psd_Vns(
        ucs_ts=ucs_ts,
        dim=config.DYNAMICS_CONFIG_ENV["dim"],
        P=config.DYNAMICS_CONFIG_ENV["P"],
        ts=config.ts,
        dts=jnp.diff(config.ts),
        ws=ws,
        H0=config.H0,
        Hcs=config.Hcs,
        Vns=config.Vns,
    )

    # Return scalar infidelity (sum over noise channels) and filter function
    roi = float(jnp.sum(psd_loss))
    return roi, F_ws


def analyze_single_pulse(
    theta: float,
    robust_params: jnp.ndarray,
    baseline_params: jnp.ndarray,
    ws: jnp.ndarray,
    save_figs: bool = True,
    figs_dir: Path = None,
):
    """
    Analyze filter functions for a single rotation angle.

    Creates comprehensive visualization comparing robust vs baseline.
    """
    print(f"\nAnalyzing θ = {theta / np.pi:.2f}π...")

    # Compute filter functions
    robust_roi, robust_ff = compute_filter_function(robust_params, ws)
    baseline_roi, baseline_ff = compute_filter_function(baseline_params, ws)

    print(f"  Robust infidelity:   {robust_roi:.6e}")
    print(f"  Baseline infidelity: {baseline_roi:.6e}")
    print(f"  Improvement: {(baseline_roi - robust_roi) / baseline_roi * 100:.1f}%")

    # Get PSD values
    psd_ws = config.noise_psd_normalized(ws)
    ws_np = np.array(ws)

    # -------------------------------------------------------------------------
    # Figure 1: Filter Function Comparison with PSD
    # -------------------------------------------------------------------------
    fig, ax = plot_ff_comparison(
        ws_np,
        {
            "Robust": np.array(robust_ff[0]),
            "Baseline": np.array(baseline_ff[0]),
        },
        psd=np.array(psd_ws),
        title=rf"Filter Function Comparison ($\theta = {theta / np.pi:.2f}\pi$)",
        xlabel=r"Frequency $\omega$ (rad/ns)",
        ylabel=r"$|F(\omega)|^2$ / $S(\omega)$",
        log_y=True,
    )

    if save_figs and figs_dir:
        fig.savefig(
            figs_dir / f"ff_comparison_theta_{theta / np.pi:.2f}pi.png", dpi=150
        )
        print(f"  Saved: ff_comparison_theta_{theta / np.pi:.2f}pi.png")
    plt.show()

    # -------------------------------------------------------------------------
    # Figure 2: Pulse and Filter Function Side-by-Side
    # -------------------------------------------------------------------------
    robust_pulse = circ_pulse(robust_params)
    baseline_pulse = circ_pulse(baseline_params)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Robust pulse
    axes[0, 0].plot(config.ts, robust_pulse[0] / (2 * np.pi), "b-", linewidth=1.5)
    axes[0, 0].set_xlabel("Time (ns)")
    axes[0, 0].set_ylabel(r"$\Omega(t) / 2\pi$")
    axes[0, 0].set_title(f"Robust Pulse (ROI = {robust_roi:.2e})")
    axes[0, 0].set_xlim([0, config.Tf])
    axes[0, 0].grid(True, alpha=0.3)

    # Baseline pulse
    axes[0, 1].plot(config.ts, baseline_pulse[0] / (2 * np.pi), "r-", linewidth=1.5)
    axes[0, 1].set_xlabel("Time (ns)")
    axes[0, 1].set_ylabel(r"$\Omega(t) / 2\pi$")
    axes[0, 1].set_title(f"Baseline Pulse (ROI = {baseline_roi:.2e})")
    axes[0, 1].set_xlim([0, config.Tf])
    axes[0, 1].grid(True, alpha=0.3)

    # Filter functions
    axes[1, 0].semilogy(ws_np, robust_ff[0], "b-", label="Robust FF", linewidth=1.5)
    axes[1, 0].semilogy(
        ws_np, baseline_ff[0], "r--", label="Baseline FF", linewidth=1.5
    )
    axes[1, 0].set_xlabel(r"Frequency $\omega$ (rad/ns)")
    axes[1, 0].set_ylabel(r"$|F(\omega)|^2$")
    axes[1, 0].set_title("Filter Functions")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # FF × PSD (integrand of robust infidelity)
    integrand_robust = robust_ff[0] * psd_ws
    integrand_baseline = baseline_ff[0] * psd_ws

    axes[1, 1].semilogy(ws_np, integrand_robust, "b-", label="Robust", linewidth=1.5)
    axes[1, 1].semilogy(
        ws_np, integrand_baseline, "r--", label="Baseline", linewidth=1.5
    )
    axes[1, 1].fill_between(ws_np, 1e-20, integrand_robust, alpha=0.3, color="blue")
    axes[1, 1].fill_between(ws_np, 1e-20, integrand_baseline, alpha=0.2, color="red")
    axes[1, 1].set_xlabel(r"Frequency $\omega$ (rad/ns)")
    axes[1, 1].set_ylabel(r"$|F(\omega)|^2 \cdot S(\omega)$")
    axes[1, 1].set_title("Robust Infidelity Integrand")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_ylim([1e-15, axes[1, 1].get_ylim()[1]])

    plt.suptitle(rf"Analysis for $\theta = {theta / np.pi:.2f}\pi$", fontsize=14)
    plt.tight_layout()

    if save_figs and figs_dir:
        fig.savefig(
            figs_dir / f"pulse_ff_analysis_theta_{theta / np.pi:.2f}pi.png", dpi=150
        )
        print(f"  Saved: pulse_ff_analysis_theta_{theta / np.pi:.2f}pi.png")
    plt.show()

    return {
        "theta": theta,
        "robust_roi": robust_roi,
        "baseline_roi": baseline_roi,
        "robust_ff": robust_ff,
        "baseline_ff": baseline_ff,
    }


def analyze_ff_evolution(
    pulse_family: dict,
    ws: jnp.ndarray,
    n_samples: int = 10,
    save_figs: bool = True,
    figs_dir: Path = None,
):
    """
    Analyze how filter function evolves with rotation angle.

    Creates a plot showing FF evolution from π to 2π.
    """
    print("\nAnalyzing filter function evolution over θ...")

    thetas = pulse_family["thetas"]
    cparams = pulse_family["cparams"]
    params_fn = interpolate_params(thetas, cparams)

    # Sample θ values
    theta_samples = np.linspace(thetas.min(), thetas.max(), n_samples)
    ws_np = np.array(ws)

    # Compute filter functions
    ff_data = []
    roi_data = []

    for theta in theta_samples:
        params = params_fn(theta)
        roi, ff = compute_filter_function(params, ws)
        ff_data.append(np.array(ff[0]))
        roi_data.append(roi)
        print(f"  θ = {theta / np.pi:.2f}π: ROI = {roi:.2e}")

    ff_data = np.array(ff_data)
    roi_data = np.array(roi_data)

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Filter function heatmap
    im = axes[0].pcolormesh(
        ws_np,
        theta_samples / np.pi,
        np.log10(ff_data + 1e-20),
        shading="auto",
        cmap="viridis",
    )
    axes[0].set_xlabel(r"Frequency $\omega$ (rad/ns)")
    axes[0].set_ylabel(r"$\theta / \pi$")
    axes[0].set_title(r"Filter Function $\log_{10}|F(\omega)|^2$")
    plt.colorbar(im, ax=axes[0], label=r"$\log_{10}|F(\omega)|^2$")

    # Mark noise peaks
    for peak in config.LORENTZIAN_PARAMS:
        f0 = peak["f0"]
        if f0 < ws_np.max():
            axes[0].axvline(f0, color="red", linestyle="--", alpha=0.5, linewidth=1)

    # Right: Robust infidelity vs θ
    axes[1].semilogy(theta_samples / np.pi, roi_data, "b-o", linewidth=2, markersize=6)
    axes[1].set_xlabel(r"$\theta / \pi$")
    axes[1].set_ylabel("Robust Infidelity")
    axes[1].set_title("Robust Infidelity vs Rotation Angle")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_figs and figs_dir:
        fig.savefig(figs_dir / "ff_evolution.png", dpi=150)
        print("  Saved: ff_evolution.png")
    plt.show()

    return {"theta_samples": theta_samples, "ff_data": ff_data, "roi_data": roi_data}


def analyze_noise_suppression(
    theta: float,
    robust_params: jnp.ndarray,
    baseline_params: jnp.ndarray,
    ws: jnp.ndarray,
    save_figs: bool = True,
    figs_dir: Path = None,
):
    """
    Detailed analysis of noise suppression mechanism.

    Shows how robust pulse suppresses noise at specific frequency bands.
    """
    print(f"\nAnalyzing noise suppression at θ = {theta / np.pi:.2f}π...")

    # Compute filter functions
    _, robust_ff = compute_filter_function(robust_params, ws)
    _, baseline_ff = compute_filter_function(baseline_params, ws)

    ws_np = np.array(ws)
    psd_ws = np.array(config.noise_psd_normalized(ws))

    # Compute contribution per frequency
    robust_contrib = robust_ff[0] * psd_ws
    baseline_contrib = baseline_ff[0] * psd_ws

    # Create figure
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    # 1. Noise PSD
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.semilogy(ws_np, psd_ws, "g-", linewidth=2)
    ax1.set_xlabel(r"$\omega$ (rad/ns)")
    ax1.set_ylabel(r"$S(\omega)$")
    ax1.set_title("Noise Power Spectral Density")
    ax1.grid(True, alpha=0.3)
    # Mark peaks
    for i, peak in enumerate(config.LORENTZIAN_PARAMS):
        ax1.axvline(peak["f0"], color="red", linestyle="--", alpha=0.7)
        ax1.annotate(
            f"Peak {i + 1}",
            (peak["f0"], ax1.get_ylim()[1] * 0.5),
            fontsize=9,
            ha="center",
        )

    # 2. Filter functions
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.semilogy(ws_np, robust_ff[0], "b-", label="Robust", linewidth=2)
    ax2.semilogy(ws_np, baseline_ff[0], "r--", label="Baseline", linewidth=2)
    ax2.set_xlabel(r"$\omega$ (rad/ns)")
    ax2.set_ylabel(r"$|F(\omega)|^2$")
    ax2.set_title("Filter Functions")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Ratio of filter functions
    ax3 = fig.add_subplot(gs[0, 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = baseline_ff[0] / (robust_ff[0] + 1e-20)
        ratio = np.where(np.isfinite(ratio), ratio, 1)
    ax3.semilogy(ws_np, ratio, "purple", linewidth=2)
    ax3.axhline(1, color="gray", linestyle=":", alpha=0.7)
    ax3.set_xlabel(r"$\omega$ (rad/ns)")
    ax3.set_ylabel(r"$|F_{baseline}|^2 / |F_{robust}|^2$")
    ax3.set_title("Suppression Ratio")
    ax3.grid(True, alpha=0.3)

    # 4. Infidelity integrand
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.semilogy(ws_np, robust_contrib, "b-", label="Robust", linewidth=2)
    ax4.semilogy(ws_np, baseline_contrib, "r--", label="Baseline", linewidth=2)
    ax4.fill_between(ws_np, 1e-20, robust_contrib, alpha=0.3, color="blue")
    ax4.set_xlabel(r"$\omega$ (rad/ns)")
    ax4.set_ylabel(r"$|F(\omega)|^2 \cdot S(\omega)$")
    ax4.set_title("Infidelity Integrand")
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim([1e-15, None])

    # 5. Cumulative infidelity
    ax5 = fig.add_subplot(gs[1, 1])
    dw = np.diff(ws_np)
    dw = np.append(dw, dw[-1])  # Extend for same length

    robust_cumsum = np.cumsum(robust_contrib * dw) / (2 * np.pi)
    baseline_cumsum = np.cumsum(baseline_contrib * dw) / (2 * np.pi)

    ax5.plot(ws_np, robust_cumsum, "b-", label="Robust", linewidth=2)
    ax5.plot(ws_np, baseline_cumsum, "r--", label="Baseline", linewidth=2)
    ax5.set_xlabel(r"$\omega$ (rad/ns)")
    ax5.set_ylabel("Cumulative Infidelity")
    ax5.set_title("Cumulative Contribution to Infidelity")
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # Mark noise peaks
    for peak in config.LORENTZIAN_PARAMS:
        ax5.axvline(peak["f0"], color="green", linestyle=":", alpha=0.5)

    # 6. Frequency band analysis
    ax6 = fig.add_subplot(gs[1, 2])

    # Define frequency bands
    bands = [
        ("DC", 0, config.w_0),
        ("Low", config.w_0, 3 * config.w_0),
        ("Mid", 3 * config.w_0, 5 * config.w_0),
        ("High", 5 * config.w_0, 7 * config.w_0),
        ("VHigh", 7 * config.w_0, 10 * config.w_0),
    ]

    robust_band = []
    baseline_band = []
    band_names = []

    for name, w_low, w_high in bands:
        mask = (ws_np >= w_low) & (ws_np < w_high)
        if np.any(mask):
            robust_band.append(
                np.trapezoid(robust_contrib[mask], ws_np[mask]) / (2 * np.pi)
            )
            baseline_band.append(
                np.trapezoid(baseline_contrib[mask], ws_np[mask]) / (2 * np.pi)
            )
            band_names.append(name)

    x = np.arange(len(band_names))
    width = 0.35

    ax6.bar(
        x - width / 2, baseline_band, width, label="Baseline", color="red", alpha=0.7
    )
    ax6.bar(x + width / 2, robust_band, width, label="Robust", color="blue", alpha=0.7)
    ax6.set_xlabel("Frequency Band")
    ax6.set_ylabel("Infidelity Contribution")
    ax6.set_title("Infidelity by Frequency Band")
    ax6.set_xticks(x)
    ax6.set_xticklabels(band_names)
    ax6.legend()
    ax6.set_yscale("log")
    ax6.grid(True, alpha=0.3, axis="y")

    plt.suptitle(
        rf"Noise Suppression Analysis ($\theta = {theta / np.pi:.2f}\pi$)", fontsize=14
    )

    if save_figs and figs_dir:
        fig.savefig(
            figs_dir / f"noise_suppression_theta_{theta / np.pi:.2f}pi.png", dpi=150
        )
        print(f"  Saved: noise_suppression_theta_{theta / np.pi:.2f}pi.png")
    plt.show()


def main(save_figs: bool = True, show_plots: bool = True):
    """Main analysis workflow."""
    print("=" * 60)
    print("Filter Function Analysis for Robust Pulses")
    print("=" * 60)

    output_dir = Path(__file__).parent
    figs_dir = output_dir / "figs"
    figs_dir.mkdir(exist_ok=True)

    # -------------------------------------------------------------------------
    # Load pulse family
    # -------------------------------------------------------------------------
    print("\n[1] Loading pulse family...")
    try:
        pulse_family = load_pulse_family(output_dir)
    except FileNotFoundError:
        print("Pulse family not found. Please run generate_pulse_family.py first.")
        return

    params_fn = interpolate_params(pulse_family["thetas"], pulse_family["cparams"])

    # Use full frequency grid for visualization
    ws = config.ws_env

    # -------------------------------------------------------------------------
    # Analyze at representative θ values
    # -------------------------------------------------------------------------
    print("\n[2] Analyzing at representative θ values...")
    theta_samples = [np.pi, 1.5 * np.pi, 2 * np.pi]

    for theta in theta_samples:
        robust_params = params_fn(theta)
        baseline_params = get_baseline_params(theta)

        analyze_single_pulse(
            theta,
            robust_params,
            baseline_params,
            ws,
            save_figs=save_figs,
            figs_dir=figs_dir,
        )

    # -------------------------------------------------------------------------
    # Analyze filter function evolution
    # -------------------------------------------------------------------------
    print("\n[3] Analyzing filter function evolution...")
    analyze_ff_evolution(
        pulse_family, ws, n_samples=15, save_figs=save_figs, figs_dir=figs_dir
    )

    # -------------------------------------------------------------------------
    # Detailed noise suppression analysis
    # -------------------------------------------------------------------------
    print("\n[4] Detailed noise suppression analysis...")
    theta = 1.5 * np.pi  # Mid-range angle
    robust_params = params_fn(theta)
    baseline_params = get_baseline_params(theta)

    analyze_noise_suppression(
        theta,
        robust_params,
        baseline_params,
        ws,
        save_figs=save_figs,
        figs_dir=figs_dir,
    )

    print("\n[*] Filter function analysis complete!")
    print(f"  Figures saved to: {figs_dir}")


if __name__ == "__main__":
    main(save_figs=True, show_plots=True)
