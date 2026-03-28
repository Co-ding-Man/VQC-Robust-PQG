"""
Visualization module for single-qubit robust pulse optimization.

This module provides static visualization utilities that are decoupled from
computation and data processing. It focuses on creating publication-quality
figures for pulse analysis and comparison.

Design Principles:
- Pure visualization: takes pre-computed data, produces figures
- No computation within visualization functions
- Supports both interactive and non-interactive backends
- Clean separation from monitoring/progress tracking

Usage
-----
>>> from examples.example1 import visualize
>>> # Static pulse visualization
>>> visualize.plot_pulse_waveform(ts, pulse, theta=jnp.pi)
>>> # Filter function comparison
>>> visualize.plot_filter_comparison(ws, ff_robust, ff_baseline, noise_psd)
>>> # Fidelity landscape
>>> visualize.plot_landscape_heatmap(results, save_path="fidelity.png")
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

# Import rpqg visualization utilities for consistency
try:
    from rpqg.monitoring import configure_windows_console, get_symbol

    configure_windows_console()
except ImportError:
    pass


# =============================================================================
# Style Configuration
# =============================================================================

# Color palette for consistent styling
COLORS = {
    "robust": "#1f77b4",  # Blue
    "baseline": "#ff7f0e",  # Orange
    "benchmark": "#ff7f0e",  # Alias
    "noise_psd": "#2ca02c",  # Green
    "highlight": "#d62728",  # Red
    "grid": "#cccccc",
}

# Default figure settings
FIG_DPI = 150
FIG_SIZE_SINGLE = (6, 4)
FIG_SIZE_DOUBLE = (10, 4)
FIG_SIZE_LANDSCAPE = (10, 6)

# Font sizes
FONT_SIZES = {
    "title": 12,
    "label": 11,
    "tick": 10,
    "legend": 9,
}


def set_style(style: str = "default"):
    """
    Set matplotlib style for consistent visualizations.

    Parameters
    ----------
    style : str
        Style name: 'default', 'publication', or 'presentation'
    """
    if style == "publication":
        plt.rcParams.update(
            {
                "font.family": "serif",
                "font.size": 10,
                "axes.labelsize": 11,
                "axes.titlesize": 12,
                "legend.fontsize": 9,
                "xtick.labelsize": 10,
                "ytick.labelsize": 10,
                "figure.dpi": 150,
                "savefig.dpi": 300,
            }
        )
    elif style == "presentation":
        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.size": 12,
                "axes.labelsize": 14,
                "axes.titlesize": 16,
                "legend.fontsize": 11,
                "xtick.labelsize": 12,
                "ytick.labelsize": 12,
                "figure.dpi": 100,
            }
        )
    else:  # default
        plt.rcdefaults()


# =============================================================================
# Pulse Visualization
# =============================================================================


def plot_pulse_waveform(
    ts: np.ndarray,
    pulse: np.ndarray,
    theta: Optional[float] = None,
    ax: Optional[plt.Axes] = None,
    color: str = COLORS["robust"],
    label: str = "Pulse",
    title: Optional[str] = None,
    show_area: bool = False,
    **kwargs,
) -> plt.Axes:
    """
    Plot a single pulse waveform.

    Parameters
    ----------
    ts : np.ndarray
        Time array, shape (Nt+1,).
    pulse : np.ndarray
        Pulse amplitude, shape (Nt+1,).
    theta : float, optional
        Rotation angle (for title).
    ax : plt.Axes, optional
        Axes to plot on. If None, creates new figure.
    color : str
        Line color.
    label : str
        Line label for legend.
    title : str, optional
        Plot title. If None, auto-generates based on theta.
    show_area : bool
        Whether to shade the area under the curve.
    **kwargs
        Additional arguments passed to ax.plot().

    Returns
    -------
    plt.Axes
        The axes with the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)

    line_kwargs = {"lw": 2, "color": color, "label": label}
    line_kwargs.update(kwargs)
    ax.plot(ts, pulse, **line_kwargs)

    if show_area:
        ax.fill_between(ts, 0, pulse, alpha=0.3, color=color)

    ax.set_xlabel("Time (ns)", fontsize=FONT_SIZES["label"])
    ax.set_ylabel(r"$\Omega(t)$", fontsize=FONT_SIZES["label"])
    ax.set_xlim([ts.min(), ts.max()])
    ax.grid(True, alpha=0.3, color=COLORS["grid"])

    if title is not None:
        ax.set_title(title, fontsize=FONT_SIZES["title"])
    elif theta is not None:
        theta_str = f"{theta:.3f}" if theta != np.pi else r"$\pi$"
        ax.set_title(f"Pulse Waveform ({get_symbol('theta', 'theta')} = {theta_str})")

    return ax


def plot_pulse_comparison(
    ts: np.ndarray,
    pulses: Dict[str, np.ndarray],
    ax: Optional[plt.Axes] = None,
    title: str = "Pulse Comparison",
    colors: Optional[Dict[str, str]] = None,
    **kwargs,
) -> plt.Axes:
    """
    Compare multiple pulse waveforms.

    Parameters
    ----------
    ts : np.ndarray
        Time array.
    pulses : Dict[str, np.ndarray]
        Dictionary mapping pulse names to waveforms.
    ax : plt.Axes, optional
        Axes to plot on.
    title : str
        Plot title.
    colors : Dict[str, str], optional
        Custom colors for each pulse.
    **kwargs
        Additional arguments passed to ax.plot().

    Returns
    -------
    plt.Axes
        The axes with the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)

    default_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    colors = colors or {}

    for i, (name, pulse) in enumerate(pulses.items()):
        color = colors.get(name, default_colors[i % len(default_colors)])
        ax.plot(ts, pulse, lw=2, color=color, label=name, **kwargs)

    ax.set_xlabel("Time (ns)", fontsize=FONT_SIZES["label"])
    ax.set_ylabel(r"$\Omega(t)$", fontsize=FONT_SIZES["label"])
    ax.set_xlim([ts.min(), ts.max()])
    ax.set_title(title, fontsize=FONT_SIZES["title"])
    ax.legend(loc="upper right", fontsize=FONT_SIZES["legend"])
    ax.grid(True, alpha=0.3, color=COLORS["grid"])

    return ax


# =============================================================================
# Filter Function Visualization
# =============================================================================


def plot_filter_function(
    ws: np.ndarray,
    ff: np.ndarray,
    w0: float = 1.0,
    ax: Optional[plt.Axes] = None,
    color: str = COLORS["robust"],
    label: str = "Filter Function",
    logscale: bool = True,
    normalize_freq: bool = True,
    **kwargs,
) -> plt.Axes:
    """
    Plot a filter function.

    Parameters
    ----------
    ws : np.ndarray
        Frequency array (rad/s).
    ff : np.ndarray
        Filter function values.
    w0 : float
        Base frequency for normalization.
    ax : plt.Axes, optional
        Axes to plot on.
    color : str
        Line color.
    label : str
        Line label.
    logscale : bool
        Whether to use log scale for y-axis.
    normalize_freq : bool
        Whether to normalize frequency by w0.
    **kwargs
        Additional arguments passed to ax.plot().

    Returns
    -------
    plt.Axes
        The axes with the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)

    x = ws / w0 if normalize_freq else ws
    xlabel = r"$\omega/\omega_0$" if normalize_freq else r"$\omega$ (rad/s)"

    if logscale:
        # Avoid log of zero
        x_plot = x[x > 0]
        ff_plot = ff[x > 0]
        ax.loglog(x_plot, ff_plot, lw=2, color=color, label=label, **kwargs)
    else:
        ax.plot(x, ff, lw=2, color=color, label=label, **kwargs)

    ax.set_xlabel(xlabel, fontsize=FONT_SIZES["label"])
    ax.set_ylabel("Filter Function", fontsize=FONT_SIZES["label"])
    ax.grid(True, alpha=0.3, color=COLORS["grid"])

    return ax


def plot_filter_comparison(
    ws: np.ndarray,
    ff_robust: np.ndarray,
    ff_baseline: np.ndarray,
    noise_psd: Optional[np.ndarray] = None,
    w0: float = 1.0,
    ax: Optional[plt.Axes] = None,
    title: str = "Filter Function Comparison",
    **kwargs,
) -> plt.Axes:
    """
    Compare filter functions of robust and baseline pulses.

    Parameters
    ----------
    ws : np.ndarray
        Frequency array.
    ff_robust : np.ndarray
        Robust pulse filter function.
    ff_baseline : np.ndarray
        Baseline pulse filter function.
    noise_psd : np.ndarray, optional
        Noise PSD to overlay.
    w0 : float
        Base frequency for normalization.
    ax : plt.Axes, optional
        Axes to plot on.
    title : str
        Plot title.
    **kwargs
        Additional arguments.

    Returns
    -------
    plt.Axes
        The axes with the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)

    x = ws / w0
    # Skip zero frequency for log scale
    mask = x > 0

    ax.loglog(x[mask], ff_robust[mask], lw=2, color=COLORS["robust"], label="Robust")
    ax.loglog(
        x[mask], ff_baseline[mask], lw=2, color=COLORS["baseline"], label="Baseline"
    )

    if noise_psd is not None:
        ax.plot(x[mask], noise_psd[mask], "k--", lw=1.5, label=r"$S(\omega)$")

    ax.set_xlabel(r"$\omega/\omega_0$", fontsize=FONT_SIZES["label"])
    ax.set_ylabel("Filter Function / PSD", fontsize=FONT_SIZES["label"])
    ax.set_title(title, fontsize=FONT_SIZES["title"])
    ax.legend(loc="lower left", fontsize=FONT_SIZES["legend"])
    ax.grid(True, alpha=0.3, color=COLORS["grid"])

    return ax


# =============================================================================
# Fidelity Landscape Visualization
# =============================================================================


def plot_landscape_heatmap(
    results: Dict,
    ax: Optional[plt.Axes] = None,
    title: str = "Fidelity Landscape",
    cmap: str = "viridis",
    show_infidelity: bool = False,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    **kwargs,
) -> Tuple[plt.Axes, plt.cm.ScalarMappable]:
    """
    Plot fidelity landscape as a heatmap.

    Parameters
    ----------
    results : Dict
        Results dictionary from generate_fidelity_landscape, containing:
        - 'target_angles': Array of theta values
        - 'noise_strengths': Array of noise strength values
        - 'avg_fidelities': 2D array of fidelities
    ax : plt.Axes, optional
        Axes to plot on.
    title : str
        Plot title.
    cmap : str
        Colormap name.
    show_infidelity : bool
        If True, show infidelity (1 - fidelity) instead.
    vmin, vmax : float, optional
        Color scale limits.
    **kwargs
        Additional arguments passed to pcolormesh.

    Returns
    -------
    ax : plt.Axes
        The axes with the plot.
    mappable : ScalarMappable
        The colormap mappable for colorbar.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=FIG_SIZE_LANDSCAPE)

    thetas = results["target_angles"]
    noise_strengths = results["noise_strengths"]

    if show_infidelity:
        data = results.get("avg_infidelities", 1 - results["avg_fidelities"])
        label = "Infidelity"
        if vmax is None:
            vmax = 0.1  # Typical infidelity range
    else:
        data = results["avg_fidelities"]
        label = "Fidelity"

    mesh = ax.pcolormesh(
        noise_strengths, thetas, data, cmap=cmap, vmin=vmin, vmax=vmax, **kwargs
    )

    ax.set_xlabel("Noise Strength", fontsize=FONT_SIZES["label"])
    ax.set_ylabel(r"$\theta$", fontsize=FONT_SIZES["label"])
    ax.set_title(title, fontsize=FONT_SIZES["title"])

    # Add colorbar
    cbar = plt.colorbar(mesh, ax=ax)
    cbar.set_label(label, fontsize=FONT_SIZES["label"])

    return ax, mesh


def plot_landscape_curves(
    results: Dict,
    theta_indices: Optional[List[int]] = None,
    ax: Optional[plt.Axes] = None,
    title: str = "Fidelity vs Noise Strength",
    **kwargs,
) -> plt.Axes:
    """
    Plot fidelity curves for selected rotation angles.

    Parameters
    ----------
    results : Dict
        Results dictionary from generate_fidelity_landscape.
    theta_indices : List[int], optional
        Indices of theta values to plot. If None, selects uniformly.
    ax : plt.Axes, optional
        Axes to plot on.
    title : str
        Plot title.
    **kwargs
        Additional arguments.

    Returns
    -------
    plt.Axes
        The axes with the plot.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)

    thetas = results["target_angles"]
    noise_strengths = results["noise_strengths"]
    fidelities = results["avg_fidelities"]

    if theta_indices is None:
        # Select 5 uniformly distributed indices
        n_curves = min(5, len(thetas))
        theta_indices = np.linspace(0, len(thetas) - 1, n_curves, dtype=int)

    colors = plt.cm.viridis(np.linspace(0, 1, len(theta_indices)))

    for i, (idx, color) in enumerate(zip(theta_indices, colors)):
        theta = thetas[idx]
        label = f"{get_symbol('theta', 'theta')}={theta:.2f}"
        ax.semilogy(
            noise_strengths, 1 - fidelities[idx], lw=2, color=color, label=label
        )

    ax.set_xlabel("Noise Strength", fontsize=FONT_SIZES["label"])
    ax.set_ylabel("Infidelity", fontsize=FONT_SIZES["label"])
    ax.set_title(title, fontsize=FONT_SIZES["title"])
    ax.legend(loc="lower right", fontsize=FONT_SIZES["legend"])
    ax.grid(True, alpha=0.3, color=COLORS["grid"])

    return ax


# =============================================================================
# Combined Visualization
# =============================================================================


def create_summary_figure(
    ts: np.ndarray,
    ws: np.ndarray,
    w0: float,
    pulse_robust: np.ndarray,
    pulse_baseline: np.ndarray,
    ff_robust: np.ndarray,
    ff_baseline: np.ndarray,
    noise_psd: np.ndarray,
    landscape_results: Optional[Dict] = None,
    theta: Optional[float] = None,
    save_path: Optional[str] = None,
    dpi: int = FIG_DPI,
) -> plt.Figure:
    """
    Create a comprehensive summary figure.

    Parameters
    ----------
    ts : np.ndarray
        Time array.
    ws : np.ndarray
        Frequency array.
    w0 : float
        Base frequency.
    pulse_robust, pulse_baseline : np.ndarray
        Pulse waveforms.
    ff_robust, ff_baseline : np.ndarray
        Filter functions.
    noise_psd : np.ndarray
        Noise PSD.
    landscape_results : Dict, optional
        Fidelity landscape results.
    theta : float, optional
        Current rotation angle.
    save_path : str, optional
        Path to save figure.
    dpi : int
        Figure DPI.

    Returns
    -------
    plt.Figure
        The figure object.
    """
    if landscape_results is not None:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    else:
        fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE_DOUBLE)
        axes = axes.reshape(1, -1)

    # Pulse comparison (top-left)
    pulses = {"Robust": pulse_robust, "Baseline": pulse_baseline}
    plot_pulse_comparison(ts, pulses, ax=axes.flat[0], title="Pulse Waveforms")

    # Filter function comparison (top-right)
    plot_filter_comparison(
        ws, ff_robust, ff_baseline, noise_psd, w0=w0, ax=axes.flat[1]
    )

    if landscape_results is not None:
        # Fidelity heatmap (bottom-left)
        plot_landscape_heatmap(
            landscape_results,
            ax=axes[1, 0],
            title="Robust Pulse Fidelity",
            show_infidelity=True,
        )

        # Fidelity curves (bottom-right)
        plot_landscape_curves(landscape_results, ax=axes[1, 1])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    return fig


# =============================================================================
# Utility Functions
# =============================================================================


def save_all_figures(output_dir: str = "figures", format: str = "png", dpi: int = 300):
    """
    Save all currently open figures.

    Parameters
    ----------
    output_dir : str
        Output directory.
    format : str
        File format (png, pdf, svg).
    dpi : int
        Resolution for raster formats.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for i, fig_num in enumerate(plt.get_fignums()):
        fig = plt.figure(fig_num)
        filename = output_path / f"figure_{i + 1}.{format}"
        fig.savefig(filename, dpi=dpi, bbox_inches="tight")
        print(f"Saved: {filename}")


def show_all():
    """Display all figures (convenience wrapper for plt.show())."""
    plt.show()


# =============================================================================
# Command-line Interface
# =============================================================================


def main():
    """Main entry point for command-line visualization."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Visualize robust pulse optimization results"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Directory containing pulse data (thetas.npy, cparams.npy)",
    )
    parser.add_argument(
        "--landscape",
        type=str,
        default=None,
        help="NPZ file containing fidelity landscape results",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for saving figure",
    )
    parser.add_argument(
        "--style",
        type=str,
        choices=["default", "publication", "presentation"],
        default="default",
        help="Visualization style",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Figure DPI",
    )
    args = parser.parse_args()

    set_style(args.style)

    # Load and visualize data
    data_dir = Path(args.data_dir) if args.data_dir else Path(__file__).parent

    if (data_dir / "thetas.npy").exists() and (data_dir / "cparams.npy").exists():
        from . import config
        from .pulse import circ_pulse

        thetas = np.load(data_dir / "thetas.npy")
        cparams = np.load(data_dir / "cparams.npy")

        # Plot for theta = pi
        idx = np.argmin(np.abs(thetas - np.pi))
        theta = thetas[idx]
        params = cparams[idx]

        pulse = circ_pulse(params)[0]

        fig, ax = plt.subplots(figsize=FIG_SIZE_SINGLE)
        plot_pulse_waveform(config.ts, pulse, theta=theta, ax=ax)

        if args.output:
            plt.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
            print(f"Saved to {args.output}")
        else:
            plt.show()
    else:
        print(f"No pulse data found in {data_dir}")
        print("Expected files: thetas.npy, cparams.npy")


if __name__ == "__main__":
    main()
