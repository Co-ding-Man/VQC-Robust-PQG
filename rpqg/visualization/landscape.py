"""
Fidelity landscape visualization.

This module provides functions for visualizing fidelity landscapes
including heatmaps, contour plots, and fidelity curves.
"""

from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


def plot_fidelity_heatmap(
    target_angles: np.ndarray,
    noise_strengths: np.ndarray,
    fidelities: np.ndarray,
    title: str = "Fidelity Landscape",
    xlabel: str = "Noise Strength",
    ylabel: str = r"Target Angle ($\theta/\pi$)",
    cmap: str = "viridis",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    figsize: Tuple[float, float] = (10, 8),
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot fidelity as a heatmap over angles and noise strengths.

    Parameters
    ----------
    target_angles : np.ndarray
        Array of rotation angles
    noise_strengths : np.ndarray
        Array of noise strength values
    fidelities : np.ndarray
        2D array of fidelity values, shape (n_angles, n_noise)
    title : str
        Plot title
    xlabel, ylabel : str
        Axis labels
    cmap : str
        Colormap name
    vmin, vmax : float, optional
        Colorbar limits
    figsize : Tuple[float, float]
        Figure size
    save_path : str, optional
        Path to save figure
    show : bool
        Whether to display the figure

    Returns
    -------
    Tuple[Figure, Axes]
        Matplotlib figure and axes objects
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Create meshgrid for pcolormesh
    X, Y = np.meshgrid(noise_strengths, target_angles / np.pi)

    im = ax.pcolormesh(X, Y, fidelities, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Fidelity", fontsize=12)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, ax


def plot_infidelity_heatmap(
    target_angles: np.ndarray,
    noise_strengths: np.ndarray,
    infidelities: np.ndarray,
    title: str = "Infidelity Landscape (log scale)",
    xlabel: str = "Noise Strength",
    ylabel: str = r"Target Angle ($\theta/\pi$)",
    cmap: str = "hot",
    figsize: Tuple[float, float] = (10, 8),
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot infidelity as a heatmap with logarithmic colorscale.

    Parameters
    ----------
    target_angles : np.ndarray
        Array of rotation angles
    noise_strengths : np.ndarray
        Array of noise strength values
    infidelities : np.ndarray
        2D array of infidelity values
    title, xlabel, ylabel : str
        Plot labels
    cmap : str
        Colormap name
    figsize : Tuple[float, float]
        Figure size
    save_path : str, optional
        Path to save figure
    show : bool
        Whether to display the figure

    Returns
    -------
    Tuple[Figure, Axes]
        Matplotlib figure and axes objects
    """
    from matplotlib.colors import LogNorm

    fig, ax = plt.subplots(figsize=figsize)

    # Ensure positive values for log scale
    infidelities_safe = np.maximum(infidelities, 1e-10)

    X, Y = np.meshgrid(noise_strengths, target_angles / np.pi)

    im = ax.pcolormesh(
        X,
        Y,
        infidelities_safe,
        cmap=cmap,
        norm=LogNorm(vmin=infidelities_safe.min(), vmax=infidelities_safe.max()),
        shading="auto",
    )

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Infidelity", fontsize=12)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, ax


def plot_fidelity_curves(
    noise_strengths: np.ndarray,
    fidelities: np.ndarray,
    target_angles: np.ndarray,
    title: str = "Fidelity vs Noise Strength",
    xlabel: str = "Noise Strength",
    ylabel: str = "Average Fidelity",
    cmap: str = "viridis",
    show_envelope: bool = True,
    figsize: Tuple[float, float] = (12, 7),
    n_curves: int = 15,
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot fidelity curves for different angles with colormap.

    Parameters
    ----------
    noise_strengths : np.ndarray
        Array of noise strength values
    fidelities : np.ndarray
        2D array of fidelities, shape (n_angles, n_noise)
    target_angles : np.ndarray
        Array of rotation angles
    title, xlabel, ylabel : str
        Plot labels
    cmap : str
        Colormap name
    show_envelope : bool
        Whether to show min/max envelope
    figsize : Tuple[float, float]
        Figure size
    n_curves : int
        Number of curves to display
    save_path : str, optional
        Path to save figure
    show : bool
        Whether to display the figure

    Returns
    -------
    Tuple[Figure, Axes]
        Matplotlib figure and axes objects
    """
    fig, ax = plt.subplots(figsize=figsize)

    n_angles = len(target_angles)
    colormap = plt.colormaps.get_cmap(cmap)
    norm = plt.Normalize(vmin=target_angles[0], vmax=target_angles[-1])

    # Select subset of curves
    if n_angles <= n_curves:
        indices = range(n_angles)
    else:
        indices = np.linspace(0, n_angles - 1, n_curves, dtype=int)

    for idx in indices:
        color = colormap(norm(target_angles[idx]))
        ax.plot(
            noise_strengths,
            fidelities[idx, :],
            "-",
            linewidth=1.5,
            color=color,
            alpha=0.6,
        )

    # Envelope
    if show_envelope:
        max_fid = np.max(fidelities, axis=0)
        min_fid = np.min(fidelities, axis=0)
        ax.plot(noise_strengths, max_fid, "--", lw=2.5, color="darkgreen", label="Max")
        ax.plot(noise_strengths, min_fid, "--", lw=2.5, color="darkred", label="Min")
        ax.fill_between(noise_strengths, min_fid, max_fid, alpha=0.15, color="gray")

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label(r"Target Angle (rad)")

    # Set colorbar ticks as multiples of π
    angle_ticks = np.linspace(target_angles[0], target_angles[-1], 5)
    cbar.set_ticks(angle_ticks)
    cbar.set_ticklabels([f"{a / np.pi:.2f}π" for a in angle_ticks])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, ax


def plot_method_comparison(
    noise_strengths: np.ndarray,
    results: Dict[str, Dict],
    title: str = "Method Comparison",
    xlabel: str = "Noise Strength",
    ylabel: str = "Average Fidelity",
    figsize: Tuple[float, float] = (10, 6),
    show_std: bool = True,
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot fidelity comparison between different methods.

    Parameters
    ----------
    noise_strengths : np.ndarray
        Array of noise strength values
    results : Dict[str, Dict]
        Dictionary mapping method names to results with
        'avg_fidelities' and optionally 'std_fidelities'
    title, xlabel, ylabel : str
        Plot labels
    figsize : Tuple[float, float]
        Figure size
    show_std : bool
        Whether to show standard deviation as shaded region
    save_path : str, optional
        Path to save figure
    show : bool
        Whether to display the figure

    Returns
    -------
    Tuple[Figure, Axes]
        Matplotlib figure and axes objects
    """
    fig, ax = plt.subplots(figsize=figsize)

    colors = plt.cm.tab10.colors
    for i, (name, data) in enumerate(results.items()):
        if name == "noise_strengths":
            continue

        color = colors[i % len(colors)]
        fid = data["avg_fidelities"]

        ax.plot(noise_strengths, fid, "-", lw=2.5, label=name, color=color)

        if show_std and "std_fidelities" in data:
            std = data["std_fidelities"]
            ax.fill_between(
                noise_strengths,
                fid - std,
                fid + std,
                alpha=0.2,
                color=color,
            )

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=11)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, ax


def plot_landscape_summary(
    data: Dict,
    figsize: Tuple[float, float] = (16, 5),
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Create a comprehensive landscape summary with multiple subplots.

    Parameters
    ----------
    data : Dict
        Landscape data with keys: 'target_angles', 'noise_strengths',
        'avg_fidelities', 'avg_infidelities'
    figsize : Tuple[float, float]
        Figure size
    save_path : str, optional
        Path to save figure
    show : bool
        Whether to display the figure

    Returns
    -------
    Tuple[Figure, ndarray]
        Figure and array of axes
    """
    from matplotlib.colors import LogNorm

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    target_angles = data["target_angles"]
    noise_strengths = data["noise_strengths"]
    fidelities = data["avg_fidelities"]
    infidelities = data["avg_infidelities"]

    X, Y = np.meshgrid(noise_strengths, target_angles / np.pi)

    # 1. Fidelity heatmap
    im1 = axes[0].pcolormesh(X, Y, fidelities, cmap="viridis", shading="auto")
    axes[0].set_xlabel("Noise Strength")
    axes[0].set_ylabel(r"$\theta/\pi$")
    axes[0].set_title("Fidelity")
    plt.colorbar(im1, ax=axes[0])

    # 2. Infidelity heatmap (log scale)
    infidelities_safe = np.maximum(infidelities, 1e-10)
    im2 = axes[1].pcolormesh(
        X,
        Y,
        infidelities_safe,
        cmap="hot",
        norm=LogNorm(vmin=infidelities_safe.min(), vmax=infidelities_safe.max()),
        shading="auto",
    )
    axes[1].set_xlabel("Noise Strength")
    axes[1].set_ylabel(r"$\theta/\pi$")
    axes[1].set_title("Infidelity (log)")
    plt.colorbar(im2, ax=axes[1])

    # 3. Fidelity curves
    n_angles = len(target_angles)
    colormap = plt.cm.viridis
    norm = plt.Normalize(vmin=target_angles[0], vmax=target_angles[-1])

    n_curves = min(15, n_angles)
    indices = np.linspace(0, n_angles - 1, n_curves, dtype=int)

    for idx in indices:
        color = colormap(norm(target_angles[idx]))
        axes[2].plot(noise_strengths, fidelities[idx, :], "-", lw=1.5, color=color, alpha=0.6)

    axes[2].set_xlabel("Noise Strength")
    axes[2].set_ylabel("Fidelity")
    axes[2].set_title("Fidelity Curves")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, axes
