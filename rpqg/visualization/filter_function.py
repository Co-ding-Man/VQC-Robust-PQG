"""
Filter function visualization.

This module provides functions for visualizing filter functions
and power spectral densities (PSD) in the frequency domain.
"""

from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


def plot_filter_function(
    ws: np.ndarray,
    FF: np.ndarray,
    w_ref: float = 1.0,
    title: str = "Filter Function",
    xlabel: str = r"$\omega / \omega_0$",
    ylabel: str = "Filter Function",
    log_scale: bool = True,
    figsize: Tuple[float, float] = (10, 5),
    color: str = "C0",
    linewidth: float = 2.0,
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot a single filter function.

    Parameters
    ----------
    ws : np.ndarray
        Frequency array (angular frequency)
    FF : np.ndarray
        Filter function values
    w_ref : float
        Reference frequency for normalization
    title : str
        Plot title
    xlabel, ylabel : str
        Axis labels
    log_scale : bool
        Use logarithmic y-axis
    figsize : Tuple[float, float]
        Figure size
    color : str
        Line color
    linewidth : float
        Line width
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

    ws_norm = ws / w_ref

    if log_scale:
        ax.semilogy(ws_norm, FF, color=color, linewidth=linewidth)
    else:
        ax.plot(ws_norm, FF, color=color, linewidth=linewidth)

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, ax


def plot_ff_comparison(
    ws: np.ndarray,
    FFs: Dict[str, np.ndarray],
    psd: Optional[np.ndarray] = None,
    w_ref: float = 1.0,
    title: str = "Filter Function Comparison",
    xlabel: str = r"$\omega / \omega_0$",
    ylabel: str = "Filter Function",
    figsize: Tuple[float, float] = (10, 6),
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Compare multiple filter functions and optionally show PSD.

    Parameters
    ----------
    ws : np.ndarray
        Frequency array
    FFs : Dict[str, np.ndarray]
        Dictionary mapping names to filter function arrays
    psd : np.ndarray, optional
        Power spectral density to overlay
    w_ref : float
        Reference frequency for normalization
    title : str
        Plot title
    xlabel, ylabel : str
        Axis labels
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

    ws_norm = ws / w_ref
    colors = plt.cm.tab10.colors
    linestyles = ["-", "--", "-.", ":"]

    for i, (name, FF) in enumerate(FFs.items()):
        ax.semilogy(
            ws_norm,
            FF,
            linestyle=linestyles[i % len(linestyles)],
            color=colors[i % len(colors)],
            linewidth=2,
            label=name,
            alpha=0.85,
        )

    if psd is not None:
        ax.semilogy(ws_norm, psd, "k--", linewidth=2, label=r"$S(\omega)$", alpha=0.7)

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


def plot_ff_with_psd(
    ws: np.ndarray,
    FF: np.ndarray,
    psd: np.ndarray,
    w_ref: float = 1.0,
    title: str = "Filter Function and PSD",
    figsize: Tuple[float, float] = (10, 6),
    ff_label: str = "Filter Function",
    psd_label: str = r"$S(\omega)$",
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot filter function with PSD overlay and highlight overlap region.

    Parameters
    ----------
    ws : np.ndarray
        Frequency array
    FF : np.ndarray
        Filter function values
    psd : np.ndarray
        Power spectral density values
    w_ref : float
        Reference frequency for normalization
    title : str
        Plot title
    figsize : Tuple[float, float]
        Figure size
    ff_label, psd_label : str
        Labels for FF and PSD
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

    ws_norm = ws / w_ref

    ax.semilogy(ws_norm, FF, "C0-", linewidth=2, label=ff_label)
    ax.semilogy(ws_norm, psd, "k--", linewidth=2, label=psd_label)

    # Highlight overlap (product FF * S)
    overlap = FF * psd
    ax.fill_between(ws_norm, 1e-20, overlap, alpha=0.3, color="C0", label="Overlap")

    ax.set_xlabel(r"$\omega / \omega_0$", fontsize=12)
    ax.set_ylabel("Magnitude", fontsize=12)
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


def plot_pulse_and_ff(
    ts: np.ndarray,
    pulse: np.ndarray,
    ws: np.ndarray,
    FF: np.ndarray,
    psd: Optional[np.ndarray] = None,
    w_ref: float = 1.0,
    pulse_title: str = "Pulse Waveform",
    ff_title: str = "Filter Function",
    figsize: Tuple[float, float] = (12, 5),
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Plot pulse waveform and its filter function side by side.

    Parameters
    ----------
    ts : np.ndarray
        Time array
    pulse : np.ndarray
        Pulse waveform
    ws : np.ndarray
        Frequency array
    FF : np.ndarray
        Filter function
    psd : np.ndarray, optional
        PSD to overlay
    w_ref : float
        Reference frequency
    pulse_title, ff_title : str
        Subplot titles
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
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Pulse waveform
    axes[0].plot(ts, pulse, "C0-", linewidth=2)
    axes[0].set_xlabel("Time (ns)", fontsize=12)
    axes[0].set_ylabel("Amplitude", fontsize=12)
    axes[0].set_title(pulse_title, fontsize=12, fontweight="bold")
    axes[0].set_xlim([ts.min(), ts.max()])
    axes[0].grid(True, alpha=0.3)

    # Filter function
    ws_norm = ws / w_ref
    axes[1].semilogy(ws_norm, FF, "C0-", linewidth=2, label="FF")
    if psd is not None:
        axes[1].semilogy(ws_norm, psd, "k--", linewidth=2, label=r"$S(\omega)$")
        axes[1].legend(loc="best")

    axes[1].set_xlabel(r"$\omega / \omega_0$", fontsize=12)
    axes[1].set_ylabel("Filter Function", fontsize=12)
    axes[1].set_title(ff_title, fontsize=12, fontweight="bold")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, axes


def plot_robust_infidelity_breakdown(
    ws: np.ndarray,
    FF: np.ndarray,
    psd: np.ndarray,
    w_ref: float = 1.0,
    Tf: float = 1.0,
    title: str = "Robust Infidelity Analysis",
    figsize: Tuple[float, float] = (10, 8),
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Create a comprehensive breakdown of robust infidelity contributions.

    Parameters
    ----------
    ws : np.ndarray
        Frequency array
    FF : np.ndarray
        Filter function
    psd : np.ndarray
        Power spectral density
    w_ref : float
        Reference frequency
    Tf : float
        Pulse duration for normalization
    title : str
        Figure title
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
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    ws_norm = ws / w_ref
    integrand = FF * psd

    # Calculate ARI (Averaged Robust Infidelity)
    from scipy import integrate

    ari = integrate.trapezoid(integrand, ws) / np.pi

    # 1. Filter Function
    axes[0, 0].semilogy(ws_norm, FF, "C0-", linewidth=2)
    axes[0, 0].set_xlabel(r"$\omega / \omega_0$")
    axes[0, 0].set_ylabel("Filter Function")
    axes[0, 0].set_title("Filter Function")
    axes[0, 0].grid(True, alpha=0.3)

    # 2. PSD
    axes[0, 1].semilogy(ws_norm, psd, "C1-", linewidth=2)
    axes[0, 1].set_xlabel(r"$\omega / \omega_0$")
    axes[0, 1].set_ylabel(r"$S(\omega)$")
    axes[0, 1].set_title("Noise PSD")
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Integrand (FF * S)
    axes[1, 0].semilogy(ws_norm, integrand, "C2-", linewidth=2)
    axes[1, 0].fill_between(ws_norm, 1e-20, integrand, alpha=0.3, color="C2")
    axes[1, 0].set_xlabel(r"$\omega / \omega_0$")
    axes[1, 0].set_ylabel(r"$F(\omega) \cdot S(\omega)$")
    axes[1, 0].set_title("Infidelity Integrand")
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Cumulative integral
    cumulative = integrate.cumulative_trapezoid(integrand, ws, initial=0) / np.pi
    axes[1, 1].plot(ws_norm, cumulative, "C3-", linewidth=2)
    axes[1, 1].axhline(y=ari, color="k", linestyle="--", label=f"ARI = {ari:.2e}")
    axes[1, 1].set_xlabel(r"$\omega / \omega_0$")
    axes[1, 1].set_ylabel("Cumulative Infidelity")
    axes[1, 1].set_title(f"Robust Infidelity (ARI = {ari:.2e})")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, axes
