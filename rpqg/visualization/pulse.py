"""
Pulse waveform visualization.

This module provides functions for visualizing control pulse waveforms
and comparing different pulse design methods.
"""

from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


def plot_pulse_waveform(
    ts: np.ndarray,
    pulse: np.ndarray,
    title: str = "Control Pulse Waveform",
    xlabel: str = "Time (ns)",
    ylabel: str = "Amplitude",
    figsize: Tuple[float, float] = (10, 4),
    color: str = "C0",
    linewidth: float = 2.0,
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot a single pulse waveform.

    Parameters
    ----------
    ts : np.ndarray
        Time array
    pulse : np.ndarray
        Pulse amplitude array
    title : str
        Plot title
    xlabel, ylabel : str
        Axis labels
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

    ax.plot(ts, pulse, color=color, linewidth=linewidth)

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim([ts.min(), ts.max()])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, ax


def plot_pulse_comparison(
    ts: np.ndarray,
    pulses: Dict[str, np.ndarray],
    title: str = "Pulse Waveform Comparison",
    xlabel: str = "Time (ns)",
    ylabel: str = "Amplitude",
    figsize: Tuple[float, float] = (12, 5),
    linestyles: Optional[Dict[str, str]] = None,
    colors: Optional[Dict[str, str]] = None,
    linewidth: float = 2.0,
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot multiple pulse waveforms for comparison.

    Parameters
    ----------
    ts : np.ndarray
        Time array
    pulses : Dict[str, np.ndarray]
        Dictionary mapping pulse names to waveform arrays
    title : str
        Plot title
    xlabel, ylabel : str
        Axis labels
    figsize : Tuple[float, float]
        Figure size
    linestyles : Dict[str, str], optional
        Dictionary of linestyles for each pulse
    colors : Dict[str, str], optional
        Dictionary of colors for each pulse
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

    default_colors = plt.cm.tab10.colors
    default_linestyles = ["-", "--", "-.", ":", "-", "--"]

    for i, (name, pulse) in enumerate(pulses.items()):
        color = (
            colors.get(name, default_colors[i % len(default_colors)])
            if colors
            else default_colors[i % len(default_colors)]
        )
        ls = (
            linestyles.get(name, default_linestyles[i % len(default_linestyles)])
            if linestyles
            else default_linestyles[i % len(default_linestyles)]
        )

        ax.plot(ts, pulse, linestyle=ls, color=color, linewidth=linewidth, label=name, alpha=0.85)

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim([ts.min(), ts.max()])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=11)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, ax


def plot_pulse_family(
    ts: np.ndarray,
    pulses: np.ndarray,
    angles: np.ndarray,
    title: str = "Pulse Family",
    xlabel: str = "Time (ns)",
    ylabel: str = "Amplitude",
    figsize: Tuple[float, float] = (12, 6),
    cmap: str = "viridis",
    n_curves: int = 20,
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot a family of pulses with color-coded angles.

    Parameters
    ----------
    ts : np.ndarray
        Time array
    pulses : np.ndarray
        Array of pulse waveforms, shape (n_angles, Nt)
    angles : np.ndarray
        Array of rotation angles
    title : str
        Plot title
    xlabel, ylabel : str
        Axis labels
    figsize : Tuple[float, float]
        Figure size
    cmap : str
        Colormap name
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

    n_angles = len(angles)
    colormap = plt.colormaps.get_cmap(cmap)
    norm = plt.Normalize(vmin=angles[0], vmax=angles[-1])

    # Select subset of curves
    if n_angles <= n_curves:
        indices = range(n_angles)
    else:
        indices = np.linspace(0, n_angles - 1, n_curves, dtype=int)

    for idx in indices:
        color = colormap(norm(angles[idx]))
        ax.plot(ts, pulses[idx], "-", linewidth=1.5, color=color, alpha=0.7)

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim([ts.min(), ts.max()])
    ax.grid(True, alpha=0.3)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label(r"Rotation Angle (rad)")

    # Set colorbar ticks as multiples of π
    angle_ticks = np.linspace(angles[0], angles[-1], 5)
    cbar.set_ticks(angle_ticks)
    cbar.set_ticklabels([f"{a / np.pi:.2f}π" for a in angle_ticks])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, ax


def plot_pulse_multi_panel(
    ts: np.ndarray,
    pulses: Dict[str, np.ndarray],
    figsize: Tuple[float, float] = (14, 10),
    ncols: int = 2,
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Plot multiple pulses in separate subplots.

    Parameters
    ----------
    ts : np.ndarray
        Time array
    pulses : Dict[str, np.ndarray]
        Dictionary mapping pulse names to waveform arrays
    figsize : Tuple[float, float]
        Figure size
    ncols : int
        Number of columns in subplot grid
    save_path : str, optional
        Path to save figure
    show : bool
        Whether to display the figure

    Returns
    -------
    Tuple[Figure, ndarray]
        Figure and array of axes
    """
    n_pulses = len(pulses)
    nrows = (n_pulses + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    if n_pulses == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes.reshape(1, -1)
    elif ncols == 1:
        axes = axes.reshape(-1, 1)

    colors = plt.cm.tab10.colors

    for i, (name, pulse) in enumerate(pulses.items()):
        row, col = divmod(i, ncols)
        ax = axes[row, col]

        ax.plot(ts, pulse, color=colors[i % len(colors)], linewidth=2.0)
        ax.set_xlabel("Time (ns)", fontsize=10)
        ax.set_ylabel("Amplitude", fontsize=10)
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlim([ts.min(), ts.max()])
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for i in range(n_pulses, nrows * ncols):
        row, col = divmod(i, ncols)
        axes[row, col].set_visible(False)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, axes


def plot_pulse_with_area(
    ts: np.ndarray,
    pulse: np.ndarray,
    Tf: float,
    title: str = "Pulse Waveform",
    figsize: Tuple[float, float] = (10, 5),
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot pulse waveform with integrated area annotation.

    Parameters
    ----------
    ts : np.ndarray
        Time array
    pulse : np.ndarray
        Pulse amplitude array
    Tf : float
        Total pulse duration
    title : str
        Plot title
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

    # Calculate pulse area using trapezoidal integration
    area = np.trapezoid(pulse, ts)

    ax.plot(ts, pulse, "C0-", linewidth=2.0)
    ax.fill_between(ts, 0, pulse, alpha=0.3)

    ax.set_xlabel("Time (ns)", fontsize=12)
    ax.set_ylabel("Amplitude", fontsize=12)
    ax.set_title(f"{title}\nPulse Area: {area:.4f} rad ({area / np.pi:.4f}π)", fontsize=12)
    ax.set_xlim([0, Tf])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, ax
