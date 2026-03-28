"""
Parameter evolution visualization.

This module provides functions for visualizing how pulse parameters
evolve as a function of rotation angle or other variables.
"""

from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

# Default parameter names for Fourier-basis pulses
DEFAULT_PARAM_NAMES = [
    r"$A_0$",  # Base amplitude
    r"$A_1$",  # Fourier coefficient 1
    r"$A_2$",  # Fourier coefficient 2
    r"$A_3$",  # Fourier coefficient 3
    r"$\phi_1$",  # Phase 1
    r"$\phi_2$",  # Phase 2
    r"$\phi_3$",  # Phase 3
]


def plot_params_vs_angle(
    thetas: np.ndarray,
    params: np.ndarray,
    param_names: Optional[List[str]] = None,
    title: str = "Parameters vs Rotation Angle",
    xlabel: str = r"$\theta / \pi$",
    ylabel: str = "Parameter Value",
    figsize: Tuple[float, float] = (12, 6),
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot all parameters as functions of rotation angle.

    Parameters
    ----------
    thetas : np.ndarray
        Array of rotation angles
    params : np.ndarray
        Parameter array, shape (n_angles, n_params)
    param_names : List[str], optional
        Names for each parameter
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

    n_params = params.shape[1]
    if param_names is None:
        param_names = (
            DEFAULT_PARAM_NAMES[:n_params]
            if n_params <= len(DEFAULT_PARAM_NAMES)
            else [f"Param {i}" for i in range(n_params)]
        )

    colors = plt.cm.tab10.colors

    for i in range(n_params):
        ax.plot(
            thetas / np.pi,
            params[:, i],
            "-",
            linewidth=2,
            label=param_names[i],
            color=colors[i % len(colors)],
        )

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim([thetas.min() / np.pi, thetas.max() / np.pi])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=10)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, ax


def plot_amplitude_phase_separate(
    thetas: np.ndarray,
    params: np.ndarray,
    n_amplitude: int = 4,
    param_names: Optional[List[str]] = None,
    figsize: Tuple[float, float] = (10, 10),
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Plot amplitude and phase parameters in separate subplots (vertical layout).

    Parameters
    ----------
    thetas : np.ndarray
        Array of rotation angles
    params : np.ndarray
        Parameter array, shape (n_angles, n_params)
    n_amplitude : int
        Number of amplitude parameters (first n_amplitude columns)
    param_names : List[str], optional
        Names for each parameter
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
    fig, axes = plt.subplots(2, 1, figsize=figsize)

    n_params = params.shape[1]
    if param_names is None:
        param_names = (
            DEFAULT_PARAM_NAMES[:n_params]
            if n_params <= len(DEFAULT_PARAM_NAMES)
            else [f"Param {i}" for i in range(n_params)]
        )

    # Amplitude parameters (top)
    for i in range(n_amplitude):
        axes[0].plot(
            thetas / np.pi,
            params[:, i],
            "-",
            linewidth=2,
            label=param_names[i],
        )

    axes[0].set_xlabel(r"$\theta / \pi$", fontsize=12)
    axes[0].set_ylabel("Amplitude Parameters", fontsize=12)
    axes[0].legend(loc="best", fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([thetas.min() / np.pi, thetas.max() / np.pi])

    # Phase parameters (bottom)
    for i in range(n_amplitude, n_params):
        axes[1].plot(
            thetas / np.pi,
            params[:, i],
            "-",
            linewidth=2,
            label=param_names[i],
        )

    axes[1].set_xlabel(r"$\theta / \pi$", fontsize=12)
    axes[1].set_ylabel("Phase Parameters (rad)", fontsize=12)
    axes[1].legend(loc="best", fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim([thetas.min() / np.pi, thetas.max() / np.pi])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, axes


def plot_amplitude_phase_dual_axis(
    thetas: np.ndarray,
    params: np.ndarray,
    n_amplitude: int = 4,
    param_names: Optional[List[str]] = None,
    figsize: Tuple[float, float] = (12, 6),
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, Tuple[plt.Axes, plt.Axes]]:
    """
    Plot amplitude and phase parameters with dual y-axes.

    Parameters
    ----------
    thetas : np.ndarray
        Array of rotation angles
    params : np.ndarray
        Parameter array, shape (n_angles, n_params)
    n_amplitude : int
        Number of amplitude parameters
    param_names : List[str], optional
        Names for each parameter
    figsize : Tuple[float, float]
        Figure size
    save_path : str, optional
        Path to save figure
    show : bool
        Whether to display the figure

    Returns
    -------
    Tuple[Figure, Tuple[Axes, Axes]]
        Figure and tuple of primary and secondary axes
    """
    fig, ax1 = plt.subplots(figsize=figsize)

    n_params = params.shape[1]
    if param_names is None:
        param_names = (
            DEFAULT_PARAM_NAMES[:n_params]
            if n_params <= len(DEFAULT_PARAM_NAMES)
            else [f"Param {i}" for i in range(n_params)]
        )

    # Colors for amplitude (blue tones) and phase (orange tones)
    amp_colors = ["#1f77b4", "#aec7e8", "#2ca02c", "#98df8a"]
    phase_colors = ["#ff7f0e", "#ffbb78", "#d62728"]

    # Amplitude parameters on primary axis
    for i in range(n_amplitude):
        ax1.plot(
            thetas / np.pi,
            params[:, i],
            "-",
            linewidth=2,
            label=param_names[i],
            color=amp_colors[i % len(amp_colors)],
        )

    ax1.set_xlabel(r"$\theta / \pi$", fontsize=12)
    ax1.set_ylabel("Amplitude Parameters", fontsize=12)
    ax1.set_xlim([thetas.min() / np.pi, thetas.max() / np.pi])
    ax1.grid(True, alpha=0.3)

    # Phase parameters on secondary axis
    ax2 = ax1.twinx()

    for i in range(n_amplitude, n_params):
        ax2.plot(
            thetas / np.pi,
            params[:, i],
            "--",
            linewidth=2,
            label=param_names[i],
            color=phase_colors[(i - n_amplitude) % len(phase_colors)],
        )

    ax2.set_ylabel("Phase Parameters (rad)", fontsize=12)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=n_params,
        fontsize=10,
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, (ax1, ax2)


def plot_single_param(
    thetas: np.ndarray,
    params: np.ndarray,
    param_index: int,
    param_name: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 5),
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot a single parameter vs rotation angle.

    Parameters
    ----------
    thetas : np.ndarray
        Array of rotation angles
    params : np.ndarray
        Parameter array
    param_index : int
        Index of parameter to plot
    param_name : str, optional
        Name for the parameter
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

    if param_name is None:
        param_name = (
            DEFAULT_PARAM_NAMES[param_index]
            if param_index < len(DEFAULT_PARAM_NAMES)
            else f"Param {param_index}"
        )

    ax.plot(thetas / np.pi, params[:, param_index], "C0-", linewidth=2)
    ax.scatter(thetas / np.pi, params[:, param_index], c="C0", s=30, alpha=0.6)

    ax.set_xlabel(r"$\theta / \pi$", fontsize=12)
    ax.set_ylabel(param_name, fontsize=12)
    ax.set_title(f"{param_name} vs Rotation Angle", fontsize=14, fontweight="bold")
    ax.set_xlim([thetas.min() / np.pi, thetas.max() / np.pi])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, ax


def plot_param_comparison(
    thetas_list: List[np.ndarray],
    params_list: List[np.ndarray],
    method_names: List[str],
    param_index: int = 0,
    param_name: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 6),
    save_path: Optional[str] = None,
    show: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Compare a specific parameter across different methods.

    Parameters
    ----------
    thetas_list : List[np.ndarray]
        List of theta arrays for each method
    params_list : List[np.ndarray]
        List of parameter arrays for each method
    method_names : List[str]
        Names of the methods
    param_index : int
        Index of parameter to compare
    param_name : str, optional
        Name for the parameter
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

    if param_name is None:
        param_name = (
            DEFAULT_PARAM_NAMES[param_index]
            if param_index < len(DEFAULT_PARAM_NAMES)
            else f"Param {param_index}"
        )

    colors = plt.cm.tab10.colors
    linestyles = ["-", "--", "-.", ":"]

    for i, (thetas, params, name) in enumerate(zip(thetas_list, params_list, method_names)):
        ax.plot(
            thetas / np.pi,
            params[:, param_index],
            linestyle=linestyles[i % len(linestyles)],
            color=colors[i % len(colors)],
            linewidth=2,
            label=name,
        )

    ax.set_xlabel(r"$\theta / \pi$", fontsize=12)
    ax.set_ylabel(param_name, fontsize=12)
    ax.set_title(f"{param_name} Comparison", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=11)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()

    return fig, ax
