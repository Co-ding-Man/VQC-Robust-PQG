"""
Interactive visualization for robust pulses.

This script provides interactive visualization with sliders to explore
the pulse family and compare with benchmark pulses.

Corresponds to: examples3/anime.py
"""

import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d

try:
    import matplotlib

    matplotlib.use("Qt5Agg")
except ImportError:
    pass

from matplotlib.widgets import Button, Slider

from rpqg.filter_function import calcu_psd_Vns

from . import config
from .pulse import circ_pulse


def load_pulse_family(data_dir: str = None):
    """
    Load pre-computed pulse family data.

    Parameters
    ----------
    data_dir : str, optional
        Directory containing thetas.npy and cparams.npy.
        If None, uses module directory.

    Returns
    -------
    tuple
        (thetas, cparams, interpolator)
    """
    if data_dir is None:
        data_dir = Path(__file__).parent

    data_dir = Path(data_dir)

    thetas = jnp.load(data_dir / "thetas.npy")
    cparams = jnp.load(data_dir / "cparams.npy")

    # Create interpolator for smooth parameter transitions
    interpolator = interp1d(thetas, cparams.T, kind="linear", fill_value="extrapolate")

    return thetas, cparams, interpolator


def create_filter_function_calculator():
    """Create JIT-compiled filter function calculator."""
    dynm = config.DYNAMICS_CONFIG_ENV
    return jax.jit(functools.partial(calcu_psd_Vns, **dynm))


def visualize_interactive(data_dir: str = None):
    """
    Launch interactive visualization with slider.

    Features:
    - Slider to control pulse area from π to 2π
    - Left plot: pulse waveform in time domain
    - Right plot: filter function and noise PSD in frequency domain
    - Reset button to return to initial state

    Parameters
    ----------
    data_dir : str, optional
        Directory containing pulse family data.
    """
    # Load data
    thetas, cparams, interp = load_pulse_family(data_dir)

    # Create filter function calculator
    calc_filter_fn = create_filter_function_calculator()

    # Helper functions
    def get_pulse(theta):
        """Get pulse waveform for given theta."""
        return circ_pulse(interp(theta))[0]

    def get_filter_function(theta):
        """Get filter function for given theta."""
        _, F_Vns_ws = calc_filter_fn(circ_pulse(interp(theta)))
        return F_Vns_ws[0]

    def get_benchmark_filter(theta):
        """Get filter function for benchmark (DC-only) pulse."""
        benchmark_params = jnp.array([theta * jnp.pi / (2 * config.Tf), 0, 0, 0, 0, 0, 0])
        _, F_Vns_ws = calc_filter_fn(circ_pulse(benchmark_params))
        return F_Vns_ws[0]

    # Initial state
    init_theta = np.pi

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Time domain plot
    (line_pulse,) = axes[0].plot(config.ts, get_pulse(init_theta), lw=2)
    axes[0].set_xlabel("Time (ns)", fontsize=11)
    axes[0].set_ylabel(r"$\Omega(t)$", fontsize=11)
    axes[0].set_xlim([0, config.Tf])
    axes[0].set_ylim([-0.4, 0.5])
    axes[0].set_title("Pulse Waveform")
    axes[0].grid(True, alpha=0.3)

    # Frequency domain plot
    ws_norm = config.ws_env / config.w_0
    (line_filter,) = axes[1].loglog(
        ws_norm, get_filter_function(init_theta), lw=2, label="Robust Pulse"
    )
    (line_benchmark,) = axes[1].loglog(
        ws_norm, get_benchmark_filter(init_theta), lw=2, label="Benchmark"
    )
    (line_psd,) = axes[1].plot(ws_norm, config.S_Vns_ws_env[0], "k--", lw=1.5, label=r"$S(\omega)$")

    axes[1].set_xlabel(r"$\omega/\omega_0$", fontsize=11)
    axes[1].set_ylabel("Filter Function / PSD", fontsize=11)
    axes[1].set_xlim([ws_norm[1], ws_norm[-1]])  # Skip zero frequency
    axes[1].set_ylim([1e-6, 1e3])
    axes[1].set_title("Filter Function & Noise PSD")
    axes[1].legend(loc="lower left", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # Adjust layout for slider
    fig.subplots_adjust(left=0.12, bottom=0.15)

    # Create slider
    ax_slider = fig.add_axes([0.12, 0.02, 0.65, 0.03])
    slider = Slider(
        ax=ax_slider,
        label=r"$\theta$",
        valmin=float(thetas.min()),
        valmax=float(thetas.max()),
        valinit=init_theta,
        valstep=0.01,
    )

    # Update function
    def update(val):
        theta = slider.val

        # Update pulse
        line_pulse.set_ydata(get_pulse(theta))

        # Update filter functions
        line_filter.set_ydata(get_filter_function(theta))
        line_benchmark.set_ydata(get_benchmark_filter(theta))

        # Update title
        axes[0].set_title(f"Pulse Waveform (θ = {theta:.3f})")

        fig.canvas.draw_idle()

    slider.on_changed(update)

    # Reset button
    ax_reset = fig.add_axes([0.85, 0.02, 0.1, 0.03])
    button = Button(ax_reset, "Reset", hovercolor="0.95")
    button.on_clicked(lambda event: slider.reset())

    plt.show()


def visualize_comparison(data_dir: str = None, save_animation: bool = False):
    """
    Launch comparison visualization showing robust vs benchmark pulses.

    Features:
    - Side-by-side comparison of optimized and benchmark pulses
    - Real-time calculation of Average Robust Infidelity (ARI)
    - Animation capability

    Parameters
    ----------
    data_dir : str, optional
        Directory containing pulse family data.
    save_animation : bool
        Whether to save animation as GIF.
    """
    from jax.scipy.integrate import trapezoid as jax_trapz
    from matplotlib.animation import FuncAnimation

    # Load data
    thetas, cparams, interp = load_pulse_family(data_dir)

    # Create filter function calculator
    calc_filter_fn = create_filter_function_calculator()

    # Noise PSD
    S_Vn_ws = config.S_Vns_ws_env[0]

    # Helper functions
    def get_pulse(theta):
        return circ_pulse(interp(theta))[0]

    def get_benchmark_pulse(theta):
        benchmark_params = jnp.array([theta * jnp.pi / (2 * config.Tf), 0, 0, 0, 0, 0, 0])
        return circ_pulse(benchmark_params)[0]

    def get_filter(theta):
        _, F_Vns_ws = calc_filter_fn(circ_pulse(interp(theta)))
        return F_Vns_ws[0]

    def get_benchmark_filter(theta):
        benchmark_params = jnp.array([theta * jnp.pi / (2 * config.Tf), 0, 0, 0, 0, 0, 0])
        _, F_Vns_ws = calc_filter_fn(circ_pulse(benchmark_params))
        return F_Vns_ws[0]

    def compute_ari(filter_fn):
        """Compute Average Robust Infidelity."""
        return float(jnp.real(jax_trapz(filter_fn * S_Vn_ws, config.ws_env)) / jnp.pi)

    # Initial state
    init_theta = np.pi

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Time domain
    (line_robust,) = axes[0].plot(config.ts, get_pulse(init_theta), lw=2, label="Robust")
    (line_bench,) = axes[0].plot(
        config.ts, get_benchmark_pulse(init_theta), lw=2, label="Benchmark"
    )
    axes[0].set_xlabel("Time (ns)", fontsize=11)
    axes[0].set_ylabel(r"$\Omega(t)$", fontsize=11)
    axes[0].set_xlim([0, config.Tf])
    axes[0].set_title("Pulse Waveforms")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    # Frequency domain
    ws_norm = config.ws_env / config.w_0
    FF_robust = get_filter(init_theta)
    FF_bench = get_benchmark_filter(init_theta)

    (line_ff_robust,) = axes[1].semilogy(ws_norm, FF_robust, lw=2, label="Robust FF")
    (line_ff_bench,) = axes[1].semilogy(ws_norm, FF_bench, lw=2, label="Benchmark FF")
    (line_psd,) = axes[1].plot(ws_norm, S_Vn_ws, "k--", lw=1.5, label=r"$S(\omega)$")

    ari_robust = compute_ari(FF_robust)
    ari_bench = compute_ari(FF_bench)
    axes[1].set_title(f"ARI: Robust={ari_robust:.3e}, Bench={ari_bench:.3e}")
    axes[1].set_xlabel(r"$\omega/\omega_0$", fontsize=11)
    axes[1].legend(loc="lower left", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    fig.subplots_adjust(left=0.12, bottom=0.15)

    # Slider
    ax_slider = fig.add_axes([0.12, 0.02, 0.65, 0.03])
    slider = Slider(
        ax=ax_slider,
        label=r"$\theta$",
        valmin=float(thetas.min()),
        valmax=float(thetas.max()),
        valinit=init_theta,
        valstep=0.01,
    )

    def update(val):
        theta = slider.val

        # Update pulses
        line_robust.set_ydata(get_pulse(theta))
        line_bench.set_ydata(get_benchmark_pulse(theta))

        # Update filter functions
        FF_r = get_filter(theta)
        FF_b = get_benchmark_filter(theta)
        line_ff_robust.set_ydata(FF_r)
        line_ff_bench.set_ydata(FF_b)

        # Update ARI
        ari_r = compute_ari(FF_r)
        ari_b = compute_ari(FF_b)
        axes[1].set_title(f"ARI: Robust={ari_r:.3e}, Bench={ari_b:.3e}")

        fig.canvas.draw_idle()

    slider.on_changed(update)

    # Reset button
    ax_reset = fig.add_axes([0.85, 0.02, 0.1, 0.03])
    button = Button(ax_reset, "Reset", hovercolor="0.95")
    button.on_clicked(lambda event: slider.reset())

    # Animation
    if save_animation:
        theta_frames = np.linspace(float(thetas.min()), float(thetas.max()), 200)

        def update_frame(frame):
            theta = theta_frames[frame]
            slider.set_val(theta)
            return line_robust, line_bench, line_ff_robust, line_ff_bench

        ani = FuncAnimation(
            fig,
            update_frame,
            frames=len(theta_frames),
            interval=50,
            blit=False,
        )
        output_path = Path(__file__).parent / "animation.gif"
        ani.save(output_path, writer="pillow", fps=25)
        print(f"Animation saved to {output_path}")

    plt.show()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Visualize robust pulses")
    parser.add_argument("--comparison", action="store_true", help="Show comparison visualization")
    parser.add_argument("--animate", action="store_true", help="Save animation as GIF")
    args = parser.parse_args()

    if args.comparison:
        visualize_comparison(save_animation=args.animate)
    else:
        visualize_interactive()
