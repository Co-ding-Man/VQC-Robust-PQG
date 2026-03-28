"""
Initial optimization for robust pulse parameters.

This script finds optimal pulse parameters that minimize the average robust
infidelity while satisfying smoothness and amplitude constraints.

Corresponds to: examples3/Rx_init_sols.py
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
from tqdm import trange

from rpqg.filter_function import calcu_robust_infide_Vns
from rpqg.optimization import amplitude_penalty, smoothness_penalty

from . import config
from .pulse import circ_pulse


def create_loss_function(
    pulse_fn,
    dynm_config: dict,
    S_Vns_ws: jnp.ndarray,
    target_area: float = jnp.pi,
    alpha: float = config.ALPHA,
    beta: float = config.BETA,
    gamma: float = config.GAMMA,
):
    """
    Create the total loss function for robust pulse optimization.

    The loss function combines:
    1. Pulse area constraint: (A - A_target)²
    2. Smoothness penalty: Σ(du/dt)² + boundary terms
    3. Amplitude penalty: max(u²)
    4. Robust infidelity: ∫ F(ω) S(ω) dω

    Parameters
    ----------
    pulse_fn : callable
        Function that generates pulse waveform from parameters.
    dynm_config : dict
        Dynamics configuration dictionary.
    S_Vns_ws : jnp.ndarray
        Noise PSD values at frequency points.
    target_area : float
        Target pulse area.
    alpha : float
        Smoothness penalty weight.
    beta : float
        Amplitude penalty weight.
    gamma : float
        Robustness weight.

    Returns
    -------
    callable
        Loss function with signature: loss_fn(params) -> (loss, aux)
    """

    def loss_fn(params):
        # Generate pulse
        ucs_ts = pulse_fn(params)

        # Get time and frequency steps
        ts = dynm_config["ts"]
        dts = jnp.diff(ts)

        # Compute robust infidelity via filter function
        _, psd_loss = calcu_robust_infide_Vns(
            ucs_ts=ucs_ts,
            dim=dynm_config["dim"],
            P=dynm_config["P"],
            ts=ts,
            dts=dts,
            ws=dynm_config["ws"],
            H0=dynm_config["H0"],
            Hcs=dynm_config["Hcs"],
            Vns=dynm_config["Vns"],
            S_Vns_ws=S_Vns_ws,
        )

        # Compute pulse area
        pulse_area = jnp.sum(0.5 * (ucs_ts[:, :-1] + ucs_ts[:, 1:]) * dts[None, :])

        # Compute penalties
        smooth_loss = smoothness_penalty(ucs_ts, dts)
        amp_loss = amplitude_penalty(ucs_ts)

        # Robustness weights (one per noise source)
        gammas = jnp.ones(len(dynm_config["Vns"])) * gamma

        # Total loss
        total_loss = (
            (pulse_area - target_area) ** 2
            + alpha * smooth_loss
            + beta * amp_loss
            + gammas @ psd_loss
        )

        # Auxiliary outputs for monitoring
        aux = {
            "pulse_area": pulse_area,
            "psd_loss": psd_loss,
            "smooth_loss": smooth_loss,
            "amp_loss": amp_loss,
        }

        return total_loss, aux

    return loss_fn


def optimize_pulse(
    initial_params: jnp.ndarray = None,
    iterations: int = 1500,
    lr_init: float = config.LR_INIT,
    lr_decay: float = config.LR_DECAY,
    lr_transition: int = config.LR_TRANSITION,
    target_area: float = config.TARGET_AREA,
    verbose: bool = True,
    show_plots: bool = True,
):
    """
    Run optimization to find robust pulse parameters.

    Parameters
    ----------
    initial_params : jnp.ndarray, optional
        Initial parameter values. If None, uses config.PARAMS_INIT.
    iterations : int
        Number of optimization iterations.
    lr_init : float
        Initial learning rate.
    lr_decay : float
        Learning rate decay factor.
    lr_transition : int
        Transition steps for decay.
    target_area : float
        Target pulse area.
    verbose : bool
        Whether to show progress bar.
    show_plots : bool
        Whether to display plots.

    Returns
    -------
    dict
        Dictionary containing:
        - params: Optimized parameters
        - losses: Loss history
        - pulse_areas: Pulse area history
        - psd_losses: Robust infidelity history
    """
    # Initialize parameters
    if initial_params is None:
        initial_params = config.PARAMS_INIT

    params = initial_params.copy()

    # Create loss function
    loss_fn = create_loss_function(
        pulse_fn=circ_pulse,
        dynm_config=config.DYNAMICS_CONFIG_ROI,
        S_Vns_ws=config.S_Vns_ws_roi,
        target_area=target_area,
    )

    # JIT compile loss and gradient
    loss_grad_fn = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))

    # Setup optimizer
    lr_schedule = optax.exponential_decay(lr_init, 1, lr_decay, lr_transition)
    optimizer = optax.adam(learning_rate=lr_schedule)
    opt_state = optimizer.init(params)

    # History tracking
    losses = []
    pulse_areas = []
    psd_losses = []

    # Progress bar
    pbar = trange(iterations, desc="Optimizing", disable=not verbose)

    for _ in pbar:
        # Compute loss and gradient
        (loss, aux), grad = loss_grad_fn(params)

        # Update parameters
        updates, opt_state = optimizer.update(grad, opt_state, params)
        params = optax.apply_updates(params, updates)

        # Record history
        losses.append(float(loss))
        pulse_areas.append(float(aux["pulse_area"]))
        psd_losses.append(float(aux["psd_loss"][0]))

        # Update progress bar
        pbar.set_postfix(
            {
                "loss": f"{loss:.3e}",
                "area": f"{aux['pulse_area']:.3f}",
                "ARI": f"{aux['psd_loss'][0]:.4e}",
            }
        )

    results = {
        "params": params,
        "losses": np.array(losses),
        "pulse_areas": np.array(pulse_areas),
        "psd_losses": np.array(psd_losses),
    }

    if show_plots:
        _plot_optimization_results(results)

    return results


def _plot_optimization_results(results: dict):
    """Plot optimization convergence and final pulse."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Loss convergence
    axes[0].semilogy(results["psd_losses"])
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Average Robust Infidelity")
    axes[0].set_title("Convergence")
    axes[0].grid(True, alpha=0.3)

    # Pulse area
    axes[1].plot(results["pulse_areas"])
    axes[1].axhline(y=np.pi, color="r", linestyle="--", label="Target (π)")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Pulse Area")
    axes[1].set_title("Pulse Area Evolution")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Final pulse shape
    params = results["params"]
    pulse = circ_pulse(params)[0] / (2 * jnp.pi)
    axes[2].plot(config.ts, pulse)
    axes[2].set_xlabel("Time (ns)")
    axes[2].set_ylabel(r"$\Omega(t)/2\pi$")
    axes[2].set_xlim([0, config.Tf])
    axes[2].set_title("Optimized Pulse")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def save_results(results: dict, output_dir: str = None):
    """
    Save optimization results to files.

    Parameters
    ----------
    results : dict
        Results dictionary from optimize_pulse.
    output_dir : str, optional
        Output directory. If None, uses current directory.
    """
    if output_dir is None:
        output_dir = Path(__file__).parent

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save parameters
    np.save(output_dir / "Rx_robust_params.npy", np.array(results["params"]))
    print(f"Saved parameters to {output_dir / 'Rx_robust_params.npy'}")

    # Print final parameters
    print("\nOptimized parameters:")
    print(f"  params = {np.array2string(results['params'], precision=6, separator=', ')}")
    print("\nFinal metrics:")
    print(f"  Pulse area: {results['pulse_areas'][-1]:.6f}")
    print(f"  Robust infidelity: {results['psd_losses'][-1]:.6e}")


if __name__ == "__main__":
    print("=" * 60)
    print("Single-Qubit Robust Pulse Optimization")
    print("=" * 60)

    # Run optimization
    results = optimize_pulse(
        iterations=1500,
        verbose=True,
        show_plots=True,
    )

    # Save results
    save_results(results)
