"""
Generate pulse family with varying pulse areas.

This script generates a family of robust pulses by sweeping the pulse area
from π to 2π while maintaining low robust infidelity using constrained
optimization (projection method).

Corresponds to: examples3/Rx_render.py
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
from tqdm import tqdm

from rpqg.filter_function import calcu_robust_infide_Vns
from rpqg.optimization import amplitude_penalty, smoothness_penalty

from . import config
from .pulse import circ_pulse, get_pulse_area_grad


def create_constrained_loss_function(
    pulse_fn,
    dynm_config: dict,
    S_Vns_ws: jnp.ndarray,
    alpha: float = config.ALPHA,
    beta: float = config.BETA,
    gamma: float = config.GAMMA,
):
    """
    Create loss function for constrained optimization (no pulse area term).

    This loss function is used when pulse area is controlled externally
    via the projection method.
    """

    def loss_fn(params):
        ucs_ts = pulse_fn(params)
        ts = dynm_config["_ts"]
        dts = jnp.diff(ts)

        # Robust infidelity
        _, psd_loss = calcu_robust_infide_Vns(
            ucs_ts=ucs_ts,
            dim=dynm_config["_dim"],
            P=dynm_config["_P"],
            ts=ts,
            dts=dts,
            ws=dynm_config["_ws"],
            H0=dynm_config["_H0"],
            Hcs=dynm_config["_Hcs"],
            Vns=dynm_config["_Vns"],
            S_Vns_ws=S_Vns_ws,
        )

        # Penalties
        smooth_loss = smoothness_penalty(ucs_ts, dts)
        amp_loss = amplitude_penalty(ucs_ts)

        gammas = jnp.ones(len(dynm_config["_Vns"])) * gamma

        total_loss = alpha * smooth_loss + beta * amp_loss + gammas @ psd_loss

        return total_loss, (psd_loss, amp_loss, smooth_loss)

    return loss_fn


def generate_pulse_family(
    initial_params: jnp.ndarray = None,
    theta_start: float = None,
    theta_end: float = 2 * jnp.pi,
    dtheta: float = 0.002,
    verbose: bool = True,
    show_plots: bool = True,
    save_results: bool = True,
    output_dir: str = None,
):
    """
    Generate family of pulses from π to 2π using projection method.

    The projection method updates parameters along a direction that:
    1. Increases pulse area by dtheta
    2. Minimizes the increase in loss (perpendicular to loss gradient)

    Parameters
    ----------
    initial_params : jnp.ndarray, optional
        Starting parameters. If None, loads from Rx_robust_params.npy.
    theta_start : float, optional
        Starting pulse area. If None, computed from initial_params.
    theta_end : float
        Target pulse area (default: 2π).
    dtheta : float
        Step size for pulse area increment.
    verbose : bool
        Show progress bar.
    show_plots : bool
        Display plots after generation.
    save_results : bool
        Save results to files.
    output_dir : str, optional
        Output directory for saved files.

    Returns
    -------
    dict
        Dictionary containing:
        - thetas: Array of pulse areas
        - cparams: Array of parameters (n_theta, n_params)
        - psd_losses: Array of robust infidelities
    """
    # Setup output directory
    if output_dir is None:
        output_dir = Path(__file__).parent
    output_dir = Path(output_dir)

    # Load initial parameters
    if initial_params is None:
        params_file = output_dir / "Rx_robust_params.npy"
        if params_file.exists():
            initial_params = jnp.load(params_file)
            print(f"Loaded initial parameters from {params_file}")
        else:
            initial_params = config.PARAMS_INIT
            print("Using default initial parameters")

    params = initial_params.copy()

    # Create loss function
    loss_fn = create_constrained_loss_function(
        pulse_fn=circ_pulse,
        dynm_config=config.DYNAMICS_CONFIG_ROI,
        S_Vns_ws=config.S_Vns_ws_roi,
    )
    loss_grad_fn = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))

    # Initialize
    if theta_start is None:
        theta_start, _ = get_pulse_area_grad(params)
        theta_start = float(theta_start)

    theta = theta_start

    # Storage
    thetas = []
    psd_losses = []
    cparams = []

    # Progress tracking
    pbar = tqdm(desc="Generating pulse family", disable=not verbose)

    while theta < theta_end:
        # Compute gradients
        theta, d_theta = get_pulse_area_grad(params)  # d = ∇θ(params)
        (loss, (psd_loss, amp_loss, smooth_loss)), g_loss = loss_grad_fn(params)  # g = ∇L(params)

        # Convert to floats for storage
        theta = float(theta)
        psd_loss_val = float(psd_loss[0])

        # Store
        thetas.append(theta)
        psd_losses.append(psd_loss_val)
        cparams.append(np.array(params))

        # Projection method:
        # Direction that increases θ while staying perpendicular to loss gradient
        # I_Pg_d = d - (g·d)/(g·g) * g  (d minus its projection onto g)
        g_dot_d = jnp.dot(g_loss, d_theta)
        g_dot_g = jnp.dot(g_loss, g_loss)

        if g_dot_g > 1e-10:  # Avoid division by zero
            I_Pg_d = d_theta - (g_dot_d / g_dot_g) * g_loss
        else:
            I_Pg_d = d_theta

        # Normalize step size
        d_dot_I_Pg_d = jnp.dot(d_theta, I_Pg_d)
        if d_dot_I_Pg_d > 1e-10:
            step = dtheta * I_Pg_d / d_dot_I_Pg_d
        else:
            step = dtheta * d_theta / jnp.linalg.norm(d_theta)

        params = params + step

        # Update progress
        pbar.update(1)
        if len(thetas) % 10 == 0:
            pbar.set_postfix(
                {
                    "θ": f"{theta:.3f}",
                    "ARI": f"{psd_loss_val:.4e}",
                }
            )

        # Clear JAX caches periodically
        if len(thetas) % 100 == 0:
            jax.clear_caches()

    pbar.close()

    results = {
        "thetas": np.array(thetas),
        "cparams": np.array(cparams),
        "psd_losses": np.array(psd_losses),
    }

    if show_plots:
        _plot_pulse_family(results)

    if save_results:
        _save_pulse_family(results, output_dir)

    return results


def _plot_pulse_family(results: dict):
    """Plot pulse family results."""
    thetas = results["thetas"]
    cparams = results["cparams"]
    psd_losses = results["psd_losses"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Robust infidelity vs pulse area
    axes[0].semilogy(thetas, psd_losses)
    axes[0].set_xlim([min(thetas), max(thetas)])
    axes[0].set_xticks(
        np.array([1, 1.25, 1.5, 1.75, 2]) * np.pi,
        [r"$\pi$", r"$1.25\pi$", r"$1.5\pi$", r"$1.75\pi$", r"$2\pi$"],
    )
    axes[0].set_xlabel(r"$\theta$", fontsize=12)
    axes[0].set_ylabel("Average Robust Infidelity", fontsize=12)
    axes[0].set_title("Robust Infidelity vs Pulse Area")
    axes[0].grid(True, alpha=0.3)

    # Parameter evolution
    axes[1].set_xlim([min(thetas), max(thetas)])
    axes[1].set_xticks(
        np.array([1, 1.25, 1.5, 1.75, 2]) * np.pi,
        [r"$\pi$", r"$1.25\pi$", r"$1.5\pi$", r"$1.75\pi$", r"$2\pi$"],
    )

    # Plot DC and amplitude parameters
    n_basis = 3
    axes[1].plot(thetas, cparams[:, 0], label=r"$a_0$")
    for i in range(n_basis):
        axes[1].plot(thetas, cparams[:, 1 + i], label=f"$a_{i + 1}$")
    for i in range(n_basis):
        axes[1].plot(thetas, cparams[:, n_basis + 1 + i], "--", label=f"$\\phi_{i + 1}$")

    axes[1].set_xlabel(r"$\theta$", fontsize=12)
    axes[1].set_ylabel("Parameter values", fontsize=12)
    axes[1].set_title("Parameter Evolution")
    axes[1].legend(ncol=2, fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def _save_pulse_family(results: dict, output_dir: Path):
    """Save pulse family results to files."""
    np.save(output_dir / "thetas.npy", results["thetas"])
    np.save(output_dir / "cparams.npy", results["cparams"])

    print(f"\nSaved results to {output_dir}:")
    print(f"  - thetas.npy: {len(results['thetas'])} pulse areas")
    print(f"  - cparams.npy: {results['cparams'].shape} parameters")
    print(f"\nPulse area range: [{results['thetas'][0]:.4f}, {results['thetas'][-1]:.4f}]")
    print(f"Infidelity range: [{min(results['psd_losses']):.4e}, {max(results['psd_losses']):.4e}]")


if __name__ == "__main__":
    print("=" * 60)
    print("Generate Pulse Family (π to 2π)")
    print("=" * 60)

    results = generate_pulse_family(
        dtheta=0.002,
        verbose=True,
        show_plots=True,
        save_results=True,
    )
