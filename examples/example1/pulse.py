"""
Pulse generation module for single-qubit robust optimization.

This module provides pulse parameterization using Fourier basis with
sine envelope, ensuring smooth boundary conditions.
"""

import functools
from typing import Optional

import jax
import jax.numpy as jnp

from . import config


class RobustPulseGenerator:
    """
    Fourier-basis pulse generator with sine envelope.

    The pulse form is:
        u(t) = sin(πt/T) × [a₀ + Σᵢ(aᵢcos(iω₀t + φᵢ))]

    where:
        - a₀ is the DC component
        - aᵢ are the Fourier amplitudes
        - φᵢ are the phases
        - ω₀ = 2π/T is the base angular frequency

    Parameters
    ----------
    Tf : float
        Total pulse duration.
    n_basis : int
        Number of Fourier basis functions.
    ts : jnp.ndarray, optional
        Time grid. If None, uses config.ts.
    """

    def __init__(
        self,
        Tf: float = config.Tf,
        n_basis: int = config.N_BASIS,
        ts: Optional[jnp.ndarray] = None,
    ):
        self.Tf = Tf
        self.n_basis = n_basis
        self.n_params = 2 * n_basis + 1  # DC + amplitudes + phases
        self.ts = ts if ts is not None else config.ts
        self.w0 = 2 * jnp.pi / Tf

    def __call__(self, params: jnp.ndarray) -> jnp.ndarray:
        """
        Generate pulse waveform from parameters.

        Parameters
        ----------
        params : jnp.ndarray
            Parameter vector of shape (2*n_basis + 1,):
            - params[0]: DC component (a₀)
            - params[1:n_basis+1]: Fourier amplitudes (a₁, ..., aₙ)
            - params[n_basis+1:]: Phases (φ₁, ..., φₙ)

        Returns
        -------
        jnp.ndarray
            Pulse waveform of shape (1, len(ts)) for single channel.
        """
        return self._generate_pulse(params, self.ts, self.Tf, self.n_basis)

    @staticmethod
    def _generate_pulse(
        params: jnp.ndarray, ts: jnp.ndarray, Tf: float, n_basis: int
    ) -> jnp.ndarray:
        """
        Core pulse generation function.

        Uses sin(πt/T) envelope multiplied by Fourier series.
        """
        w0_ts = 2.0 * jnp.pi / Tf * ts
        cos_amplitudes = params[1 : n_basis + 1]
        phases = params[n_basis + 1 :]

        # sin envelope for smooth start/end
        envelope = jnp.sin(jnp.pi / Tf * ts)

        # Fourier series
        fourier_sum = params[0] + sum(
            cos_amplitudes[i] * jnp.cos((i + 1.0) * w0_ts + phases[i]) for i in range(n_basis)
        )

        # Combined waveform
        pulse = envelope * fourier_sum
        return jnp.asarray([pulse])

    def get_default_params(self, target_area: float = jnp.pi) -> jnp.ndarray:
        """
        Get default parameters for a given target pulse area.

        For a simple π-pulse, returns parameters that produce approximately
        the correct pulse area with zero Fourier components.

        Parameters
        ----------
        target_area : float
            Target integrated pulse area.

        Returns
        -------
        jnp.ndarray
            Default parameter vector.
        """
        # For sin envelope, integral of sin(πt/T) from 0 to T is 2T/π
        # So a₀ = target_area * π / (2T)
        a0 = target_area * jnp.pi / (2 * self.Tf)
        params = jnp.zeros(self.n_params)
        params = params.at[0].set(a0)
        return params

    def compute_pulse_area(self, params: jnp.ndarray) -> float:
        """
        Compute the integrated pulse area using trapezoidal rule.

        Parameters
        ----------
        params : jnp.ndarray
            Pulse parameters.

        Returns
        -------
        float
            Integrated pulse area.
        """
        ucs_ts = self(params)
        dts = jnp.diff(self.ts)
        # Trapezoidal integration
        pulse_area = jnp.sum(0.5 * (ucs_ts[:, :-1] + ucs_ts[:, 1:]) * dts[None, :])
        return pulse_area

    def get_jit_callable(self):
        """Return JIT-compiled pulse generation function."""
        return jax.jit(
            functools.partial(
                self._generate_pulse,
                ts=self.ts,
                Tf=self.Tf,
                n_basis=self.n_basis,
            )
        )


# =============================================================================
# Module-level convenience functions
# =============================================================================

# Create default pulse generator
_default_generator = RobustPulseGenerator()


def circ_pulse(params: jnp.ndarray) -> jnp.ndarray:
    """
    Generate pulse using default configuration.

    This function provides backward compatibility with examples3.

    Parameters
    ----------
    params : jnp.ndarray
        Parameter vector.

    Returns
    -------
    jnp.ndarray
        Pulse waveform of shape (1, Nt+1).
    """
    return _default_generator(params)


def benchmark_pulse(theta: float) -> jnp.ndarray:
    """
    Generate a simple benchmark pulse (constant amplitude with envelope).

    The benchmark pulse has only the DC component set to achieve
    the target rotation angle.

    Parameters
    ----------
    theta : float
        Target rotation angle (pulse area).

    Returns
    -------
    jnp.ndarray
        Benchmark pulse waveform.
    """
    # DC-only parameters for target theta
    params = jnp.array([theta * jnp.pi / (2 * config.Tf), 0, 0, 0, 0, 0, 0])
    return circ_pulse(params)


def get_pulse_area(params: jnp.ndarray) -> float:
    """Compute pulse area for given parameters."""
    return _default_generator.compute_pulse_area(params)


# JIT-compiled versions
circ_pulse_jit = jax.jit(circ_pulse)
get_pulse_area_jit = jax.jit(get_pulse_area)
get_pulse_area_grad = jax.jit(jax.value_and_grad(get_pulse_area))


# =============================================================================
# Visualization utilities
# =============================================================================


def plot_pulse(
    params: jnp.ndarray,
    ax=None,
    label: str = None,
    normalize: bool = True,
    **plot_kwargs,
):
    """
    Plot pulse waveform.

    Parameters
    ----------
    params : jnp.ndarray
        Pulse parameters.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, creates new figure.
    label : str, optional
        Label for the plot.
    normalize : bool
        If True, normalize by 2π.
    **plot_kwargs
        Additional arguments passed to plt.plot.

    Returns
    -------
    matplotlib.axes.Axes
        The axes object.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))

    pulse = circ_pulse(params)[0]
    if normalize:
        pulse = pulse / (2 * jnp.pi)

    ax.plot(config.ts, pulse, label=label, **plot_kwargs)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel(r"$\Omega(t)/2\pi$" if normalize else r"$\Omega(t)$")
    ax.set_xlim([0, config.Tf])

    if label:
        ax.legend()

    return ax


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Test pulse generation
    print("Testing pulse generation...")

    # Use initial parameters from config
    params = config.PARAMS_INIT
    pulse_gen = RobustPulseGenerator()

    # Generate pulse
    pulse = pulse_gen(params)
    print(f"Pulse shape: {pulse.shape}")

    # Compute pulse area
    area = pulse_gen.compute_pulse_area(params)
    print(f"Pulse area: {area:.4f} (target: {jnp.pi:.4f})")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4))
    plot_pulse(params, ax=ax, label="Optimized pulse")
    plot_pulse(
        pulse_gen.get_default_params(jnp.pi),
        ax=ax,
        label="Default π-pulse",
        linestyle="--",
    )
    ax.legend()
    plt.title("Pulse Waveforms")
    plt.tight_layout()
    plt.show()
