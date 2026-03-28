"""
Noisy quantum evolution simulation.

This module provides functions for simulating quantum evolution
under the influence of time-varying stochastic noise.
"""

from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
from jax import lax

from .validators import (
    ValidationError,
    validate_control_pulse,
    validate_dynamics_config,
)


def create_hamiltonian_fn(
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    Vns: jnp.ndarray,
) -> Callable:
    """
    Create a function that computes the total Hamiltonian at each time step.

    Parameters
    ----------
    H0 : jnp.ndarray
        Drift Hamiltonian (time-independent), shape (dim, dim)
    Hcs : jnp.ndarray
        Control Hamiltonians, shape (n_controls, dim, dim)
    Vns : jnp.ndarray
        Noise coupling operators, shape (n_noise, dim, dim)

    Returns
    -------
    Callable
        Function H(ucs, noise) -> total Hamiltonian
    """

    def hamiltonian(ucs: jnp.ndarray, noise: jnp.ndarray) -> jnp.ndarray:
        """
        Compute total Hamiltonian.

        Parameters
        ----------
        ucs : jnp.ndarray
            Control amplitudes at current time, shape (n_controls,)
        noise : jnp.ndarray
            Noise values at current time, shape (n_noise,)

        Returns
        -------
        jnp.ndarray
            Total Hamiltonian, shape (dim, dim)
        """
        H_ctrl = jnp.einsum("i,ijk->jk", ucs, Hcs)
        H_noise = jnp.einsum("i,ijk->jk", noise, Vns)
        return H0 + H_ctrl + H_noise

    return hamiltonian


def evolve_step(
    rho: jnp.ndarray,
    H: jnp.ndarray,
    dt: float,
) -> jnp.ndarray:
    """
    Evolve density matrix by one time step using matrix exponential.

    Parameters
    ----------
    rho : jnp.ndarray
        Density matrix, shape (dim, dim)
    H : jnp.ndarray
        Hamiltonian at current time, shape (dim, dim)
    dt : float
        Time step

    Returns
    -------
    jnp.ndarray
        Evolved density matrix
    """
    # U = exp(-i * H * dt)
    U = jax.scipy.linalg.expm(-1j * H * dt)
    return U @ rho @ U.conj().T


def evolve_with_noise(
    ucs_ts: jnp.ndarray,
    noise_ts: jnp.ndarray,
    rho0: jnp.ndarray,
    dts: jnp.ndarray,
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    Vns: jnp.ndarray,
    validate: bool = True,
) -> jnp.ndarray:
    """
    Simulate quantum evolution with time-varying noise.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
        Control pulse amplitudes, shape (n_controls, Nt+1)
    noise_ts : jnp.ndarray
        Noise time series, shape (n_noise, Nt) or (Nt,) for single noise channel
    rho0 : jnp.ndarray
        Initial density matrix, shape (dim, dim)
    dts : jnp.ndarray
        Time step sizes, shape (Nt,)
    H0 : jnp.ndarray
        Drift Hamiltonian, shape (dim, dim)
    Hcs : jnp.ndarray
        Control Hamiltonians, shape (n_controls, dim, dim)
    Vns : jnp.ndarray
        Noise coupling operators, shape (n_noise, dim, dim)
    validate : bool
        Whether to validate inputs. Default True. Set to False for
        performance in tight loops where inputs are known to be valid.

    Returns
    -------
    jnp.ndarray
        Final density matrix, shape (dim, dim)

    Raises
    ------
    ValidationError
        If inputs have inconsistent shapes or invalid values.
    """
    # === Input Validation ===
    if validate:
        # Validate dynamics configuration
        dim = validate_dynamics_config(H0, Hcs, Vns, rho0, dts)
        n_controls = Hcs.shape[0]
        n_noise = Vns.shape[0]
        Nt = dts.shape[0]

        # Validate control pulse shape
        validate_control_pulse(ucs_ts, n_controls, Nt)

        # Validate noise time series
        if noise_ts.ndim == 1:
            if noise_ts.shape[0] != Nt:
                raise ValidationError(
                    "Noise time series length mismatch.",
                    param_name="noise_ts",
                    expected=f"shape ({Nt},) for single channel",
                    actual=f"shape {noise_ts.shape}",
                )
        elif noise_ts.ndim == 2:
            if noise_ts.shape != (n_noise, Nt):
                raise ValidationError(
                    "Noise time series shape mismatch.",
                    param_name="noise_ts",
                    expected=f"shape ({n_noise}, {Nt}) for {n_noise} noise channels",
                    actual=f"shape {noise_ts.shape}",
                )
        else:
            raise ValidationError(
                "Noise time series must be 1D or 2D.",
                param_name="noise_ts",
                expected="1D (Nt,) or 2D (n_noise, Nt)",
                actual=f"{noise_ts.ndim}D with shape {noise_ts.shape}",
            )

    # === Evolution Computation ===
    # Handle single noise channel case
    if noise_ts.ndim == 1:
        noise_ts = noise_ts[jnp.newaxis, :]

    # Create Hamiltonian function
    H_fn = create_hamiltonian_fn(H0, Hcs, Vns)

    def scan_fn(rho, inputs):
        ucs, noise, dt = inputs
        H = H_fn(ucs, noise)
        rho_new = evolve_step(rho, H, dt)
        return rho_new, None

    # Prepare inputs: use midpoint values for controls
    ucs_mid = (ucs_ts[:, :-1] + ucs_ts[:, 1:]) / 2  # (n_controls, Nt)
    inputs = (ucs_mid.T, noise_ts.T, dts)  # Transpose for scan

    rho_final, _ = lax.scan(scan_fn, rho0, inputs)
    return rho_final


def evolve_unitary_with_noise(
    ucs_ts: jnp.ndarray,
    noise_ts: jnp.ndarray,
    dts: jnp.ndarray,
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    Vns: jnp.ndarray,
    dim: int = 2,
) -> jnp.ndarray:
    """
    Compute the unitary evolution operator with time-varying noise.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
        Control pulse amplitudes, shape (n_controls, Nt+1)
    noise_ts : jnp.ndarray
        Noise time series, shape (n_noise, Nt) or (Nt,) for single noise channel
    dts : jnp.ndarray
        Time step sizes, shape (Nt,)
    H0 : jnp.ndarray
        Drift Hamiltonian, shape (dim, dim)
    Hcs : jnp.ndarray
        Control Hamiltonians, shape (n_controls, dim, dim)
    Vns : jnp.ndarray
        Noise coupling operators, shape (n_noise, dim, dim)
    dim : int
        Hilbert space dimension (default: 2 for qubit)

    Returns
    -------
    jnp.ndarray
        Total unitary evolution operator, shape (dim, dim)
    """
    # Handle single noise channel case
    if noise_ts.ndim == 1:
        noise_ts = noise_ts[jnp.newaxis, :]

    H_fn = create_hamiltonian_fn(H0, Hcs, Vns)

    def scan_fn(U, inputs):
        ucs, noise, dt = inputs
        H = H_fn(ucs, noise)
        U_step = jax.scipy.linalg.expm(-1j * H * dt)
        U_new = U_step @ U
        return U_new, None

    # Prepare inputs
    ucs_mid = (ucs_ts[:, :-1] + ucs_ts[:, 1:]) / 2
    inputs = (ucs_mid.T, noise_ts.T, dts)

    U0 = jnp.eye(dim, dtype=complex)
    U_final, _ = lax.scan(scan_fn, U0, inputs)
    return U_final


def evolve_batch(
    ucs_ts: jnp.ndarray,
    noise_samples: jnp.ndarray,
    rho0: jnp.ndarray,
    dts: jnp.ndarray,
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    Vns: jnp.ndarray,
    validate: bool = True,
) -> jnp.ndarray:
    """
    Batch evolution over multiple noise realizations using vmap.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
        Control pulse amplitudes, shape (n_controls, Nt+1)
    noise_samples : jnp.ndarray
        Batch of noise time series, shape (n_samples, Nt) or (n_samples, n_noise, Nt)
    rho0 : jnp.ndarray
        Initial density matrix, shape (dim, dim)
    dts : jnp.ndarray
        Time step sizes, shape (Nt,)
    H0 : jnp.ndarray
        Drift Hamiltonian, shape (dim, dim)
    Hcs : jnp.ndarray
        Control Hamiltonians, shape (n_controls, dim, dim)
    Vns : jnp.ndarray
        Noise coupling operators, shape (n_noise, dim, dim)
    validate : bool
        Whether to validate inputs. Default True. Set to False for
        performance in tight loops where inputs are known to be valid.

    Returns
    -------
    jnp.ndarray
        Final density matrices, shape (n_samples, dim, dim)

    Raises
    ------
    ValidationError
        If inputs have inconsistent shapes or invalid values.
    """
    # === Input Validation ===
    if validate:
        dim = validate_dynamics_config(H0, Hcs, Vns, rho0, dts)
        n_controls = Hcs.shape[0]
        Nt = dts.shape[0]
        validate_control_pulse(ucs_ts, n_controls, Nt)

        # Validate noise samples shape
        if noise_samples.ndim == 2:
            if noise_samples.shape[1] != Nt:
                raise ValidationError(
                    "Noise samples time dimension mismatch.",
                    param_name="noise_samples",
                    expected=f"shape (n_samples, {Nt})",
                    actual=f"shape {noise_samples.shape}",
                )
        elif noise_samples.ndim == 3:
            n_noise = Vns.shape[0]
            if noise_samples.shape[1:] != (n_noise, Nt):
                raise ValidationError(
                    "Noise samples shape mismatch.",
                    param_name="noise_samples",
                    expected=f"shape (n_samples, {n_noise}, {Nt})",
                    actual=f"shape {noise_samples.shape}",
                )
        else:
            raise ValidationError(
                "Noise samples must be 2D or 3D.",
                param_name="noise_samples",
                expected="2D (n_samples, Nt) or 3D (n_samples, n_noise, Nt)",
                actual=f"{noise_samples.ndim}D with shape {noise_samples.shape}",
            )

    evolve_single = partial(
        evolve_with_noise,
        ucs_ts=ucs_ts,
        rho0=rho0,
        dts=dts,
        H0=H0,
        Hcs=Hcs,
        Vns=Vns,
        validate=False,  # Already validated above
    )

    # vmap over noise samples
    evolve_vmapped = jax.vmap(lambda noise: evolve_single(noise_ts=noise))
    return evolve_vmapped(noise_samples)


def evolve_unitary_batch(
    ucs_ts: jnp.ndarray,
    noise_samples: jnp.ndarray,
    dts: jnp.ndarray,
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    Vns: jnp.ndarray,
    dim: int = 2,
    validate: bool = True,
) -> jnp.ndarray:
    """
    Batch unitary evolution over multiple noise realizations.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
        Control pulse amplitudes, shape (n_controls, Nt+1)
    noise_samples : jnp.ndarray
        Batch of noise time series, shape (n_samples, Nt) or (n_samples, n_noise, Nt)
    dts : jnp.ndarray
        Time step sizes, shape (Nt,)
    H0 : jnp.ndarray
        Drift Hamiltonian, shape (dim, dim)
    Hcs : jnp.ndarray
        Control Hamiltonians, shape (n_controls, dim, dim)
    Vns : jnp.ndarray
        Noise coupling operators, shape (n_noise, dim, dim)
    dim : int
        Hilbert space dimension
    validate : bool
        Whether to validate inputs. Default True.

    Returns
    -------
    jnp.ndarray
        Unitary operators, shape (n_samples, dim, dim)

    Raises
    ------
    ValidationError
        If inputs have inconsistent shapes or invalid values.
    """
    # === Input Validation ===
    if validate:
        # Basic shape validation
        if H0.shape != (dim, dim):
            raise ValidationError(
                "H0 dimension mismatch.",
                param_name="H0",
                expected=f"shape ({dim}, {dim})",
                actual=f"shape {H0.shape}",
            )
        if Hcs.ndim != 3 or Hcs.shape[1:] != (dim, dim):
            raise ValidationError(
                "Hcs shape mismatch.",
                param_name="Hcs",
                expected=f"shape (n_controls, {dim}, {dim})",
                actual=f"shape {Hcs.shape}",
            )
        if Vns.ndim != 3 or Vns.shape[1:] != (dim, dim):
            raise ValidationError(
                "Vns shape mismatch.",
                param_name="Vns",
                expected=f"shape (n_noise, {dim}, {dim})",
                actual=f"shape {Vns.shape}",
            )

        n_controls = Hcs.shape[0]
        Nt = dts.shape[0]
        validate_control_pulse(ucs_ts, n_controls, Nt)

        # Validate noise samples
        if noise_samples.ndim == 2:
            if noise_samples.shape[1] != Nt:
                raise ValidationError(
                    "Noise samples time dimension mismatch.",
                    param_name="noise_samples",
                    expected=f"shape (n_samples, {Nt})",
                    actual=f"shape {noise_samples.shape}",
                )
        elif noise_samples.ndim == 3:
            n_noise = Vns.shape[0]
            if noise_samples.shape[1:] != (n_noise, Nt):
                raise ValidationError(
                    "Noise samples shape mismatch.",
                    param_name="noise_samples",
                    expected=f"shape (n_samples, {n_noise}, {Nt})",
                    actual=f"shape {noise_samples.shape}",
                )
        else:
            raise ValidationError(
                "Noise samples must be 2D or 3D.",
                param_name="noise_samples",
                expected="2D (n_samples, Nt) or 3D (n_samples, n_noise, Nt)",
                actual=f"{noise_samples.ndim}D with shape {noise_samples.shape}",
            )

    evolve_single = partial(
        evolve_unitary_with_noise,
        ucs_ts=ucs_ts,
        dts=dts,
        H0=H0,
        Hcs=Hcs,
        Vns=Vns,
        dim=dim,
    )

    evolve_vmapped = jax.vmap(lambda noise: evolve_single(noise_ts=noise))
    return evolve_vmapped(noise_samples)
