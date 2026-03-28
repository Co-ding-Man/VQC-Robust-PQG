"""
Fidelity computation for quantum states and gates.

This module provides functions for computing various fidelity measures
used in evaluating quantum control performance.
"""

from typing import Callable

import jax
import jax.numpy as jnp

from .evolution import evolve_unitary_batch, evolve_unitary_with_noise
from .validators import (
    ValidationError,
    validate_control_pulse,
    validate_dynamics_config,
)


def _validate_target_unitary(U_target: jnp.ndarray, dim: int) -> None:
    """Validate that the target gate matches the system dimension."""

    if U_target.shape != (dim, dim):
        raise ValidationError(
            "Target unitary dimension mismatch.",
            param_name="U_target",
            expected=f"shape ({dim}, {dim})",
            actual=f"shape {U_target.shape}",
        )


def state_fidelity(rho: jnp.ndarray, target: jnp.ndarray) -> float:
    """
    Compute fidelity between a density matrix and a target state.

    For pure target state |ψ⟩: F = ⟨ψ|ρ|ψ⟩
    For mixed target state σ: F = Tr(ρσ) (overlap fidelity)

    Parameters
    ----------
    rho : jnp.ndarray
        Density matrix, shape (dim, dim)
    target : jnp.ndarray
        Target state as density matrix or projector, shape (dim, dim)

    Returns
    -------
    float
        Fidelity value in [0, 1]
    """
    return jnp.real(jnp.trace(rho @ target))


def gate_fidelity(U_actual: jnp.ndarray, U_target: jnp.ndarray) -> float:
    """
    Compute process fidelity (entanglement fidelity) between actual and target unitary.

    F_proc = |Tr(U_target† U_actual)|² / d²

    Parameters
    ----------
    U_actual : jnp.ndarray
        Actual unitary operator, shape (dim, dim)
    U_target : jnp.ndarray
        Target unitary operator, shape (dim, dim)

    Returns
    -------
    float
        Process fidelity in [0, 1]

    Notes
    -----
    Related to average gate fidelity by: F_avg = (d * F_proc + 1) / (d + 1)
    """
    dim = U_actual.shape[0]
    overlap = jnp.trace(U_target.conj().T @ U_actual)
    return jnp.abs(overlap) ** 2 / dim**2


def process_fidelity(U_actual: jnp.ndarray, U_target: jnp.ndarray) -> float:
    """
    Compute process fidelity (entanglement fidelity).

    F_proc = |Tr(U_target† U_actual)|² / d²

    Parameters
    ----------
    U_actual : jnp.ndarray
        Actual unitary operator, shape (dim, dim)
    U_target : jnp.ndarray
        Target unitary operator, shape (dim, dim)

    Returns
    -------
    float
        Process fidelity in [0, 1]
    """
    dim = U_actual.shape[0]
    overlap = jnp.trace(U_target.conj().T @ U_actual)
    return jnp.abs(overlap) ** 2 / dim**2


def compute_single_fidelity(
    ucs_ts: jnp.ndarray,
    noise_ts: jnp.ndarray,
    target: jnp.ndarray,
    rho0: jnp.ndarray,
    dts: jnp.ndarray,
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    Vns: jnp.ndarray,
    validate: bool = True,
) -> float:
    """
    Compute gate fidelity for a single noise realization.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
        Control pulse amplitudes, shape (n_controls, Nt+1)
    noise_ts : jnp.ndarray
        Noise time series, shape (Nt,) or (n_noise, Nt)
    target : jnp.ndarray
        Target unitary operator, shape (dim, dim)
    rho0 : jnp.ndarray
        Unused backward-compatibility parameter kept for API stability.
    dts : jnp.ndarray
        Time step sizes, shape (Nt,)
    H0 : jnp.ndarray
        Drift Hamiltonian
    Hcs : jnp.ndarray
        Control Hamiltonians
    Vns : jnp.ndarray
        Noise coupling operators

    Returns
    -------
    float
        Gate fidelity
    """
    del rho0

    dim = H0.shape[0]
    if validate:
        validate_dynamics_config(H0, Hcs, Vns, dts=dts)
        validate_control_pulse(ucs_ts, Hcs.shape[0], dts.shape[0])
        _validate_target_unitary(target, dim)

    U_final = evolve_unitary_with_noise(
        ucs_ts,
        noise_ts,
        dts,
        H0,
        Hcs,
        Vns,
        dim=dim,
    )
    return gate_fidelity(U_final, target)


def compute_average_fidelity(
    ucs_ts: jnp.ndarray,
    noise_samples: jnp.ndarray,
    target: jnp.ndarray,
    rho0: jnp.ndarray,
    dts: jnp.ndarray,
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    Vns: jnp.ndarray,
    validate: bool = True,
) -> float:
    """
    Compute Monte Carlo average gate fidelity over noise realizations.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
        Control pulse amplitudes, shape (n_controls, Nt+1)
    noise_samples : jnp.ndarray
        Batch of noise time series, shape (n_samples, Nt)
    target : jnp.ndarray
        Target unitary operator, shape (dim, dim)
    rho0 : jnp.ndarray
        Unused backward-compatibility parameter kept for API stability.
    dts : jnp.ndarray
        Time step sizes, shape (Nt,)
    H0 : jnp.ndarray
        Drift Hamiltonian
    Hcs : jnp.ndarray
        Control Hamiltonians
    Vns : jnp.ndarray
        Noise coupling operators
    validate : bool
        Whether to validate inputs. Default True.

    Returns
    -------
    float
        Average gate fidelity over all noise samples

    Raises
    ------
    ValidationError
        If inputs have inconsistent shapes or invalid values.
    """
    del rho0

    # === Input Validation ===
    if validate:
        dim = validate_dynamics_config(H0, Hcs, Vns, dts=dts)
        n_controls = Hcs.shape[0]
        Nt = dts.shape[0]
        validate_control_pulse(ucs_ts, n_controls, Nt)
        _validate_target_unitary(target, dim)
    else:
        dim = H0.shape[0]

    U_finals = evolve_unitary_batch(
        ucs_ts,
        noise_samples,
        dts,
        H0,
        Hcs,
        Vns,
        dim=dim,
        validate=False,
    )

    fidelities = jax.vmap(lambda U: gate_fidelity(U, target))(U_finals)

    return jnp.mean(fidelities)


def compute_average_gate_fidelity(
    ucs_ts: jnp.ndarray,
    noise_samples: jnp.ndarray,
    U_target: jnp.ndarray,
    dts: jnp.ndarray,
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    Vns: jnp.ndarray,
    dim: int = 2,
) -> float:
    """
    Compute Monte Carlo average gate fidelity over noise realizations.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
        Control pulse amplitudes, shape (n_controls, Nt+1)
    noise_samples : jnp.ndarray
        Batch of noise time series, shape (n_samples, Nt)
    U_target : jnp.ndarray
        Target unitary operator, shape (dim, dim)
    dts : jnp.ndarray
        Time step sizes, shape (Nt,)
    H0 : jnp.ndarray
        Drift Hamiltonian
    Hcs : jnp.ndarray
        Control Hamiltonians
    Vns : jnp.ndarray
        Noise coupling operators
    dim : int
        Hilbert space dimension

    Returns
    -------
    float
        Average gate fidelity
    """
    if U_target.shape != (dim, dim):
        raise ValidationError(
            "Target unitary dimension mismatch.",
            param_name="U_target",
            expected=f"shape ({dim}, {dim})",
            actual=f"shape {U_target.shape}",
        )

    return compute_average_fidelity(
        ucs_ts,
        noise_samples,
        U_target,
        None,
        dts,
        H0,
        Hcs,
        Vns,
        validate=True,
    )


def compute_fidelity_statistics(
    ucs_ts: jnp.ndarray,
    noise_samples: jnp.ndarray,
    target: jnp.ndarray,
    rho0: jnp.ndarray,
    dts: jnp.ndarray,
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    Vns: jnp.ndarray,
    validate: bool = True,
) -> dict:
    """
    Compute gate-fidelity statistics (mean, std, min, max) over noise realizations.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
        Control pulse amplitudes
    noise_samples : jnp.ndarray
        Batch of noise time series
    target : jnp.ndarray
        Target unitary operator
    rho0 : jnp.ndarray
        Unused backward-compatibility parameter kept for API stability.
    dts : jnp.ndarray
        Time step sizes
    H0 : jnp.ndarray
        Drift Hamiltonian
    Hcs : jnp.ndarray
        Control Hamiltonians
    Vns : jnp.ndarray
        Noise coupling operators
    validate : bool
        Whether to validate inputs. Default True.

    Returns
    -------
    dict
        Dictionary with keys: 'mean', 'std', 'min', 'max', 'all_fidelities'

    Raises
    ------
    ValidationError
        If inputs have inconsistent shapes or invalid values.
    """
    del rho0

    # === Input Validation ===
    if validate:
        dim = validate_dynamics_config(H0, Hcs, Vns, dts=dts)
        validate_control_pulse(ucs_ts, Hcs.shape[0], dts.shape[0])
        _validate_target_unitary(target, dim)
    else:
        dim = H0.shape[0]

    U_finals = evolve_unitary_batch(
        ucs_ts,
        noise_samples,
        dts,
        H0,
        Hcs,
        Vns,
        dim=dim,
        validate=False,
    )
    fidelities = jax.vmap(lambda U: gate_fidelity(U, target))(U_finals)

    return {
        "mean": jnp.mean(fidelities),
        "std": jnp.std(fidelities),
        "min": jnp.min(fidelities),
        "max": jnp.max(fidelities),
        "all_fidelities": fidelities,
    }


def create_fidelity_function(
    target: jnp.ndarray,
    rho0: jnp.ndarray,
    dts: jnp.ndarray,
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    Vns: jnp.ndarray,
    noise_samples: jnp.ndarray,
) -> Callable:
    """
    Create a JIT-compiled function for computing average gate fidelity.

    This is useful for repeated gate-fidelity evaluations with different pulses.

    Parameters
    ----------
    target : jnp.ndarray
        Target unitary operator
    rho0 : jnp.ndarray
        Unused backward-compatibility parameter kept for API stability.
    dts : jnp.ndarray
        Time step sizes
    H0 : jnp.ndarray
        Drift Hamiltonian
    Hcs : jnp.ndarray
        Control Hamiltonians
    Vns : jnp.ndarray
        Noise coupling operators
    noise_samples : jnp.ndarray
        Fixed noise samples for evaluation

    Returns
    -------
    Callable
        JIT-compiled function: ucs_ts -> average_gate_fidelity
    """
    del rho0

    @jax.jit
    def fidelity_fn(ucs_ts: jnp.ndarray) -> float:
        return compute_average_fidelity(
            ucs_ts,
            noise_samples,
            target,
            None,
            dts,
            H0,
            Hcs,
            Vns,
        )

    return fidelity_fn
