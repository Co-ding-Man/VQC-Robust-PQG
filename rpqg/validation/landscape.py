"""
Fidelity landscape generation for pulse family evaluation.

This module provides functions for computing fidelity landscapes
over parameter sweeps (rotation angles, noise strengths, etc.).

Performance Notes (Stage 3 Optimization)
----------------------------------------
- Inner loop over noise_strengths is vectorized using jax.vmap
- JIT compilation caches the inner computation for repeated calls
- Progress tracking remains compatible with vectorized execution
"""

from typing import Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import interp1d

from ..monitoring import create_progress_tracker
from .fidelity import compute_average_fidelity, compute_fidelity_statistics
from .validators import (
    ValidationError,
    validate_control_pulse,
    validate_dynamics_config,
)

# =============================================================================
# Performance-optimized internal functions
# =============================================================================


def _create_fidelity_computer(
    dts: jnp.ndarray,
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    Vns: jnp.ndarray,
) -> Callable:
    """
    Create a JIT-compiled function for computing fidelities over noise strengths.

    This factory function captures the static dynamics configuration and returns
    a specialized function that can be efficiently vmapped over noise strengths.

    Parameters
    ----------
    dts : jnp.ndarray
        Time step sizes, shape (Nt,).
    H0, Hcs, Vns : jnp.ndarray
        Hamiltonian components.

    Returns
    -------
    Callable
        JIT-compiled function: (ucs_ts, target, noise_samples, noise_strengths)
        -> avg_fidelities array of shape (n_noise_strengths,)
    """

    @jax.jit
    def compute_fidelities_vectorized(
        ucs_ts: jnp.ndarray,
        target: jnp.ndarray,
        noise_samples: jnp.ndarray,
        noise_strengths: jnp.ndarray,
    ) -> jnp.ndarray:
        """
        Compute average fidelities for all noise strengths (vectorized).

        Parameters
        ----------
        ucs_ts : jnp.ndarray
            Control pulse, shape (n_controls, Nt+1).
        target : jnp.ndarray
            Target unitary operator, shape (dim, dim).
        noise_samples : jnp.ndarray
            Normalized noise samples, shape (n_samples, Nt) or (n_samples, n_noise, Nt).
        noise_strengths : jnp.ndarray
            Noise strength multipliers, shape (n_noise_strengths,).

        Returns
        -------
        jnp.ndarray
            Average fidelities, shape (n_noise_strengths,).
        """

        def compute_for_strength(strength: float) -> float:
            scaled_noise = noise_samples * strength
            # 禁用 JIT 路径下的 validate
            return compute_average_fidelity(
                ucs_ts, scaled_noise, target, None, dts, H0, Hcs, Vns, validate=False
            )

        # vmap over noise strengths for vectorized computation
        return jax.vmap(compute_for_strength)(noise_strengths)

    return compute_fidelities_vectorized


def interpolate_params(
    thetas: jnp.ndarray,
    params: jnp.ndarray,
    kind: str = "linear",
) -> Callable:
    """
    Create an interpolation function for pulse parameters.

    Parameters
    ----------
    thetas : jnp.ndarray
        Array of rotation angles, shape (n_angles,)
    params : jnp.ndarray
        Array of pulse parameters, shape (n_angles, n_params)
    kind : str
        Interpolation kind ('linear', 'cubic', etc.)

    Returns
    -------
    Callable
        Interpolation function: theta -> params
    """
    # Convert to numpy for scipy interpolation
    thetas_np = np.asarray(thetas)
    params_np = np.asarray(params)

    # Create interpolator (transpose because interp1d expects shape (n_params, n_angles))
    interp = interp1d(thetas_np, params_np.T, kind=kind, fill_value="extrapolate")

    def get_params(theta: float) -> jnp.ndarray:
        return jnp.asarray(interp(theta))

    return get_params


def generate_fidelity_landscape(
    pulse_fn: Callable,
    params_fn: Callable,
    target_fn: Callable,
    theta_range: Tuple[float, float],
    noise_strengths: jnp.ndarray,
    noise_samples: jnp.ndarray,
    rho0: jnp.ndarray,
    dts: jnp.ndarray,
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    Vns: jnp.ndarray,
    n_thetas: int = 50,
    verbose: bool = True,
    progress: Optional[bool] = None,
    use_jit: bool = True,
) -> Dict:
    """
    Generate gate-fidelity landscape over rotation angles and noise strengths.

    This function computes average gate fidelities for a grid of (θ, noise_strength)
    values using Monte Carlo simulation with the provided noise samples.

    Performance Notes
    -----------------
    - The inner loop over noise strengths is vectorized using jax.vmap
    - JIT compilation is enabled by default for optimal performance
    - Set use_jit=False for debugging or when tracing is needed

    Parameters
    ----------
    pulse_fn : Callable
        Function to generate pulse: params -> ucs_ts
    params_fn : Callable
        Function to get parameters: theta -> params
    target_fn : Callable
        Function to get target gate: theta -> target_unitary
    theta_range : Tuple[float, float]
        Range of rotation angles (theta_min, theta_max)
    noise_strengths : jnp.ndarray
        Array of noise strength multipliers
    noise_samples : jnp.ndarray
        Normalized noise samples, shape (n_samples, Nt) or (n_samples, n_noise, Nt)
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
    n_thetas : int
        Number of theta points to evaluate
    verbose : bool
        Whether to print progress (deprecated, use `progress` instead)
    progress : bool, optional
        Whether to show progress bar. If None, uses `verbose` for backward compatibility.
        Set to True to enable tqdm progress bar, False to disable all output.
    use_jit : bool
        Whether to use JIT compilation for vectorized computation. Default True.
        Set to False for debugging or when tracing is needed.

    Returns
    -------
    Dict
        Dictionary containing:
        - 'target_angles': Array of theta values
        - 'noise_strengths': Array of noise strength values
        - 'avg_fidelities': 2D array of average gate fidelities, shape (n_thetas, n_noise)
        - 'avg_infidelities': 2D array of average infidelities

    Examples
    --------
    >>> results = generate_fidelity_landscape(
    ...     pulse_fn=pulse_generator,
    ...     params_fn=lambda theta: interpolate_params(theta),
    ...     target_fn=lambda theta: target_gate(theta),
    ...     theta_range=(np.pi, 2*np.pi),
    ...     noise_strengths=jnp.linspace(0, 0.3, 15),
    ...     noise_samples=noise_data,
    ...     rho0=rho0, dts=dts, H0=H0, Hcs=Hcs, Vns=Vns,
    ...     n_thetas=50,
    ... )
    >>> print(results['avg_fidelities'].shape)
    (50, 15)
    """
    # Handle progress argument with backward compatibility
    show_progress = progress if progress is not None else verbose

    del rho0

    # Ensure noise_strengths is a JAX array for vmap
    noise_strengths = jnp.asarray(noise_strengths)
    noise_samples = jnp.asarray(noise_samples)

    target_angles = np.linspace(theta_range[0], theta_range[1], n_thetas)
    n_noise = len(noise_strengths)

    avg_fidelities = np.zeros((n_thetas, n_noise))
    std_fidelities = np.zeros((n_thetas, n_noise))

    # Create the optimized computation function
    if use_jit:
        compute_fidelities = _create_fidelity_computer(dts, H0, Hcs, Vns)
    else:
        # Non-JIT version for debugging - sequential computation
        def compute_fidelities(ucs_ts, target, noise_samples, noise_strengths):
            results = []
            for strength in noise_strengths:
                scaled_noise = noise_samples * float(strength)
                fid = compute_average_fidelity(
                    ucs_ts, scaled_noise, target, None, dts, H0, Hcs, Vns
                )
                results.append(fid)
            return jnp.array(results)

    def compute_fidelity_stds(
        ucs_ts: jnp.ndarray,
        target: jnp.ndarray,
        noise_samples: jnp.ndarray,
        noise_strengths: jnp.ndarray,
    ) -> np.ndarray:
        stds = []
        for strength in np.asarray(noise_strengths):
            scaled_noise = noise_samples * float(strength)
            stats = compute_fidelity_statistics(
                ucs_ts,
                scaled_noise,
                target,
                None,
                dts,
                H0,
                Hcs,
                Vns,
                validate=False,
            )
            stds.append(float(np.asarray(stats["std"])))
        return np.asarray(stds, dtype=np.float64)

    # === Input Validation ===
    dim = validate_dynamics_config(H0, Hcs, Vns, dts=dts)
    n_controls = Hcs.shape[0]
    Nt = dts.shape[0]
    validate_control_pulse(pulse_fn(params_fn(target_angles[0])), n_controls, Nt)
    # noise_samples shape: (n_samples, Nt) or (n_samples, n_noise, Nt)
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

    # Create progress tracker (now tracks theta iterations only)
    tracker = create_progress_tracker(
        total=n_thetas,
        desc="Fidelity landscape",
        enabled=show_progress,
    )

    with tracker:
        for i, theta in enumerate(target_angles):
            # Get pulse parameters and generate pulse
            params = params_fn(theta)
            ucs_ts = pulse_fn(params)
            target = target_fn(theta)
            if target.shape != (dim, dim):
                raise ValidationError(
                    "Target unitary dimension mismatch.",
                    param_name="target",
                    expected=f"shape ({dim}, {dim})",
                    actual=f"shape {target.shape}",
                )

            # Vectorized computation for all noise strengths at this theta
            fids = compute_fidelities(ucs_ts, target, noise_samples, noise_strengths)

            # Convert to numpy (blocks until computation is complete)
            avg_fidelities[i, :] = np.asarray(fids)
            std_fidelities[i, :] = compute_fidelity_stds(
                ucs_ts,
                target,
                noise_samples,
                noise_strengths,
            )

            tracker.update(1)

    return {
        "target_angles": target_angles,
        "noise_strengths": np.asarray(noise_strengths),
        "avg_fidelities": avg_fidelities,
        "std_fidelities": std_fidelities,
        "avg_infidelities": 1.0 - avg_fidelities,
    }


def generate_noise_sweep(
    ucs_ts: jnp.ndarray,
    target: jnp.ndarray,
    noise_strengths: jnp.ndarray,
    noise_samples: jnp.ndarray,
    rho0: jnp.ndarray,
    dts: jnp.ndarray,
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    Vns: jnp.ndarray,
) -> Dict:
    """
    Compute gate fidelity over a sweep of noise strengths for a fixed pulse.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
        Control pulse, shape (n_controls, Nt+1)
    target : jnp.ndarray
        Target unitary operator
    noise_strengths : jnp.ndarray
        Array of noise strength multipliers
    noise_samples : jnp.ndarray
        Normalized noise samples
    rho0 : jnp.ndarray
        Unused backward-compatibility parameter kept for API stability.
    dts : jnp.ndarray
        Time step sizes
    H0, Hcs, Vns : jnp.ndarray
        Hamiltonian components

    Returns
    -------
    Dict
        Dictionary with 'noise_strengths', 'avg_fidelities', 'std_fidelities'
    """
    del rho0

    n_noise = len(noise_strengths)
    avg_fidelities = np.zeros(n_noise)
    std_fidelities = np.zeros(n_noise)

    for i, strength in enumerate(noise_strengths):
        scaled_noise = noise_samples * strength
        stats = compute_fidelity_statistics(
            ucs_ts, scaled_noise, target, None, dts, H0, Hcs, Vns
        )
        avg_fidelities[i] = float(stats["mean"])
        std_fidelities[i] = float(stats["std"])

    return {
        "noise_strengths": np.asarray(noise_strengths),
        "avg_fidelities": avg_fidelities,
        "std_fidelities": std_fidelities,
    }


def compare_pulse_methods(
    methods: Dict[str, Callable],
    target: jnp.ndarray,
    noise_strengths: jnp.ndarray,
    noise_samples: jnp.ndarray,
    rho0: jnp.ndarray,
    dts: jnp.ndarray,
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    Vns: jnp.ndarray,
    verbose: bool = True,
    progress: Optional[bool] = None,
) -> Dict:
    """
    Compare gate fidelity of different pulse generation methods.

    Parameters
    ----------
    methods : Dict[str, Callable]
        Dictionary mapping method names to pulse generation functions.
        Each function should return ucs_ts (pulse waveform).
    target : jnp.ndarray
        Target unitary operator
    noise_strengths : jnp.ndarray
        Array of noise strength multipliers
    noise_samples : jnp.ndarray
        Normalized noise samples
    rho0 : jnp.ndarray
        Unused backward-compatibility parameter kept for API stability.
    dts : jnp.ndarray
        Time step sizes
    H0, Hcs, Vns : jnp.ndarray
        Hamiltonian components
    verbose : bool
        Whether to print progress (deprecated, use `progress` instead)
    progress : bool, optional
        Whether to show progress bar. If None, uses `verbose` for backward compatibility.

    Returns
    -------
    Dict
        Dictionary mapping method names to their fidelity results
    """
    show_progress = progress if progress is not None else verbose
    del rho0

    results = {"noise_strengths": np.asarray(noise_strengths)}

    # Create progress tracker for methods
    tracker = create_progress_tracker(
        total=len(methods),
        desc="Comparing methods",
        enabled=show_progress,
    )

    for name, pulse_fn in tracker.iterate(methods.items()):
        tracker.set_description(f"Method: {name}")

        ucs_ts = pulse_fn()
        sweep_result = generate_noise_sweep(
            ucs_ts, target, noise_strengths, noise_samples, None, dts, H0, Hcs, Vns
        )

        results[name] = {
            "avg_fidelities": sweep_result["avg_fidelities"],
            "std_fidelities": sweep_result["std_fidelities"],
        }

    return results


def save_landscape_results(results: Dict, filename: str) -> None:
    """
    Save landscape results to an NPZ file.

    Parameters
    ----------
    results : Dict
        Results dictionary from generate_fidelity_landscape
    filename : str
        Output filename (should end with .npz)
    """
    np.savez(filename, **results)
    print(f"Results saved to: {filename}")


def load_landscape_results(filename: str) -> Dict:
    """
    Load landscape results from an NPZ file.

    Parameters
    ----------
    filename : str
        Input filename

    Returns
    -------
    Dict
        Loaded results dictionary
    """
    data = np.load(filename)
    return {key: data[key] for key in data.files}
