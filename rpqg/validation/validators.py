"""
Input validation utilities for the validation module.

This module provides decorators and functions for validating function inputs,
ensuring array shapes match, and generating informative error messages.

The validation functions are designed to:
1. Catch common input errors early with clear messages
2. Provide context about expected vs actual values
3. Have minimal overhead when inputs are valid
"""

from typing import Any, Optional, Tuple, Union

import jax.numpy as jnp
import numpy as np

__all__ = [
    "ValidationError",
    "validate_array_shape",
    "validate_positive",
    "validate_range",
    "validate_dynamics_config",
    "validate_noise_samples",
    "validate_control_pulse",
    "validate_density_matrix",
    "validate_hermitian",
]


class ValidationError(ValueError):
    """
    Custom exception for validation errors with detailed context.

    This exception provides structured information about validation failures,
    including the parameter name, expected value, and actual value.

    Parameters
    ----------
    message : str
        Main error message describing the validation failure.
    param_name : str, optional
        Name of the parameter that failed validation.
    expected : Any, optional
        Expected value or constraint description.
    actual : Any, optional
        Actual value that was provided.

    Examples
    --------
    >>> raise ValidationError(
    ...     "Array has wrong shape",
    ...     param_name="ucs_ts",
    ...     expected="shape (1, 101)",
    ...     actual="shape (2, 100)",
    ... )
    ValidationError: Array has wrong shape
      Parameter: ucs_ts
      Expected: shape (1, 101)
      Actual: shape (2, 100)
    """

    def __init__(
        self,
        message: str,
        param_name: str = "",
        expected: Any = None,
        actual: Any = None,
    ):
        self.param_name = param_name
        self.expected = expected
        self.actual = actual

        details = []
        if param_name:
            details.append(f"Parameter: {param_name}")
        if expected is not None:
            details.append(f"Expected: {expected}")
        if actual is not None:
            details.append(f"Actual: {actual}")

        full_message = message
        if details:
            full_message += "\n  " + "\n  ".join(details)

        super().__init__(full_message)


def validate_array_shape(
    arr: Union[np.ndarray, jnp.ndarray],
    expected_shape: Tuple[Optional[int], ...],
    name: str,
) -> None:
    """
    Validate that an array has the expected shape.

    Parameters
    ----------
    arr : array-like
        Array to validate.
    expected_shape : tuple of (int or None)
        Expected shape. Use None for dimensions that can vary.
        E.g., (None, 2, 2) means first dim is flexible, last two must be 2.
    name : str
        Parameter name for error messages.

    Raises
    ------
    ValidationError
        If shape doesn't match the expected pattern.

    Examples
    --------
    >>> validate_array_shape(jnp.zeros((5, 2, 2)), (None, 2, 2), "Hcs")  # OK
    >>> validate_array_shape(jnp.zeros((5, 3, 3)), (None, 2, 2), "Hcs")  # Raises
    """
    actual_shape = arr.shape

    if len(actual_shape) != len(expected_shape):
        raise ValidationError(
            f"Array '{name}' has wrong number of dimensions.",
            param_name=name,
            expected=f"{len(expected_shape)}D with shape pattern {expected_shape}",
            actual=f"{len(actual_shape)}D with shape {actual_shape}",
        )

    for i, (actual, expected) in enumerate(zip(actual_shape, expected_shape)):
        if expected is not None and actual != expected:
            raise ValidationError(
                f"Array '{name}' has wrong size in dimension {i}.",
                param_name=name,
                expected=f"shape[{i}] = {expected}",
                actual=f"shape[{i}] = {actual}",
            )


def validate_positive(
    value: Union[int, float],
    name: str,
    allow_zero: bool = False,
) -> None:
    """
    Validate that a value is positive (or non-negative if allow_zero=True).

    Parameters
    ----------
    value : int or float
        Value to validate.
    name : str
        Parameter name for error messages.
    allow_zero : bool
        If True, zero is allowed. Default False.

    Raises
    ------
    ValidationError
        If value fails the positivity check.
    """
    if allow_zero:
        if value < 0:
            raise ValidationError(
                f"'{name}' must be non-negative.",
                param_name=name,
                expected=">= 0",
                actual=value,
            )
    else:
        if value <= 0:
            raise ValidationError(
                f"'{name}' must be positive.",
                param_name=name,
                expected="> 0",
                actual=value,
            )


def validate_range(
    value: Union[int, float],
    min_val: Optional[float],
    max_val: Optional[float],
    name: str,
    inclusive: Tuple[bool, bool] = (True, True),
) -> None:
    """
    Validate that a value is within a specified range.

    Parameters
    ----------
    value : int or float
        Value to validate.
    min_val : float or None
        Minimum value (None for no lower bound).
    max_val : float or None
        Maximum value (None for no upper bound).
    name : str
        Parameter name for error messages.
    inclusive : tuple of (bool, bool)
        Whether bounds are inclusive (left, right). Default (True, True).

    Raises
    ------
    ValidationError
        If value is outside the specified range.
    """
    left_inc, right_inc = inclusive

    if min_val is not None:
        if left_inc and value < min_val:
            raise ValidationError(
                f"'{name}' is below minimum.",
                param_name=name,
                expected=f">= {min_val}",
                actual=value,
            )
        elif not left_inc and value <= min_val:
            raise ValidationError(
                f"'{name}' is at or below minimum.",
                param_name=name,
                expected=f"> {min_val}",
                actual=value,
            )

    if max_val is not None:
        if right_inc and value > max_val:
            raise ValidationError(
                f"'{name}' is above maximum.",
                param_name=name,
                expected=f"<= {max_val}",
                actual=value,
            )
        elif not right_inc and value >= max_val:
            raise ValidationError(
                f"'{name}' is at or above maximum.",
                param_name=name,
                expected=f"< {max_val}",
                actual=value,
            )


def validate_dynamics_config(
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    Vns: jnp.ndarray,
    rho0: Optional[jnp.ndarray] = None,
    dts: Optional[jnp.ndarray] = None,
) -> int:
    """
    Validate dynamics configuration arrays for consistency.

    This function checks that all Hamiltonian components have compatible
    dimensions and that optional arrays (rho0, dts) are consistent.

    Parameters
    ----------
    H0 : jnp.ndarray
        Drift Hamiltonian, shape (dim, dim).
    Hcs : jnp.ndarray
        Control Hamiltonians, shape (n_controls, dim, dim).
    Vns : jnp.ndarray
        Noise coupling operators, shape (n_noise, dim, dim).
    rho0 : jnp.ndarray, optional
        Initial density matrix, shape (dim, dim).
    dts : jnp.ndarray, optional
        Time step sizes, shape (Nt,).

    Returns
    -------
    int
        Hilbert space dimension (dim).

    Raises
    ------
    ValidationError
        If arrays are inconsistent or have invalid shapes.

    Examples
    --------
    >>> dim = validate_dynamics_config(H0, Hcs, Vns, rho0, dts)
    >>> print(f"System dimension: {dim}")
    """
    # Validate H0 (drift Hamiltonian)
    if H0.ndim != 2:
        raise ValidationError(
            "Drift Hamiltonian H0 must be 2D (square matrix).",
            param_name="H0",
            expected="shape (dim, dim)",
            actual=f"shape {H0.shape} ({H0.ndim}D)",
        )

    dim = H0.shape[0]
    if H0.shape != (dim, dim):
        raise ValidationError(
            "Drift Hamiltonian H0 must be square.",
            param_name="H0",
            expected=f"shape ({dim}, {dim})",
            actual=f"shape {H0.shape}",
        )

    # Validate Hcs (control Hamiltonians)
    if Hcs.ndim != 3:
        raise ValidationError(
            "Control Hamiltonians Hcs must be 3D.",
            param_name="Hcs",
            expected=f"shape (n_controls, {dim}, {dim})",
            actual=f"shape {Hcs.shape} ({Hcs.ndim}D)",
        )
    validate_array_shape(Hcs, (None, dim, dim), "Hcs")

    # Validate Vns (noise operators)
    if Vns.ndim != 3:
        raise ValidationError(
            "Noise operators Vns must be 3D.",
            param_name="Vns",
            expected=f"shape (n_noise, {dim}, {dim})",
            actual=f"shape {Vns.shape} ({Vns.ndim}D)",
        )
    validate_array_shape(Vns, (None, dim, dim), "Vns")

    # Validate rho0 if provided
    if rho0 is not None:
        validate_array_shape(rho0, (dim, dim), "rho0")

    # Validate dts if provided
    if dts is not None:
        if dts.ndim != 1:
            raise ValidationError(
                "Time steps dts must be 1D.",
                param_name="dts",
                expected="shape (Nt,)",
                actual=f"shape {dts.shape}",
            )
        # Check all time steps are positive
        min_dt = float(jnp.min(dts))
        if min_dt <= 0:
            raise ValidationError(
                "Time steps dts must all be positive.",
                param_name="dts",
                expected="all values > 0",
                actual=f"min value = {min_dt}",
            )

    return dim


def validate_noise_samples(
    noise_samples: jnp.ndarray,
    Nt: int,
    n_noise: Optional[int] = None,
) -> None:
    """
    Validate noise samples array shape and dimensions.

    Parameters
    ----------
    noise_samples : jnp.ndarray
        Noise samples array.
        - Single channel: shape (n_samples, Nt)
        - Multi-channel: shape (n_samples, n_noise, Nt)
    Nt : int
        Expected number of time steps.
    n_noise : int, optional
        Expected number of noise channels (for multi-channel validation).

    Raises
    ------
    ValidationError
        If noise samples have incorrect shape.

    Examples
    --------
    >>> validate_noise_samples(noise, Nt=100)  # Single channel
    >>> validate_noise_samples(noise, Nt=100, n_noise=2)  # Multi-channel
    """
    if noise_samples.ndim == 2:
        # Single channel: (n_samples, Nt)
        if noise_samples.shape[1] != Nt:
            raise ValidationError(
                "Noise samples time dimension mismatch.",
                param_name="noise_samples",
                expected=f"shape (n_samples, {Nt})",
                actual=f"shape {noise_samples.shape}",
            )
    elif noise_samples.ndim == 3:
        # Multi-channel: (n_samples, n_noise, Nt)
        if noise_samples.shape[2] != Nt:
            raise ValidationError(
                "Noise samples time dimension mismatch.",
                param_name="noise_samples",
                expected=f"shape (n_samples, n_noise, {Nt})",
                actual=f"shape {noise_samples.shape}",
            )
        if n_noise is not None and noise_samples.shape[1] != n_noise:
            raise ValidationError(
                "Noise samples channel dimension mismatch.",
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


def validate_control_pulse(
    ucs_ts: jnp.ndarray,
    n_controls: int,
    Nt: int,
) -> None:
    """
    Validate control pulse array shape.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
        Control pulse array, expected shape (n_controls, Nt+1).
    n_controls : int
        Expected number of control channels.
    Nt : int
        Number of time steps (pulse should have Nt+1 points).

    Raises
    ------
    ValidationError
        If control pulse has incorrect shape.
    """
    expected_shape = (n_controls, Nt + 1)
    if ucs_ts.shape != expected_shape:
        raise ValidationError(
            "Control pulse ucs_ts has incorrect shape.",
            param_name="ucs_ts",
            expected=f"shape {expected_shape}",
            actual=f"shape {ucs_ts.shape}",
        )


def validate_hermitian(
    H: Union[np.ndarray, jnp.ndarray],
    name: str,
    atol: float = 1e-10,
) -> None:
    """
    Validate that a matrix is Hermitian (H = H†).

    Parameters
    ----------
    H : array-like
        Matrix to validate.
    name : str
        Parameter name for error messages.
    atol : float
        Absolute tolerance for comparison. Default 1e-10.

    Raises
    ------
    ValidationError
        If matrix is not Hermitian within tolerance.
    """
    if not jnp.allclose(H, H.conj().T, atol=atol):
        max_diff = float(jnp.max(jnp.abs(H - H.conj().T)))
        raise ValidationError(
            f"Matrix '{name}' is not Hermitian.",
            param_name=name,
            expected="H = H† (Hermitian)",
            actual=f"max|H - H†| = {max_diff:.2e}",
        )


def validate_density_matrix(
    rho: Union[np.ndarray, jnp.ndarray],
    name: str,
    atol: float = 1e-10,
    check_positive: bool = True,
) -> None:
    """
    Validate that a matrix is a valid density matrix.

    A valid density matrix must be:
    1. Square
    2. Hermitian (ρ = ρ†)
    3. Unit trace (Tr(ρ) = 1)
    4. Positive semi-definite (all eigenvalues >= 0)

    Parameters
    ----------
    rho : array-like
        Matrix to validate.
    name : str
        Parameter name for error messages.
    atol : float
        Absolute tolerance for comparisons. Default 1e-10.
    check_positive : bool
        Whether to check positive semi-definiteness. Default True.
        Set to False for faster validation when PSD is guaranteed.

    Raises
    ------
    ValidationError
        If matrix is not a valid density matrix.
    """
    # Check square
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise ValidationError(
            f"Density matrix '{name}' must be square.",
            param_name=name,
            expected="square matrix (dim, dim)",
            actual=f"shape {rho.shape}",
        )

    # Check Hermiticity
    if not jnp.allclose(rho, rho.conj().T, atol=atol):
        raise ValidationError(
            f"Density matrix '{name}' must be Hermitian.",
            param_name=name,
            expected="ρ = ρ†",
            actual="not Hermitian",
        )

    # Check trace
    tr = jnp.trace(rho)
    if not jnp.isclose(tr, 1.0, atol=atol):
        raise ValidationError(
            f"Density matrix '{name}' must have unit trace.",
            param_name=name,
            expected="Tr(ρ) = 1",
            actual=f"Tr(ρ) = {float(tr.real):.6f}",
        )

    # Check positive semi-definite
    if check_positive:
        eigvals = jnp.linalg.eigvalsh(rho)
        min_eigval = float(jnp.min(eigvals))
        if min_eigval < -atol:
            raise ValidationError(
                f"Density matrix '{name}' must be positive semi-definite.",
                param_name=name,
                expected="all eigenvalues >= 0",
                actual=f"min eigenvalue = {min_eigval:.2e}",
            )
