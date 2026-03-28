"""
Core constants for quantum computing.

This module provides fundamental constants used in quantum computing,
including Pauli matrices and identity operators.
"""

import jax.numpy as jnp

__all__ = [
    # Zero and Identity
    "ZERO_2x2",
    "I",
    "I2",
    # Pauli matrices
    "PAULI_X",
    "PAULI_Y",
    "PAULI_Z",
    "sx",
    "sy",
    "sz",
    # Collections
    "PAULI_MATRICES",
]

# ============================================================================
# 2x2 Basic Matrices
# ============================================================================

#: 2x2 Zero matrix
ZERO_2x2 = jnp.zeros((2, 2), dtype=complex)

#: 2x2 Identity matrix
I2 = jnp.eye(2, dtype=complex)

#: Alias for 2x2 Identity matrix
I = I2

# ============================================================================
# Pauli Matrices
# ============================================================================

#: Pauli-X matrix (σx)
PAULI_X = jnp.array([[0.0 + 0j, 1.0], [1.0, 0.0]], dtype=complex)

#: Pauli-Y matrix (σy)
PAULI_Y = jnp.array([[0.0, -1j], [1j, 0.0]], dtype=complex)

#: Pauli-Z matrix (σz)
PAULI_Z = jnp.array([[1.0 + 0j, 0.0], [0.0, -1.0]], dtype=complex)

# Lowercase aliases (commonly used in physics literature)
sx = PAULI_X
sy = PAULI_Y
sz = PAULI_Z

#: Dictionary of Pauli matrices for convenient access
PAULI_MATRICES = {
    "I": I2,
    "X": PAULI_X,
    "Y": PAULI_Y,
    "Z": PAULI_Z,
}


# ============================================================================
# Helper Functions
# ============================================================================


def get_pauli(name: str) -> jnp.ndarray:
    """
    Get a Pauli matrix by name.

    Parameters
    ----------
    name : str
        Name of the Pauli matrix: "I", "X", "Y", or "Z"

    Returns
    -------
    jnp.ndarray
        The corresponding Pauli matrix

    Raises
    ------
    KeyError
        If name is not a valid Pauli matrix name

    Examples
    --------
    >>> get_pauli("X")
    Array([[0.+0.j, 1.+0.j],
           [1.+0.j, 0.+0.j]], dtype=complex64)
    """
    return PAULI_MATRICES[name.upper()]
