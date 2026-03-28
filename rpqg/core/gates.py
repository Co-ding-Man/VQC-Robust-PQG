"""
Standard quantum gates.

This module provides implementations of common quantum gates used in
quantum computing, particularly single-qubit rotation gates.
"""

import jax.numpy as jnp

__all__ = [
    "Rx",
    "Ry",
    "Rz",
    "rotation_gate",
]


def Rx(theta: float) -> jnp.ndarray:
    """
    X-axis rotation gate.

    Performs a rotation of angle theta around the X-axis of the Bloch sphere.

    .. math::
        R_x(\\theta) = \\exp(-i \\theta \\sigma_x / 2) = 
        \\begin{pmatrix}
        \\cos(\\theta/2) & -i\\sin(\\theta/2) \\\\
        -i\\sin(\\theta/2) & \\cos(\\theta/2)
        \\end{pmatrix}

    Parameters
    ----------
    theta : float
        Rotation angle in radians

    Returns
    -------
    jnp.ndarray
        2x2 unitary matrix representing the rotation gate

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> U = Rx(jnp.pi)  # X gate (up to global phase)
    >>> U
    Array([[ 0.+0.j, -0.-1.j],
           [-0.-1.j,  0.+0.j]], dtype=complex64)
    """
    c = jnp.cos(theta / 2.0)
    s = jnp.sin(theta / 2.0)
    return jnp.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=complex)


def Ry(theta: float) -> jnp.ndarray:
    """
    Y-axis rotation gate.

    Performs a rotation of angle theta around the Y-axis of the Bloch sphere.

    .. math::
        R_y(\\theta) = \\exp(-i \\theta \\sigma_y / 2) = 
        \\begin{pmatrix}
        \\cos(\\theta/2) & -\\sin(\\theta/2) \\\\
        \\sin(\\theta/2) & \\cos(\\theta/2)
        \\end{pmatrix}

    Parameters
    ----------
    theta : float
        Rotation angle in radians

    Returns
    -------
    jnp.ndarray
        2x2 unitary matrix representing the rotation gate

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> U = Ry(jnp.pi)  # Y gate (up to global phase)
    """
    c = jnp.cos(theta / 2.0)
    s = jnp.sin(theta / 2.0)
    return jnp.array([[c, -s], [s, c]], dtype=complex)


def Rz(theta: float) -> jnp.ndarray:
    """
    Z-axis rotation gate.

    Performs a rotation of angle theta around the Z-axis of the Bloch sphere.

    .. math::
        R_z(\\theta) = \\exp(-i \\theta \\sigma_z / 2) = 
        \\begin{pmatrix}
        e^{-i\\theta/2} & 0 \\\\
        0 & e^{i\\theta/2}
        \\end{pmatrix}

    Parameters
    ----------
    theta : float
        Rotation angle in radians

    Returns
    -------
    jnp.ndarray
        2x2 unitary matrix representing the rotation gate

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> U = Rz(jnp.pi)  # Z gate (up to global phase)
    """
    return jnp.array(
        [[jnp.exp(-1.0j * theta / 2.0), 0.0], [0.0, jnp.exp(1.0j * theta / 2.0)]], dtype=complex
    )


def rotation_gate(theta: float, axis: str) -> jnp.ndarray:
    """
    General single-qubit rotation gate.

    Parameters
    ----------
    theta : float
        Rotation angle in radians
    axis : str
        Rotation axis: "x", "y", or "z"

    Returns
    -------
    jnp.ndarray
        2x2 unitary matrix representing the rotation gate

    Raises
    ------
    ValueError
        If axis is not one of "x", "y", "z"

    Examples
    --------
    >>> U = rotation_gate(jnp.pi/2, "x")
    """
    axis = axis.lower()
    if axis == "x":
        return Rx(theta)
    elif axis == "y":
        return Ry(theta)
    elif axis == "z":
        return Rz(theta)
    else:
        raise ValueError(f"Unknown axis '{axis}'. Must be 'x', 'y', or 'z'.")
