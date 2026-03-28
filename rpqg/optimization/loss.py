"""
Loss functions for robust pulse optimization.

This module provides loss functions used in optimizing control pulses
for noise-robust quantum gates.
"""

from typing import Any, Callable, Dict, Tuple

import jax
import jax.numpy as jnp

__all__ = [
    "robust_pulse_loss",
    "robust_pulse_loss_v2",
    "smoothness_penalty",
    "amplitude_penalty",
    "pulse_area_loss",
    "gate_fidelity_loss",
    "create_loss_function",
    "create_loss_function_v2",
]


def smoothness_penalty(ucs_ts: jnp.ndarray, dts: jnp.ndarray) -> float:
    """
    Compute smoothness penalty based on pulse derivatives.

    Penalizes rapid changes in the control pulse, including boundary conditions.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
        Control pulse values, shape (n_channels, Nt+1).
    dts : jnp.ndarray
        Time step sizes, shape (Nt,).

    Returns
    -------
    float
        Smoothness penalty value.

    Notes
    -----
    The penalty includes:
    - Sum of squared derivatives: Σ(du/dt)²
    - Boundary terms: (u[0]/dt[0])² + (u[-1]/dt[-1])²
    """
    dv_loss = (
        jnp.sum((jnp.diff(ucs_ts, axis=-1) / dts[None, :]) ** 2)
        + jnp.sum((ucs_ts[:, 0] / dts[0]) ** 2)
        + jnp.sum((ucs_ts[:, -1] / dts[-1]) ** 2)
    )
    return dv_loss


def amplitude_penalty(ucs_ts: jnp.ndarray) -> float:
    """
    Compute maximum amplitude penalty.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
        Control pulse values, shape (n_channels, Nt+1).

    Returns
    -------
    float
        Maximum squared amplitude.
    """
    return jnp.max(ucs_ts**2)


def pulse_area_loss(ucs_ts: jnp.ndarray, dts: jnp.ndarray, target_area: float) -> float:
    """
    Compute pulse area deviation loss.

    This is suitable for **single-channel control** where the rotation angle
    equals the pulse area: θ = ∫ u(t) dt.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
        Control pulse values, shape (n_channels, Nt+1).
    dts : jnp.ndarray
        Time step sizes, shape (Nt,).
    target_area : float
        Target pulse area (e.g., π for a π-pulse).

    Returns
    -------
    float
        Squared deviation from target area.

    Notes
    -----
    For multi-channel control, use :func:`gate_fidelity_loss` instead.
    """
    pulse_area = jnp.sum(0.5 * (ucs_ts[:, :-1] + ucs_ts[:, 1:]) * dts[None, :])
    return (pulse_area - target_area) ** 2


def gate_fidelity_loss(
    U_actual: jnp.ndarray,
    U_target: jnp.ndarray,
) -> float:
    """
    Compute gate infidelity loss: 1 - F_proc.

    This is the general target constraint for quantum gate optimization,
    applicable to both single-channel and multi-channel control.

    Parameters
    ----------
    U_actual : jnp.ndarray
        Actual unitary operator, shape (dim, dim).
    U_target : jnp.ndarray
        Target unitary operator, shape (dim, dim).

    Returns
    -------
    float
        Gate infidelity (1 - process fidelity).

    Notes
    -----
    The process fidelity (entanglement fidelity) is defined as:

    .. math::
        F_{\\text{proc}} = \\frac{|\\text{Tr}(U_{\\text{target}}^\\dagger U_{\\text{actual}})|^2}{d^2}

    where d is the Hilbert space dimension.

    This is related to average gate fidelity by:

    .. math::
        F_{\\text{avg}} = \\frac{d \\cdot F_{\\text{proc}} + 1}{d + 1}
    """
    dim = U_actual.shape[0]
    overlap = jnp.trace(U_target.conj().T @ U_actual)
    fidelity = jnp.abs(overlap) ** 2 / dim**2
    return 1.0 - fidelity


def robust_pulse_loss(
    params: jnp.ndarray,
    pulse_fn: Callable[[jnp.ndarray], jnp.ndarray],
    calcu_robust_infide_fn: Callable,
    dynm_config: Dict[str, Any],
    S_Vns_ws: jnp.ndarray,
    target_area: float = jnp.pi,
    alpha: float = 1e-4,
    beta: float = 1e-4,
    gamma: float = 3e-2,
) -> Tuple[float, Dict[str, Any]]:
    """
    Compute total loss for robust pulse optimization.

    The loss function combines:
    1. Pulse area constraint
    2. Smoothness penalty (regularization)
    3. Amplitude penalty (regularization)
    4. Robust infidelity (noise sensitivity)

    .. math::
        L = (A - A_{target})^2 + \\alpha \\cdot L_{smooth} + \\beta \\cdot L_{amp} + \\gamma \\cdot L_{robust}

    Parameters
    ----------
    params : jnp.ndarray
        Control pulse parameters.
    pulse_fn : Callable
        Function that generates pulse waveform from parameters.
        Signature: ``pulse_fn(params) -> ucs_ts`` with shape (n_channels, Nt+1).
    calcu_robust_infide_fn : Callable
        Function to calculate robust infidelity.
    dynm_config : dict
        Dynamics configuration containing (keys can optionally have '_' prefix for
        backward compatibility):
        - ``dim``: System dimension
        - ``ts``: Time points
        - ``ws``: Frequency points
        - ``H0``: Drift Hamiltonian
        - ``Hcs``: Control Hamiltonians
        - ``Vns``: Noise Hamiltonians
        - ``P``: Projection operator
    S_Vns_ws : jnp.ndarray
        Noise PSD values at frequency points, shape (n_noise, Nw).
    target_area : float, optional
        Target pulse area. Default is π.
    alpha : float, optional
        Smoothness penalty weight. Default is 1e-4.
    beta : float, optional
        Amplitude penalty weight. Default is 1e-4.
    gamma : float, optional
        Robustness weight. Default is 3e-2.

    Returns
    -------
    loss : float
        Total loss value.
    aux : dict
        Auxiliary information containing:
        - ``pulse_area``: Computed pulse area
        - ``psd_loss``: Robust infidelity values
        - ``dv_loss``: Smoothness penalty
        - ``amp_loss``: Amplitude penalty

    Examples
    --------
    >>> from functools import partial
    >>> loss_fn = partial(robust_pulse_loss,
    ...                   pulse_fn=my_pulse_fn,
    ...                   calcu_robust_infide_fn=calcu_robust_infide_Vns,
    ...                   dynm_config=dynm,
    ...                   S_Vns_ws=S_Vns_ws)
    >>> loss, aux = loss_fn(params)
    """

    # Extract dynamics config (support both '_key' and 'key' formats)
    def get_config(key):
        # Try without underscore first (preferred), then with underscore (legacy)
        if key in dynm_config:
            return dynm_config[key]
        return dynm_config.get(f"_{key}", None)

    dim = get_config("dim")
    ts = get_config("ts")
    ws = get_config("ws")
    H0 = get_config("H0")
    Hcs = get_config("Hcs")
    Vns = get_config("Vns")
    P = get_config("P")

    dts = jnp.diff(ts)

    # Generate control pulse
    ucs_ts = pulse_fn(params)

    # Calculate robust infidelity
    _, psd_loss = calcu_robust_infide_fn(
        ucs_ts=ucs_ts,
        dim=dim,
        P=P,
        ts=ts,
        dts=dts,
        ws=ws,
        H0=H0,
        Hcs=Hcs,
        Vns=Vns,
        S_Vns_ws=S_Vns_ws,
    )

    # Compute pulse area
    pulse_area = jnp.sum(0.5 * (ucs_ts[:, :-1] + ucs_ts[:, 1:]) * dts[None, :])

    # Compute penalties
    dv_loss = smoothness_penalty(ucs_ts, dts)
    amp_loss = amplitude_penalty(ucs_ts)

    # Total loss
    gammas = jnp.ones(len(Vns)) * gamma
    loss = (pulse_area - target_area) ** 2 + alpha * dv_loss + beta * amp_loss + gammas @ psd_loss

    aux = {
        "pulse_area": pulse_area,
        "psd_loss": psd_loss,
        "dv_loss": dv_loss,
        "amp_loss": amp_loss,
    }

    return loss, aux


def create_loss_function(
    pulse_fn: Callable,
    calcu_robust_infide_fn: Callable,
    dynm_config: Dict[str, Any],
    S_Vns_ws: jnp.ndarray,
    target_area: float = jnp.pi,
    alpha: float = 1e-4,
    beta: float = 1e-4,
    gamma: float = 3e-2,
    jit: bool = True,
) -> Tuple[Callable, Callable]:
    """
    Create JIT-compiled loss function and its gradient.

    Parameters
    ----------
    pulse_fn : Callable
        Pulse generation function.
    calcu_robust_infide_fn : Callable
        Robust infidelity calculation function.
    dynm_config : dict
        Dynamics configuration.
    S_Vns_ws : jnp.ndarray
        Noise PSD values.
    target_area : float, optional
        Target pulse area. Default is π.
    alpha : float, optional
        Smoothness weight. Default is 1e-4.
    beta : float, optional
        Amplitude weight. Default is 1e-4.
    gamma : float, optional
        Robustness weight. Default is 3e-2.
    jit : bool, optional
        Whether to JIT-compile the functions. Default is True.

    Returns
    -------
    loss_fn : Callable
        Loss function: ``loss_fn(params) -> (loss, aux)``
    loss_grad_fn : Callable
        Loss and gradient function: ``loss_grad_fn(params) -> ((loss, aux), grad)``
    """
    import functools

    loss_fn = functools.partial(
        robust_pulse_loss,
        pulse_fn=pulse_fn,
        calcu_robust_infide_fn=calcu_robust_infide_fn,
        dynm_config=dynm_config,
        S_Vns_ws=S_Vns_ws,
        target_area=target_area,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )

    loss_grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    if jit:
        loss_fn = jax.jit(loss_fn)
        loss_grad_fn = jax.jit(loss_grad_fn)

    return loss_fn, loss_grad_fn


# =============================================================================
# Version 2: General Target Constraint (Gate Fidelity)
# =============================================================================


def _compute_unitary_noiseless(
    ucs_ts: jnp.ndarray,
    dts: jnp.ndarray,
    H0: jnp.ndarray,
    Hcs: jnp.ndarray,
    dim: int,
) -> jnp.ndarray:
    """
    Compute unitary evolution operator without noise.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
        Control pulse, shape (n_channels, Nt+1).
    dts : jnp.ndarray
        Time steps, shape (Nt,).
    H0 : jnp.ndarray
        Drift Hamiltonian.
    Hcs : jnp.ndarray
        Control Hamiltonians, shape (n_channels, dim, dim).
    dim : int
        Hilbert space dimension.

    Returns
    -------
    jnp.ndarray
        Unitary evolution operator, shape (dim, dim).
    """
    from jax import lax

    ucs_mid = (ucs_ts[:, :-1] + ucs_ts[:, 1:]) / 2  # (n_channels, Nt)

    def scan_fn(U, inputs):
        ucs, dt = inputs
        H = H0 + jnp.einsum("i,ijk->jk", ucs, Hcs)
        U_step = jax.scipy.linalg.expm(-1j * H * dt)
        return U_step @ U, None

    U0 = jnp.eye(dim, dtype=complex)
    U_final, _ = lax.scan(scan_fn, U0, (ucs_mid.T, dts))
    return U_final


def robust_pulse_loss_v2(
    params: jnp.ndarray,
    pulse_fn: Callable[[jnp.ndarray], jnp.ndarray],
    calcu_robust_infide_fn: Callable,
    dynm_config: Dict[str, Any],
    S_Vns_ws: jnp.ndarray,
    U_target: jnp.ndarray,
    target_type: str = "auto",
    target_weight: float = 1.0,
    alpha: float = 1e-4,
    beta: float = 1e-4,
    gamma: float = 3e-2,
) -> Tuple[float, Dict[str, Any]]:
    """
    Compute total loss with general target constraint (V2).

    This version supports both pulse-area constraint (for single-channel)
    and gate-fidelity constraint (for multi-channel). It automatically
    selects the appropriate constraint based on the control configuration.

    The loss function combines:
    1. Target constraint (pulse area OR gate fidelity)
    2. Smoothness penalty (regularization)
    3. Amplitude penalty (regularization)
    4. Robust infidelity (noise sensitivity)

    .. math::
        L = w_{\\text{target}} \\cdot L_{\\text{target}} + \\alpha \\cdot L_{\\text{smooth}}
            + \\beta \\cdot L_{\\text{amp}} + \\gamma \\cdot L_{\\text{robust}}

    where:
    - For single-channel: :math:`L_{\\text{target}} = (A - A_{\\text{target}})^2`
    - For multi-channel: :math:`L_{\\text{target}} = 1 - F_{\\text{avg}}(U, U_{\\text{target}})`

    Parameters
    ----------
    params : jnp.ndarray
        Control pulse parameters.
    pulse_fn : Callable
        Function that generates pulse waveform from parameters.
        Signature: ``pulse_fn(params) -> ucs_ts`` with shape (n_channels, Nt+1).
    calcu_robust_infide_fn : Callable
        Function to calculate robust infidelity.
    dynm_config : dict
        Dynamics configuration containing:
        - ``dim``: System dimension
        - ``ts``: Time points
        - ``ws``: Frequency points
        - ``H0``: Drift Hamiltonian
        - ``Hcs``: Control Hamiltonians
        - ``Vns``: Noise Hamiltonians
        - ``P``: Projection operator
    S_Vns_ws : jnp.ndarray
        Noise PSD values at frequency points, shape (n_noise, Nw).
    U_target : jnp.ndarray
        Target unitary operator, shape (dim, dim). Required for multi-channel,
        also used for single-channel when target_type='fidelity'.
    target_type : str, optional
        Type of target constraint:
        - ``'auto'``: Auto-select based on number of control channels
        - ``'pulse_area'``: Use pulse area constraint (single-channel only)
        - ``'fidelity'``: Use gate fidelity constraint (general)
        Default is 'auto'.
    target_weight : float, optional
        Weight for target constraint. Default is 1.0.
        For 'pulse_area' mode, this acts as a scale factor.
        For 'fidelity' mode, this directly weights the infidelity.
    alpha : float, optional
        Smoothness penalty weight. Default is 1e-4.
    beta : float, optional
        Amplitude penalty weight. Default is 1e-4.
    gamma : float, optional
        Robustness weight. Default is 3e-2.

    Returns
    -------
    loss : float
        Total loss value.
    aux : dict
        Auxiliary information containing:
        - ``target_loss``: Target constraint value
        - ``target_type``: Actual target type used ('pulse_area' or 'fidelity')
        - ``pulse_area``: Computed pulse area (always computed)
        - ``gate_fidelity``: Gate fidelity (only for 'fidelity' mode)
        - ``psd_loss``: Robust infidelity values per noise channel
        - ``dv_loss``: Smoothness penalty
        - ``amp_loss``: Amplitude penalty

    Examples
    --------
    >>> # Multi-channel control with gate fidelity constraint
    >>> from rpqg.core import Rx
    >>> U_target = Rx(jnp.pi/2)
    >>> loss_fn = partial(robust_pulse_loss_v2,
    ...                   pulse_fn=dual_channel_pulse,
    ...                   calcu_robust_infide_fn=calcu_robust_infide_Vns,
    ...                   dynm_config=dynm_config,
    ...                   S_Vns_ws=S_Vns_ws,
    ...                   U_target=U_target)
    >>> loss, aux = loss_fn(params)
    """

    # Extract dynamics config (support both '_key' and 'key' formats)
    def get_config(key):
        if key in dynm_config:
            return dynm_config[key]
        return dynm_config.get(f"_{key}", None)

    dim = get_config("dim")
    ts = get_config("ts")
    ws = get_config("ws")
    H0 = get_config("H0")
    Hcs = get_config("Hcs")
    Vns = get_config("Vns")
    P = get_config("P")

    dts = jnp.diff(ts)

    # Generate control pulse
    ucs_ts = pulse_fn(params)
    n_channels = ucs_ts.shape[0]

    # Determine target type
    if target_type == "auto":
        actual_target_type = "pulse_area" if n_channels == 1 else "fidelity"
    else:
        actual_target_type = target_type

    # Calculate robust infidelity
    _, psd_loss = calcu_robust_infide_fn(
        ucs_ts=ucs_ts,
        dim=dim,
        P=P,
        ts=ts,
        dts=dts,
        ws=ws,
        H0=H0,
        Hcs=Hcs,
        Vns=Vns,
        S_Vns_ws=S_Vns_ws,
    )

    # Compute pulse area (always useful for diagnostics)
    pulse_area = jnp.sum(0.5 * (ucs_ts[:, :-1] + ucs_ts[:, 1:]) * dts[None, :])

    # Compute penalties
    dv_loss = smoothness_penalty(ucs_ts, dts)
    amp_loss = amplitude_penalty(ucs_ts)

    # Compute target constraint
    if actual_target_type == "pulse_area":
        # For single-channel: rotation angle = pulse area
        # Extract target angle from U_target if possible
        # For Rx(θ): Tr(U†σx U σx) / 2 = cos²(θ/2) - sin²(θ/2) = cos(θ)
        target_area = jnp.arccos(jnp.clip(jnp.real(U_target[0, 0] * 2) - 1, -1.0, 1.0))
        # Fallback: if U_target is identity-like, assume π target
        target_area = jnp.where(jnp.abs(target_area) < 1e-6, jnp.pi, target_area)
        target_loss = (pulse_area - target_area) ** 2
        gate_fidelity = jnp.nan  # Not computed in this mode

    else:  # fidelity
        # Compute actual unitary (noiseless)
        U_actual = _compute_unitary_noiseless(ucs_ts, dts, H0, Hcs, dim)
        # Process fidelity (entanglement fidelity): F = |Tr(U†V)|² / d²
        overlap = jnp.trace(U_target.conj().T @ U_actual)
        gate_fidelity = jnp.abs(overlap) ** 2 / dim**2
        target_loss = 1.0 - gate_fidelity

    # Total loss
    gammas = jnp.ones(len(Vns)) * gamma
    loss = target_weight * target_loss + alpha * dv_loss + beta * amp_loss + gammas @ psd_loss

    aux = {
        "target_loss": target_loss,
        "target_type": actual_target_type,
        "pulse_area": pulse_area,
        "gate_fidelity": gate_fidelity,
        "psd_loss": psd_loss,
        "dv_loss": dv_loss,
        "amp_loss": amp_loss,
    }

    return loss, aux


def create_loss_function_v2(
    pulse_fn: Callable,
    calcu_robust_infide_fn: Callable,
    dynm_config: Dict[str, Any],
    S_Vns_ws: jnp.ndarray,
    U_target: jnp.ndarray,
    target_type: str = "auto",
    target_weight: float = 1.0,
    alpha: float = 1e-4,
    beta: float = 1e-4,
    gamma: float = 3e-2,
    jit: bool = True,
) -> Tuple[Callable, Callable]:
    """
    Create JIT-compiled loss function and gradient (V2 with general target).

    This is the recommended factory function for creating loss functions
    that support multi-channel control and gate fidelity constraints.

    Parameters
    ----------
    pulse_fn : Callable
        Pulse generation function.
    calcu_robust_infide_fn : Callable
        Robust infidelity calculation function.
    dynm_config : dict
        Dynamics configuration.
    S_Vns_ws : jnp.ndarray
        Noise PSD values, shape (n_noise, Nw).
    U_target : jnp.ndarray
        Target unitary operator.
    target_type : str, optional
        Target constraint type ('auto', 'pulse_area', 'fidelity'). Default is 'auto'.
    target_weight : float, optional
        Weight for target constraint. Default is 1.0.
    alpha : float, optional
        Smoothness weight. Default is 1e-4.
    beta : float, optional
        Amplitude weight. Default is 1e-4.
    gamma : float, optional
        Robustness weight. Default is 3e-2.
    jit : bool, optional
        Whether to JIT-compile. Default is True.

    Returns
    -------
    loss_fn : Callable
        Loss function: ``loss_fn(params) -> (loss, aux)``
    loss_grad_fn : Callable
        Loss and gradient function: ``loss_grad_fn(params) -> ((loss, aux), grad)``

    Examples
    --------
    >>> from rpqg.core import Rx
    >>> from rpqg.optimization import create_loss_function_v2
    >>> loss_fn, grad_fn = create_loss_function_v2(
    ...     pulse_fn=my_pulse_fn,
    ...     calcu_robust_infide_fn=calcu_robust_infide_Vns,
    ...     dynm_config=config,
    ...     S_Vns_ws=S_Vns_ws,
    ...     U_target=Rx(jnp.pi),
    ... )
    """
    import functools

    loss_fn = functools.partial(
        robust_pulse_loss_v2,
        pulse_fn=pulse_fn,
        calcu_robust_infide_fn=calcu_robust_infide_fn,
        dynm_config=dynm_config,
        S_Vns_ws=S_Vns_ws,
        U_target=U_target,
        target_type=target_type,
        target_weight=target_weight,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )

    loss_grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    if jit:
        loss_fn = jax.jit(loss_fn)
        loss_grad_fn = jax.jit(loss_grad_fn)

    return loss_fn, loss_grad_fn
