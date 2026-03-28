from typing import NamedTuple, Tuple, Union

import jax
import jax.numpy as jnp
from jax.scipy.integrate import trapezoid as jsci_trapezoid

__all__ = [
    "calcu_psd_Hc",
    "calcu_psd_Vns",
    "calcu_psd_Vns_Hc",
    "calcu_robust_infide_Hc",
    "calcu_robust_infide_Vns",
    "calcu_robust_infide_Vns_Hc",
    "FilterFunctionResult",
    "RobustInfidelityResult",
]


class FilterFunctionResult(NamedTuple):
    """
    Result from filter function calculation.

    Attributes
    ----------
    unitary : jnp.ndarray
            Total unitary evolution operator, shape (dim, dim).
    filter_functions : jnp.ndarray
            Filter function values at each frequency, shape varies by function:
            - For Hc: shape (Nw,)
            - For Vns: shape (n_noise, Nw)
    """

    unitary: jnp.ndarray
    filter_functions: jnp.ndarray


class RobustInfidelityResult(NamedTuple):
    """
    Result from robust infidelity calculation.

    Attributes
    ----------
    unitary : jnp.ndarray
            Total unitary evolution operator, shape (dim, dim).
    infidelities : jnp.ndarray
            Robust infidelity values:
            - For Hc: scalar
            - For Vns: shape (n_noise,)
    total_infidelity : float
            Sum of all infidelities (convenience field).
    """

    unitary: jnp.ndarray
    infidelities: jnp.ndarray
    total_infidelity: float

    @property
    def total(self) -> float:
        """Alias for total_infidelity for convenience."""
        return self.total_infidelity


def _make_robust_result(unitary, infidelities, total_infidelity=None):
    """Helper to create RobustInfidelityResult with auto-computed total."""
    if total_infidelity is None:
        total_infidelity = float(jnp.sum(infidelities))
    return RobustInfidelityResult(unitary, infidelities, total_infidelity)


def calcu_psd_Hc(
    ucs_ts,
    dim,
    P,
    ts,
    dts,
    ws,
    H0,
    Hcs,
):
    """
    calculate the power spectrum density of control Hamiltonians
    :param ucs_ts: control pulses in time sequences, shape = (n:=len(ucs), N:=len(ts)-1), like
    [
            [f_1(t_1), f1(t_2), ..., f1(t_N)],
            [f_2(t_1), f2(t_2), ..., f2(t_N)],
        ...
    ]
    :param dim: dimension of the system
    :param P: projection matrix
    :param ts: time-slots, N:=len(ts)-1, like [t_1, t_2, ..., t_N]
    :param dts: diff(ts), like [t_2 - t_1, t_3 - t_2, ..., t_N - t_{N-1}]
    :param ws: frequency slots, like [w_1, w_2, ..., w_M]
    :param H0: free part of Hamiltonian, shape = (dim, dim)
    :param Hcs: control Hamiltonians, shape = (n, dim, dim), like [H_{c1}, H_{c2}, ..., H_{cn}]
    :return:
    """
    I = jnp.eye(dim, dtype=complex)
    Tr_P = jnp.trace(P)  # Trace of the projection matrix

    # Smooth the control pulses, shape = (N_ctrl, Nt)
    _ucs_ts = 0.5 * (ucs_ts[:, :-1] + ucs_ts[:, 1:]).astype(complex)
    # Get the control part of Hamiltonian at each time-slice, shape = (Nt, dim, dim)
    Hc_ts = jnp.einsum("nt,nde->tde", _ucs_ts, Hcs)
    # Calculate the total Hamiltonian at each time-slice, shape = (Nt, dim, dim)
    H_tot_ts = H0[None, :, :] + Hc_ts
    # The unitary operator at each time-slice, shape = (Nt, dim, dim)
    Udt_ts = jax.vmap(jax.scipy.linalg.expm)(-1.0j * H_tot_ts * dts[:, None, None])
    UT, U_ts = jax.lax.scan(lambda U_prev, Udt_t: (Udt_t @ U_prev, U_prev), init=I, xs=Udt_ts)

    # Fourier transform of noise Hamiltonians, shape = (Nw, Nt)
    phases = jnp.exp(1.0j * ws[:, None] * ts[None, :-1])
    weights = phases * dts[None, :]  # (Nw, Nt)
    # Transform to shape = (Nw, dim, dim)
    F_trans = jax.tree_util.Partial(jnp.einsum, "wt,tde->wde", weights)

    # Transform original Hamiltonian to interacting frame of Ut
    def if_trans(U_t, ori_H):
        if_H = U_t.T.conj() @ ori_H @ U_t
        if_H_t = if_H - jnp.trace(P @ if_H) / Tr_P * I
        return if_H_t

    if_trans_vv = jax.vmap(if_trans, (0, 0), 0)
    # Calculate the control part of Hamiltonians in the interacting frame at each time-slice, shape = (Nt, dim, dim)
    if_Hc_ts = if_trans_vv(U_ts, Hc_ts)
    if_Hc_ws = F_trans(if_Hc_ts)
    F_Hc_ws = jnp.real(
        jnp.einsum("wde,wde->w", P @ if_Hc_ws, jnp.conj(if_Hc_ws)) / Tr_P
    )  # shape = Nw
    return FilterFunctionResult(unitary=UT, filter_functions=F_Hc_ws)


def calcu_robust_infide_Hc(
    ucs_ts,
    dim,
    P,
    ts,
    dts,
    ws,
    H0,
    Hcs,
    S_Hc_ws,  # PSD of control noises
    return_structured: bool = False,
) -> Union[Tuple[jnp.ndarray, float], RobustInfidelityResult]:
    """
    Calculate robust infidelity due to control Hamiltonian noise.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
            Control pulse values.
    dim : int
            Hilbert space dimension.
    P : jnp.ndarray
            Projection operator.
    ts, dts, ws : jnp.ndarray
            Time points, time steps, frequency points.
    H0 : jnp.ndarray
            Drift Hamiltonian.
    Hcs : jnp.ndarray
            Control Hamiltonians.
    S_Hc_ws : jnp.ndarray
            Control noise PSD values.
    return_structured : bool, optional
            If True, return RobustInfidelityResult. Default False for backward compatibility.

    Returns
    -------
    result : Union[Tuple, RobustInfidelityResult]
            If return_structured=False: (UT, robust_infide_Hc) tuple
            If return_structured=True: RobustInfidelityResult namedtuple
    """
    ff_result = calcu_psd_Hc(ucs_ts=ucs_ts, dim=dim, P=P, ts=ts, dts=dts, ws=ws, H0=H0, Hcs=Hcs)
    UT = ff_result.unitary
    F_Hc_ws = ff_result.filter_functions
    robust_infide_Hc = jnp.real(jsci_trapezoid(F_Hc_ws * S_Hc_ws, ws)) / jnp.pi

    if return_structured:
        return _make_robust_result(unitary=UT, infidelities=robust_infide_Hc)
    return UT, robust_infide_Hc


def calcu_psd_Vns(
    ucs_ts,
    dim,
    P,
    ts,
    dts,
    ws,
    H0,
    Hcs,
    Vns,  # noise Hamiltonians, [Vn_1, Vn_2, ..., Vn_m],
):
    I = jnp.eye(dim, dtype=complex)
    Tr_P = jnp.trace(P)

    _ucs_ts = 0.5 * (ucs_ts[:, :-1] + ucs_ts[:, 1:]).astype(complex)  # (N_ctrl, Nt)
    # Calculate the total Hamiltonian at each time-slice, shape = (Nt, dim, dim)
    H_tot_ts = H0[None, :, :] + jnp.einsum("nt,nde->tde", _ucs_ts, Hcs)
    Udt_ts = jax.vmap(jax.scipy.linalg.expm)(
        -1.0j * H_tot_ts * dts[:, None, None]
    )  # (Nt, dim, dim)
    UT, U_ts = jax.lax.scan(lambda U_prev, Udt_t: (Udt_t @ U_prev, U_prev), init=I, xs=Udt_ts)

    phases = jnp.exp(1.0j * ws[:, None] * ts[None, :-1])  # (Nw, Nt)
    weights = phases * dts[None, :]  # (Nw, Nt)
    F_trans = jax.tree_util.Partial(jnp.einsum, "wt,tde->wde", weights)

    def if_trans(U_t, ori_H):
        if_H = U_t.T.conj() @ ori_H @ U_t
        if_H_t = if_H - jnp.trace(P @ if_H) / Tr_P * I
        return if_H_t

    if_trans_vc = jax.vmap(if_trans, (0, None), 0)

    def func_psd_Vn(Vn):
        if_Vn_ts = if_trans_vc(U_ts, Vn)  # (Nt, dim, dim)
        if_Vn_ws = F_trans(if_Vn_ts)
        F_Vn_ws = jnp.real(jnp.einsum("wde,wde->w", P @ if_Vn_ws, jnp.conj(if_Vn_ws)) / Tr_P)  # Nw
        return F_Vn_ws

    F_Vns_ws = jax.vmap(func_psd_Vn, 0, 0)(Vns)  # (Nm, Nw)
    return FilterFunctionResult(unitary=UT, filter_functions=F_Vns_ws)


def calcu_robust_infide_Vns(
    ucs_ts,
    dim,
    P,
    ts,
    dts,
    ws,
    H0,
    Hcs,
    Vns,  # noise Hamiltonians, [Vn_1, Vn_2, ..., Vn_m],
    S_Vns_ws,  # PSD of noises, (Nm, Nw)
    return_structured: bool = False,
) -> Union[Tuple[jnp.ndarray, jnp.ndarray], RobustInfidelityResult]:
    """
    Calculate robust infidelity due to noise Hamiltonians.

    Parameters
    ----------
    ucs_ts : jnp.ndarray
            Control pulse values, shape (n_channels, Nt+1).
    dim : int
            Hilbert space dimension.
    P : jnp.ndarray
            Projection operator.
    ts : jnp.ndarray
            Time points.
    dts : jnp.ndarray
            Time step sizes.
    ws : jnp.ndarray
            Frequency points.
    H0 : jnp.ndarray
            Drift Hamiltonian.
    Hcs : jnp.ndarray
            Control Hamiltonians.
    Vns : jnp.ndarray
            Noise Hamiltonians, shape (n_noise, dim, dim).
    S_Vns_ws : jnp.ndarray
            Noise PSD values, shape (n_noise, Nw).
    return_structured : bool, optional
            If True, return RobustInfidelityResult namedtuple.
            If False (default), return tuple (UT, infidelities) for backward compatibility.

    Returns
    -------
    result : Union[Tuple, RobustInfidelityResult]
            If return_structured=False: (UT, infidelities) tuple
            If return_structured=True: RobustInfidelityResult namedtuple with fields:
                    - unitary: Total unitary operator
                    - infidelities: Per-noise-channel infidelities
                    - total_infidelity: Sum of all infidelities
    """
    ff_result = calcu_psd_Vns(
        ucs_ts=ucs_ts,
        dim=dim,
        P=P,
        ts=ts,
        dts=dts,
        ws=ws,
        H0=H0,
        Hcs=Hcs,
        Vns=Vns,
    )
    UT = ff_result.unitary
    F_Vns_ws = ff_result.filter_functions  # (Nm, Nw)

    def func_robust_infide(F_H_ws, S_H_ws):
        return jnp.real(jsci_trapezoid(F_H_ws * S_H_ws, ws)) / jnp.pi

    infidelities = jax.vmap(func_robust_infide, (0, 0), 0)(F_Vns_ws, S_Vns_ws)

    if return_structured:
        return _make_robust_result(unitary=UT, infidelities=infidelities)
    # Backward compatible: return tuple
    return UT, infidelities


def calcu_psd_Vns_Hc(
    ucs_ts,
    dim,
    P,
    ts,
    dts,
    ws,
    H0,
    Hcs,
    Vns,  # noise Hamiltonians, [Vn_1, Vn_2, ..., Vn_m],
):
    I = jnp.eye(dim, dtype=complex)
    Tr_P = jnp.trace(P)

    _ucs_ts = 0.5 * (ucs_ts[:, :-1] + ucs_ts[:, 1:]).astype(complex)  # (N_ctrl, Nt)
    Hc_ts = jnp.einsum("nt,nde->tde", _ucs_ts, Hcs)  # (Nt, dim, dim)
    H_tot_ts = H0[None, :, :] + Hc_ts  # (Nt, dim, dim)
    Udt_ts = jax.vmap(jax.scipy.linalg.expm)(
        -1.0j * H_tot_ts * dts[:, None, None]
    )  # (Nt, dim, dim)
    UT, U_ts = jax.lax.scan(lambda U_prev, Udt_t: (Udt_t @ U_prev, U_prev), init=I, xs=Udt_ts)

    phases = jnp.exp(1.0j * ws[:, None] * ts[None, :-1])  # (Nw, Nt)
    weights = phases * dts[None, :]  # (Nw, Nt)
    F_trans = jax.tree_util.Partial(jnp.einsum, "wt,tde->wde", weights)

    def if_trans(U_t, ori_H):
        if_H = U_t.T.conj() @ ori_H @ U_t
        if_H_t = if_H - jnp.trace(P @ if_H) / Tr_P * I
        return if_H_t

    if_trans_vc = jax.vmap(if_trans, (0, None), 0)
    if_trans_vv = jax.vmap(if_trans, (0, 0), 0)

    def func_psd_from_fw(if_H_ws):
        F_H_ws = jnp.real(jnp.einsum("wde,wde->w", P @ if_H_ws, jnp.conj(if_H_ws)) / Tr_P)
        return F_H_ws

    def func_psd_Vn(Vn):
        if_Vn_ts = if_trans_vc(U_ts, Vn)  # (Nt, dim, dim)
        if_Vn_ws = F_trans(if_Vn_ts)
        return func_psd_from_fw(if_Vn_ws)

    F_Vns_ws = jax.vmap(func_psd_Vn, 0, 0)(Vns)  # (Nm, Nw)

    if_Hc_ts = if_trans_vv(U_ts, Hc_ts)  # (Nt, dim, dim)
    if_Hc_ws = F_trans(if_Hc_ts)
    F_Hc_ws = func_psd_from_fw(if_Hc_ws)
    return UT, F_Vns_ws, F_Hc_ws


def calcu_robust_infide_Vns_Hc(
    ucs_ts,
    dim,
    P,
    ts,
    dts,
    ws,
    H0,
    Hcs,
    Vns,  # noise Hamiltonians, [Vn_1, Vn_2, ..., Vn_m],
    S_Hc_ws,  # PSD of control noises
    S_Vns_ws,  # PSD of noises, (Nm, Nw)
):
    UT, F_Vns_ws, F_Hc_ws = calcu_psd_Vns_Hc(
        ucs_ts=ucs_ts, dim=dim, P=P, ts=ts, dts=dts, ws=ws, H0=H0, Hcs=Hcs, Vns=Vns
    )

    def func_robust_infide(F_H_ws, S_H_ws):
        return jnp.real(jsci_trapezoid(F_H_ws * S_H_ws, ws)) / jnp.pi

    robust_infides_Vns = jax.vmap(func_robust_infide, (0, 0), 0)(F_Vns_ws, S_Vns_ws)
    robust_infide_Hc = func_robust_infide(F_Hc_ws, S_Hc_ws)
    return UT, robust_infides_Vns, robust_infide_Hc


# def calcu_dv_loss(
# 		ucs_ts,
# 		dts
# ):
# 	return (
# 			jnp.sum((jnp.diff(ucs_ts, axis=1) / dts[None, :-1]) ** 2)
# 			+ jnp.sum((ucs_ts[:, 0] / dts[0]) ** 2)
# 			+ jnp.sum((ucs_ts[:, -1] / dts[-1]) ** 2)
# 	)
