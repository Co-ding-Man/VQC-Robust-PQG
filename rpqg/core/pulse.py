"""
Pulse parameterization classes for quantum control.

This module provides various pulse parameterization schemes for generating
control waveforms in quantum systems.
"""

from abc import ABC, abstractmethod

import jax.numpy as jnp

__all__ = [
    "PulseParameterization",
    "FourierSin2Pulse",
    "FourierSinSqPulse",
    "MultiChannelFourierPulse",
]


class PulseParameterization(ABC):
    """
    Abstract base class for pulse parameterization.

    All pulse parameterization schemes should inherit from this class
    and implement the required methods.
    """

    @abstractmethod
    def __call__(self, params: jnp.ndarray, ts: jnp.ndarray) -> jnp.ndarray:
        """
        Generate control pulse waveforms.

        Parameters
        ----------
        params : jnp.ndarray
            Control parameters, shape depends on specific implementation
        ts : jnp.ndarray
            Time points at which to evaluate the pulse, shape (Nt+1,)

        Returns
        -------
        jnp.ndarray
            Control pulse values, shape (n_channels, Nt+1)
        """
        pass

    @property
    @abstractmethod
    def n_params(self) -> int:
        """Number of parameters required for this parameterization."""
        pass

    @property
    def n_channels(self) -> int:
        """Number of control channels. Default is 1."""
        return 1


class FourierSin2Pulse(PulseParameterization):
    """
    Single-channel Fourier pulse with sine envelope.

    The pulse form is:

    .. math::
        \\Omega(t) = \\sin(\\pi t / T) \\cdot \\left[
            a_0 + \\sum_{k=1}^{n} a_k \\cos(k \\omega_0 t + \\phi_k)
        \\right]

    where :math:`\\omega_0 = 2\\pi / T` is the fundamental frequency.

    Parameters
    ----------
    Tf : float
        Total pulse duration
    n_basis : int, optional
        Number of Fourier basis functions (default: 3)

    Notes
    -----
    Parameter layout: [a_0, a_1, ..., a_n, phi_1, ..., phi_n]
    Total parameters: 2*n_basis + 1
    """

    def __init__(self, Tf: float, n_basis: int = 3):
        self.Tf = Tf
        self.n_basis = n_basis

    def __call__(self, params: jnp.ndarray, ts: jnp.ndarray) -> jnp.ndarray:
        """
        Generate the pulse waveform.

        Parameters
        ----------
        params : jnp.ndarray
            Control parameters, shape (2*n_basis + 1,)
            Layout: [a_0, a_1, ..., a_n, phi_1, ..., phi_n]
        ts : jnp.ndarray
            Time points, shape (Nt+1,)

        Returns
        -------
        jnp.ndarray
            Control pulse, shape (1, Nt+1)
        """
        w0_ts = 2.0 * jnp.pi / self.Tf * ts

        # Extract parameters
        a0 = params[0]
        cos_ampl = params[1 : self.n_basis + 1]
        phis = params[self.n_basis + 1 :]

        # Compute envelope
        envelope = jnp.sin(jnp.pi / self.Tf * ts)

        # Compute modulation
        modulation = a0
        for i in range(self.n_basis):
            modulation = modulation + cos_ampl[i] * jnp.cos((i + 1.0) * w0_ts + phis[i])

        ucs = envelope * modulation
        return jnp.asarray([ucs])

    @property
    def n_params(self) -> int:
        return 2 * self.n_basis + 1

    def get_default_params(self, target_area: float = jnp.pi) -> jnp.ndarray:
        """
        Get default parameters for a target pulse area.

        Parameters
        ----------
        target_area : float
            Target pulse area (default: π for π-pulse)

        Returns
        -------
        jnp.ndarray
            Default parameters
        """
        params = jnp.zeros(self.n_params)
        # Set DC component to achieve target area
        # For sin envelope: integral = 2*Tf/π * a0
        params = params.at[0].set(target_area * jnp.pi / (2.0 * self.Tf))
        return params


# Alias for backward compatibility
FourierSinSqPulse = FourierSin2Pulse


class MultiChannelFourierPulse(PulseParameterization):
    """
    Multi-channel Fourier pulse with sine envelope.

    Each channel has independent Fourier coefficients.

    Parameters
    ----------
    Tf : float
        Total pulse duration
    n_basis : int, optional
        Number of Fourier basis functions per channel (default: 3)
    n_channels : int, optional
        Number of control channels (default: 2)

    Notes
    -----
    Parameter layout (per channel): [a_0, a_1, ..., a_n, phi_1, ..., phi_n]
    Total parameters: n_channels * (2*n_basis + 1)

    This matches :class:`FourierSin2Pulse` channel-by-channel, i.e. each control
    channel is parameterized by one DC component, Fourier amplitudes, and phases,
    rather than separate sine/cosine amplitudes.
    """

    def __init__(self, Tf: float, n_basis: int = 3, n_channels: int = 2):
        self.Tf = Tf
        self.n_basis = n_basis
        self._n_channels = n_channels

    def __call__(self, params: jnp.ndarray, ts: jnp.ndarray) -> jnp.ndarray:
        """
        Generate multi-channel pulse waveforms.

        Parameters
        ----------
        params : jnp.ndarray
            Control parameters, shape (n_channels * (2*n_basis + 1),)
        ts : jnp.ndarray
            Time points, shape (Nt+1,)

        Returns
        -------
        jnp.ndarray
            Control pulses, shape (n_channels, Nt+1)
        """
        w0_ts = 2.0 * jnp.pi / self.Tf * ts
        envelope = jnp.sin(jnp.pi / self.Tf * ts)

        params_per_channel = 2 * self.n_basis + 1
        channels = []

        for ch in range(self._n_channels):
            start_idx = ch * params_per_channel
            end_idx = (ch + 1) * params_per_channel
            ch_params = params[start_idx:end_idx]

            # Extract channel parameters
            dc_ampl = ch_params[0]
            cos_ampl = ch_params[1 : self.n_basis + 1]
            phis = ch_params[self.n_basis + 1 :]

            # Compute modulation
            modulation = dc_ampl
            for i in range(self.n_basis):
                modulation = modulation + cos_ampl[i] * jnp.cos((i + 1.0) * w0_ts + phis[i])

            channels.append(envelope * modulation)

        return jnp.array(channels)

    @property
    def n_params(self) -> int:
        return self._n_channels * (2 * self.n_basis + 1)

    @property
    def n_channels(self) -> int:
        return self._n_channels
