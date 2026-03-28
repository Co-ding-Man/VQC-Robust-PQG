"""
Noise sample generation utilities.

This module provides functions for generating time-domain noise samples
from power spectral density (PSD) specifications.
"""

from typing import Callable, List, Optional, Tuple, Union

import numpy as np

__all__ = [
    "generate_noise_from_psd",
    "generate_noise_trigonometric",
    "generate_noise_batch",
    "generate_noise_multi_channel",
]


def generate_noise_from_psd(
    target_psd_func: Callable,
    freqs: np.ndarray,
    freq_scale: int,
    fs: float,
    duration: float,
    nfft: Optional[int] = None,
    seed: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate real-valued noise signal from a custom PSD using FFT-based method.

    Parameters
    ----------
    target_psd_func : Callable
        Target PSD function. Takes frequency array (rad/s) and returns PSD values.
    freqs : np.ndarray
        Frequency array (rad/s) for PSD evaluation.
    freq_scale : int
        Frequency scaling factor for adjusting frequency resolution.
    fs : float
        Sampling frequency (Hz).
    duration : float
        Signal duration (seconds).
    nfft : int, optional
        FFT length. Default is ``n_samples * freq_scale``.
    seed : int, optional
        Random seed for reproducibility. Default is 42.

    Returns
    -------
    t : np.ndarray
        Time array (seconds).
    x : np.ndarray
        Full generated signal.
    noise : np.ndarray
        Truncated noise signal matching the requested duration.

    Notes
    -----
    This method generates noise by:
    1. Computing target PSD at specified frequencies
    2. Converting PSD to amplitude spectrum
    3. Adding random phases
    4. Inverse FFT to get time-domain signal
    """
    if seed is not None:
        np.random.seed(seed)

    # Build time and frequency domain parameters
    n_samples = int(fs * duration)
    nfft = n_samples * int(freq_scale) if nfft is None else nfft

    # Time axis
    t = np.arange(n_samples) / fs

    # Compute target PSD at corresponding frequency points
    valid = freqs > 0
    psd_target = target_psd_func(freqs)
    psd_target[valid] = target_psd_func(freqs[valid])
    psd_target[~valid] = 0  # Set invalid frequencies (e.g., f=0) to 0

    # Build spectrum magnitude (considering Parseval's theorem normalization)
    spectrum_magnitude = np.sqrt(psd_target * nfft * fs / 2)

    # Generate random phases and construct complex spectrum
    random_phases = np.random.uniform(0, 2 * np.pi, len(freqs) - 2)

    # Construct complex spectrum (rfft format)
    spectrum = np.zeros_like(spectrum_magnitude, dtype=complex)
    spectrum[0] = spectrum_magnitude[0]  # DC component (real)
    if nfft % 2 == 0:
        spectrum[-1] = spectrum_magnitude[-1]  # Nyquist component (real)
        spectrum[1:-1] = spectrum_magnitude[1:-1] * np.exp(1j * random_phases)
    else:
        spectrum[1:] = spectrum_magnitude[1:] * np.exp(1j * random_phases)

    # Inverse FFT to get time-domain signal
    x = np.fft.irfft(spectrum, n=nfft)

    # Truncate to actual duration
    noise = x[:n_samples]

    return t, x, noise


def generate_noise_trigonometric(
    target_psd_func: Callable,
    freq_range: Tuple[float, float],
    fs: float,
    duration: float,
    num_freqs: int = 1000,
    seed: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate noise signal using direct trigonometric synthesis (no FFT).

    This method directly synthesizes noise using the formula:

    .. math::
        \\beta(t) = \\sum_i F_i \\cos(\\omega_i t + \\phi_i)

    where:
    - :math:`F_i^2 = \\int_{\\omega_i - \\Delta\\omega/2}^{\\omega_i + \\Delta\\omega/2} S(\\omega) d\\omega`
    - :math:`\\phi_i \\sim \\text{Uniform}[0, 2\\pi]`

    Parameters
    ----------
    target_psd_func : Callable
        Target (normalized) PSD function. Takes angular frequency (rad/s)
        and returns PSD values.
    freq_range : tuple of float
        Frequency range (ω_min, ω_max) in rad/s.
    fs : float
        Sampling frequency (Hz).
    duration : float
        Signal duration (seconds).
    num_freqs : int, optional
        Number of discrete frequency components. Default is 1000.
    seed : int, optional
        Random seed for reproducibility. Default is 42.

    Returns
    -------
    t : np.ndarray
        Time array (seconds), shape (n_samples + 1,).
    noise : np.ndarray
        Generated noise signal, shape (n_samples + 1,).

    Examples
    --------
    >>> from rpqg.noise.psd import lorentzian_psd, normalize_psd
    >>> psd = lorentzian_psd(sigma=0.5, gamma=1.0)
    >>> psd_norm = normalize_psd(psd, freq_range=(0.1, 100))
    >>> t, noise = generate_noise_trigonometric(psd_norm, (0.1, 100), fs=100, duration=10)

    Notes
    -----
    This method is more physically intuitive than FFT-based methods and
    provides better control over the frequency content, but is slower
    for large num_freqs.
    """
    if seed is not None:
        np.random.seed(seed)

    # Build time axis
    n_samples = int(fs * duration)
    t = np.linspace(0, duration, n_samples + 1, endpoint=True)

    # Generate discrete frequency points (uniformly distributed in freq_range)
    omega_min, omega_max = freq_range
    edges = np.linspace(omega_min, omega_max, num_freqs + 1, endpoint=True)
    delta_omega = edges[1] - edges[0]

    # Compute amplitude F_i for each frequency (using trapezoidal integration)
    psd_edges = target_psd_func(edges)
    integrals = 0.5 * (psd_edges[:-1] + psd_edges[1:]) * delta_omega
    F_squared = np.maximum(integrals, 0.0)
    F_i = np.sqrt(F_squared)

    # Use center frequency of each interval
    omegas = 0.5 * (edges[:-1] + edges[1:])

    # Generate random phases φ_i ~ Uniform[0, 2π]
    phi_i = np.random.uniform(0, 2 * np.pi, num_freqs)

    # Synthesize noise: β(t) = Σ F_i * cos(ω_i * t + φ_i)
    noise = np.zeros(n_samples + 1)
    for i in range(num_freqs):
        noise += F_i[i] * np.cos(omegas[i] * t + phi_i[i])

    return t, noise


def generate_noise_batch(
    target_psd_func: Callable,
    freq_range: Tuple[float, float],
    fs: float,
    duration: float,
    num_samples: int,
    num_freqs: int = 1000,
    seed: Optional[int] = 42,
    normalize_rms: bool = True,
) -> np.ndarray:
    """
    Generate a batch of independent noise samples.

    Parameters
    ----------
    target_psd_func : Callable
        Target (normalized) PSD function.
    freq_range : tuple of float
        Frequency range (ω_min, ω_max) in rad/s.
    fs : float
        Sampling frequency (Hz).
    duration : float
        Signal duration (seconds).
    num_samples : int
        Number of independent noise samples to generate.
    num_freqs : int, optional
        Number of discrete frequency components. Default is 1000.
    seed : int, optional
        Base random seed. Each sample uses seed + 10*i. Default is 42.
    normalize_rms : bool, optional
        If True, normalize samples so average RMS equals 1. Default is True.

    Returns
    -------
    np.ndarray
        Noise samples array, shape (num_samples, n_time_points).

    Examples
    --------
    >>> from rpqg.noise.psd import lorentzian_psd, normalize_psd
    >>> psd = lorentzian_psd(sigma=1.0, gamma=0.01)
    >>> psd_norm = normalize_psd(psd, freq_range=(0.01, 10))
    >>> samples = generate_noise_batch(psd_norm, (0.01, 10), fs=100, duration=5, num_samples=100)
    >>> samples.shape
    (100, 501)
    """
    noise_samples = []

    for i in range(num_samples):
        sample_seed = seed + 10 * i if seed is not None else None
        _, noise = generate_noise_trigonometric(
            target_psd_func,
            freq_range,
            fs,
            duration,
            num_freqs,
            seed=sample_seed,
        )
        noise_samples.append(noise)

    noise_samples = np.array(noise_samples)

    if normalize_rms:
        rms_values = np.sqrt(np.mean(noise_samples**2, axis=1))
        mean_rms = np.mean(rms_values)
        if mean_rms > 0:
            noise_samples = noise_samples / mean_rms

    return noise_samples


def generate_noise_multi_channel(
    psd_funcs: Union[Callable, List[Callable]],
    freq_range: Tuple[float, float],
    fs: float,
    duration: float,
    n_samples: int = 1,
    num_freqs: int = 1000,
    seed: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate batched noise samples for single or multiple noise channels.

    This function extends `generate_noise_trigonometric` to support:
    1. Multiple noise channels with independent PSDs
    2. Batch sample generation for Monte Carlo simulations

    Each noise channel and each sample is generated with a unique random seed
    to ensure statistical independence.

    Parameters
    ----------
    psd_funcs : Callable or List[Callable]
        Single PSD function or list of PSD functions (one per noise channel).
        Each function should accept angular frequency array and return PSD values.
    freq_range : Tuple[float, float]
        Frequency range (ω_min, ω_max) in rad/s.
    fs : float
        Sampling frequency in Hz.
    duration : float
        Signal duration in seconds.
    n_samples : int, optional
        Number of noise samples to generate. Default is 1.
    num_freqs : int, optional
        Number of discrete frequency components. Default is 1000.
    seed : int, optional
        Random seed for reproducibility. Default is 42.

    Returns
    -------
    t : np.ndarray
        Time array, shape (Nt+1,).
    noise_batch : np.ndarray
        Batched noise samples:
        - Single channel: shape (n_samples, Nt+1)
        - Multi-channel: shape (n_samples, n_noise, Nt+1)

    Examples
    --------
    >>> from rpqg.noise import lorentzian_psd, normalize_psd, generate_noise_multi_channel

    >>> # Single channel, multiple samples (for Monte Carlo)
    >>> psd = lorentzian_psd(sigma=0.5, gamma=1.0)
    >>> psd_norm = normalize_psd(psd, freq_range=(0.01, 10))
    >>> t, noise = generate_noise_multi_channel(psd_norm, (0.01, 10), fs=100, duration=1.0, n_samples=100)
    >>> noise.shape
    (100, 101)

    >>> # Multiple channels (e.g., σy and σz noise)
    >>> psd_y = lorentzian_psd(sigma=0.5, gamma=1.0)
    >>> psd_z = lorentzian_psd(sigma=1.0, gamma=0.5)
    >>> psd_y_norm = normalize_psd(psd_y, freq_range=(0.01, 10))
    >>> psd_z_norm = normalize_psd(psd_z, freq_range=(0.01, 10))
    >>> t, noise = generate_noise_multi_channel([psd_y_norm, psd_z_norm], (0.01, 10), fs=100, duration=1.0, n_samples=50)
    >>> noise.shape
    (50, 2, 101)

    See Also
    --------
    generate_noise_trigonometric : Single-sample noise generation.
    generate_noise_batch : Batch generation for single channel.

    Notes
    -----
    The random seed strategy ensures:
    - Different samples are statistically independent
    - Different channels within the same sample are statistically independent
    - Results are reproducible given the same seed

    Seed for sample i, channel j: base_seed + i * 10000 + j * 100
    """
    # Normalize input to list
    if callable(psd_funcs):
        psd_funcs = [psd_funcs]

    n_noise = len(psd_funcs)
    rng = np.random.default_rng(seed)

    # Generate one sample to get time array length
    t_sample, _ = generate_noise_trigonometric(
        psd_funcs[0], freq_range, fs, duration, num_freqs, seed=0
    )
    n_time = len(t_sample)

    # Allocate output array
    noise_batch = np.zeros((n_samples, n_noise, n_time), dtype=np.float64)

    # Generate samples
    for sample_idx in range(n_samples):
        # Generate a base seed for this sample
        if seed is not None:
            base_seed = seed + sample_idx * 10000
        else:
            base_seed = rng.integers(0, 2**31)

        for ch_idx, psd_func in enumerate(psd_funcs):
            # Ensure different seeds for different channels
            ch_seed = base_seed + ch_idx * 100
            _, noise = generate_noise_trigonometric(
                psd_func, freq_range, fs, duration, num_freqs, seed=ch_seed
            )
            noise_batch[sample_idx, ch_idx, :] = noise

    # Squeeze single-channel dimension for backward compatibility
    if n_noise == 1:
        noise_batch = noise_batch[:, 0, :]  # (n_samples, Nt+1)

    return t_sample, noise_batch
