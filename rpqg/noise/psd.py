"""
Power Spectral Density (PSD) functions for noise modeling.

This module provides various PSD function generators commonly used
in quantum control noise modeling.

All PSD functions are single-sided spectra using angular frequency (rad/s).
"""

from typing import Callable, Union

import numpy as np

__all__ = [
    "lorentzian_psd",
    "lorentzian_multi_psd",
    "white_noise_psd",
    "white_noise_with_limit_psd",
    "pink_noise_psd",
    "pink_noise_with_limit_psd",
    "normalize_psd",
]


# ============================================================================
# Lorentzian PSD
# ============================================================================


def lorentzian_psd(sigma: float, gamma: float, f0: float = 0.0) -> Callable:
    """
    Generate a Lorentzian power spectral density (PSD) function.

    The returned function computes the Lorentzian PSD:

    .. math::
        S(\\omega) = \\frac{2 \\sigma^2 \\gamma}{(\\omega - \\omega_0)^2 + \\gamma^2}

    Parameters
    ----------
    sigma : float
        Amplitude parameter (standard deviation) of the underlying noise process.
        Should be non-negative.
    gamma : float
        Half-width at half-maximum (HWHM) of the Lorentzian peak. Must be positive.
    f0 : float, optional
        Center frequency of the Lorentzian peak. Default is 0.0.

    Returns
    -------
    Callable
        A function ``psd_func(freqs)`` that accepts a scalar or array-like of
        frequencies and returns the PSD evaluated at those frequencies.

    Notes
    -----
    - The formula uses angular frequency ω. If working with regular frequency f,
      convert using ω = 2πf.
    - The integral of the Lorentzian PSD over all frequencies equals 2π·σ².

    Examples
    --------
    >>> psd = lorentzian_psd(sigma=0.5, gamma=1.0, f0=0.2)
    >>> freqs = np.linspace(-5, 5, 101)
    >>> S = psd(freqs)  # S has shape (101,)
    """

    def psd_func(freqs):
        return 2 * sigma**2 * gamma / ((freqs - f0) ** 2 + gamma**2)

    return psd_func


def lorentzian_multi_psd(
    peaks: list[Union[tuple[float, float, float], dict[str, float]]],
) -> Callable:
    """
    Create a PSD function that is a sum of multiple Lorentzian peaks.

    Parameters
    ----------
    peaks : list
        Each element can be either:
        - a tuple/list ``(sigma, gamma, f0)``
        - a dict with keys ``'sigma'``, ``'gamma'`` and optional ``'f0'`` (default 0.0)

    Returns
    -------
    Callable
        ``psd_func(freqs)`` that returns the summed Lorentzian PSD.

    Raises
    ------
    ValueError
        If sigma is negative or gamma is not positive.

    Examples
    --------
    >>> peaks = [(1.0, 0.1, 0.0), (0.5, 0.05, 10.0)]
    >>> psd = lorentzian_multi_psd(peaks)
    >>> S = psd(np.linspace(0, 20, 100))
    """
    parsed = []
    for p in peaks:
        if isinstance(p, dict):
            sigma = p.get("sigma")
            gamma = p.get("gamma")
            f0 = p.get("f0", 0.0)
        else:
            try:
                sigma, gamma, f0 = p
            except (TypeError, ValueError):
                raise ValueError(
                    "Each peak must be a (sigma, gamma, f0) tuple or a dict "
                    "with keys 'sigma', 'gamma', 'f0'."
                )
        if sigma is None or gamma is None:
            raise ValueError("sigma and gamma must be provided for each peak")
        if sigma < 0:
            raise ValueError("sigma must be non-negative")
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        parsed.append((float(sigma), float(gamma), float(f0)))

    def psd_func(freqs):
        freqs = np.asarray(freqs)
        S = np.zeros_like(freqs, dtype=float)
        for sigma, gamma, f0 in parsed:
            S += 2 * sigma**2 * gamma / ((freqs - f0) ** 2 + gamma**2)
        return S

    return psd_func


# ============================================================================
# White Noise PSD
# ============================================================================


def white_noise_psd(sigma: float) -> Callable:
    """
    Generate white noise power spectral density function.

    .. math::
        S(\\omega) = 2\\sigma^2

    Parameters
    ----------
    sigma : float
        Standard deviation of the noise process.

    Returns
    -------
    Callable
        PSD function.
    """

    def psd_func(freqs):
        return 2 * sigma**2 * np.ones_like(freqs)

    return psd_func


def white_noise_with_limit_psd(
    sigma: float, freq_low: float = 1e-3, freq_high: float = 1e3
) -> Callable:
    """
    Generate band-limited white noise PSD function.

    .. math::
        S(\\omega) = \\begin{cases}
            \\frac{2\\sigma^2}{\\omega_{high} - \\omega_{low}} & \\omega_{low} < \\omega < \\omega_{high} \\\\
            0 & \\text{otherwise}
        \\end{cases}

    Parameters
    ----------
    sigma : float
        Standard deviation of the noise process. Must be positive.
    freq_low : float, optional
        Lower cutoff frequency (rad/s). Default is 1e-3.
    freq_high : float, optional
        Upper cutoff frequency (rad/s). Default is 1e3.

    Returns
    -------
    Callable
        PSD function.

    Raises
    ------
    ValueError
        If frequency parameters are invalid or sigma is not positive.
    """
    if freq_low < 0 or freq_high < 0:
        raise ValueError("freq_low and freq_high must be non-negative")
    if freq_low >= freq_high:
        raise ValueError("freq_low must be less than freq_high")
    if sigma <= 0:
        raise ValueError("sigma must be positive")

    def psd_func(freqs):
        return np.where(
            (freqs > freq_low) & (freqs < freq_high),
            2 * sigma**2 / (freq_high - freq_low),
            0.0,
        )

    return psd_func


# ============================================================================
# Pink (1/f) Noise PSD
# ============================================================================


def pink_noise_psd(sigma: float, alpha: float = 1.0) -> Callable:
    """
    Generate 1/f^α noise power spectral density function.

    .. math::
        S(\\omega) = \\frac{2\\sigma^2}{\\omega^\\alpha}

    Parameters
    ----------
    sigma : float
        Amplitude parameter.
    alpha : float, optional
        Exponent of the frequency dependence. Default is 1.0 (pink noise).
        - α = 0: white noise
        - α = 1: pink noise (1/f)
        - α = 2: brown/red noise (1/f²)

    Returns
    -------
    Callable
        PSD function.

    Notes
    -----
    A small value (1e-10) is used at ω=0 to avoid division by zero.
    """

    def psd_func(freqs):
        freqs_safe = np.where(freqs == 0, 1e-10, freqs)
        return 2 * sigma**2 / (freqs_safe**alpha)

    return psd_func


def pink_noise_with_limit_psd(
    sigma: float, alpha: float = 1.0, freq_low: float = 1e-3, freq_high: float = 1e3
) -> Callable:
    """
    Generate band-limited 1/f^α noise PSD function.

    .. math::
        S(\\omega) = \\begin{cases}
            \\frac{2\\sigma^2}{\\omega^\\alpha} & \\omega_{low} < \\omega < \\omega_{high} \\\\
            0 & \\text{otherwise}
        \\end{cases}

    Parameters
    ----------
    sigma : float
        Amplitude parameter. Must be positive.
    alpha : float, optional
        Exponent of the frequency dependence. Default is 1.0.
    freq_low : float, optional
        Lower cutoff frequency (rad/s). Default is 1e-3.
    freq_high : float, optional
        Upper cutoff frequency (rad/s). Default is 1e3.

    Returns
    -------
    Callable
        PSD function.

    Raises
    ------
    ValueError
        If frequency parameters are invalid or sigma is not positive.

    Notes
    -----
    Band-limiting affects total power. Currently uses simple truncation.
    """
    if freq_low < 0 or freq_high < 0:
        raise ValueError("freq_low and freq_high must be non-negative")
    if freq_low >= freq_high:
        raise ValueError("freq_low must be less than freq_high")
    if sigma <= 0:
        raise ValueError("sigma must be positive")

    def psd_func(freqs):
        freqs_safe = np.where(freqs == 0, 1e-10, freqs)
        return np.where(
            (freqs > freq_low) & (freqs < freq_high),
            2 * sigma**2 / (freqs_safe**alpha),
            0.0,
        )

    return psd_func


# ============================================================================
# PSD Normalization
# ============================================================================


def normalize_psd(
    psd_func: Callable,
    freq_range: tuple[float, float] = (1e-6, 1e6),
    method: str = "numerical",
    **kwargs,
) -> Callable:
    """
    Normalize a PSD function so its integral over the specified frequency range equals 1.

    Parameters
    ----------
    psd_func : Callable
        PSD function to normalize. Takes frequencies (rad/s) and returns PSD values.
    freq_range : tuple of float, optional
        Integration range (ω_min, ω_max) in rad/s. Default is (1e-6, 1e6).
    method : str, optional
        Integration method:
        - ``'numerical'``: scipy.integrate.quad (most accurate)
        - ``'simpson'``: Simpson's rule
        - ``'trapz'``: Trapezoidal rule
        Default is ``'numerical'``.
    **kwargs
        Additional arguments:
        - For ``'numerical'``: ``limit``, ``epsabs``, ``epsrel`` (quad parameters)
        - For ``'simpson'``/``'trapz'``: ``num_points`` (default 10000)

    Returns
    -------
    Callable
        Normalized PSD function.

    Raises
    ------
    ValueError
        If integral is non-positive or freq_range is invalid.
    ImportError
        If scipy is required but not installed.

    Examples
    --------
    >>> psd = lorentzian_psd(sigma=1.0, gamma=0.1)
    >>> psd_norm = normalize_psd(psd, freq_range=(0.01, 100))
    >>> # Now integral of psd_norm over [0.01, 100] ≈ 1
    """
    omega_min, omega_max = freq_range

    if omega_min < 0:
        raise ValueError("freq_range must have non-negative frequencies")
    if omega_min >= omega_max:
        raise ValueError(
            "freq_range must be (omega_min, omega_max) with omega_min < omega_max"
        )

    # Compute integral
    if method == "numerical":
        try:
            from scipy.integrate import quad
        except ImportError:
            raise ImportError(
                "scipy is required for numerical integration. Install it with: pip install scipy"
            )

        quad_kwargs = {
            k: v for k, v in kwargs.items() if k in ["limit", "epsabs", "epsrel"]
        }
        if "limit" not in quad_kwargs:
            quad_kwargs["limit"] = 100

        integral, _ = quad(psd_func, omega_min, omega_max, **quad_kwargs)

    elif method in ["simpson", "trapz"]:
        num_points = kwargs.get("num_points", 10000)

        # Use log spacing for PSDs that may diverge at low frequencies
        if omega_min > 0:
            omegas = np.logspace(np.log10(omega_min), np.log10(omega_max), num_points)
        else:
            omegas = np.linspace(max(omega_min, 1e-10), omega_max, num_points)

        psd_values = psd_func(omegas)

        if method == "simpson":
            try:
                from scipy.integrate import simpson

                integral = simpson(psd_values, x=omegas)
            except ImportError:
                raise ImportError(
                    "scipy is required for Simpson integration. Install it with: pip install scipy"
                )
        else:  # trapz
            trapz_fn = getattr(np, "trapezoid", np.trapz)
            integral = trapz_fn(psd_values, x=omegas)
    else:
        raise ValueError(
            f"Unknown method '{method}'. Choose from 'numerical', 'simpson', 'trapz'."
        )

    # Ensure integral is scalar
    if isinstance(integral, np.ndarray):
        integral = float(integral.item())
    else:
        integral = float(integral)

    if integral <= 0:
        raise ValueError(
            f"Integral of PSD is {integral:.6e} (must be positive). "
            "Check your PSD function and freq_range."
        )

    # Create normalized PSD function
    normalization_factor = 1.0 / integral

    def psd_func_normalized(freqs):
        return psd_func(freqs) * normalization_factor

    return psd_func_normalized
