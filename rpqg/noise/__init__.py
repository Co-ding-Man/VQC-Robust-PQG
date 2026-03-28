"""
Noise modeling module for quantum control.

This module provides tools for:
- Power spectral density (PSD) function definitions
- Noise sample generation
- Filter function calculations for robust quantum control
"""

# NOTE:
# Filter-function computations are implemented in the **new** unified module
# `rpqg.filter_function`. We re-export them here for convenience.
from ..filter_function import (
    calcu_psd_Hc,
    calcu_psd_Vns,
    calcu_psd_Vns_Hc,
    calcu_robust_infide_Hc,
    calcu_robust_infide_Vns,
    calcu_robust_infide_Vns_Hc,
)
from .psd import (
    lorentzian_multi_psd,
    lorentzian_psd,
    normalize_psd,
    pink_noise_psd,
    pink_noise_with_limit_psd,
    white_noise_psd,
    white_noise_with_limit_psd,
)
from .samples import (
    generate_noise_batch,
    generate_noise_from_psd,
    generate_noise_multi_channel,
    generate_noise_trigonometric,
)

__all__ = [
    # PSD functions
    "lorentzian_psd",
    "lorentzian_multi_psd",
    "white_noise_psd",
    "white_noise_with_limit_psd",
    "pink_noise_psd",
    "pink_noise_with_limit_psd",
    "normalize_psd",
    # Noise generation
    "generate_noise_from_psd",
    "generate_noise_trigonometric",
    "generate_noise_batch",
    "generate_noise_multi_channel",
    # Filter function
    "calcu_psd_Hc",
    "calcu_psd_Vns",
    "calcu_psd_Vns_Hc",
    "calcu_robust_infide_Hc",
    "calcu_robust_infide_Vns",
    "calcu_robust_infide_Vns_Hc",
]
