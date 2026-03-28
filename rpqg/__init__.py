"""
Robust-PQG: Robust Parametric Quantum Gates

A JAX-based library for optimizing quantum control pulses that are robust
against time-varying stochastic noise.

Modules
-------
core
    Fundamental quantum computing primitives (gates, constants, pulse parameterization)
noise
    Noise modeling tools (PSD functions, sample generation, filter functions)
optimization
    Loss functions and optimization utilities for robust pulse design
validation
    Tools for evaluating pulse performance (noisy evolution, fidelity, landscapes)
visualization
    Plotting utilities for pulses, filter functions, and fidelity landscapes

Basic Usage
-----------
>>> import rpqg
>>> from rpqg.core import sx, sz, Rx, FourierSin2Pulse
>>> from rpqg.noise import lorentzian_psd, normalize_psd, calcu_robust_infide_Vns
>>> from rpqg.optimization import create_loss_function
>>> from rpqg.validation import compute_average_fidelity, generate_fidelity_landscape
>>> from rpqg.visualization import plot_fidelity_heatmap, plot_pulse_comparison

For backward compatibility, the following are also available directly:

>>> from rpqg import lorentzian_psd, calcu_robust_infide_Vns
"""

__version__ = "0.1.0"

# =============================================================================
# New modular API
# =============================================================================

# Keep old module references for `from rpqg import filter_function, noise_utils`
from . import (
    core,
    filter_function,
    hyperopt,
    monitoring,
    noise,
    noise_utils,
    optimization,
    validation,
    visualization,
)

# Re-export from filter_function (deprecated location)
from .filter_function import (
    FilterFunctionResult,
    RobustInfidelityResult,
    calcu_psd_Hc,
    calcu_psd_Vns,
    calcu_psd_Vns_Hc,
    calcu_robust_infide_Hc,
    calcu_robust_infide_Vns,
    calcu_robust_infide_Vns_Hc,
)

# =============================================================================
# Backward compatibility layer
# =============================================================================
# These imports maintain compatibility with existing code that uses:
#   from rpqg import lorentzian_psd
#   from rpqg.filter_function import calcu_robust_infide_Vns
#   from rpqg.noise_utils import generate_noise_trigonometric
# Re-export from noise_utils (deprecated location)
from .noise_utils import (
    generate_noise_from_psd,
    generate_noise_trigonometric,
    lorentzian_multi_psd,
    lorentzian_psd,
    normalize_psd,
    pink_noise_psd,
    pink_noise_with_limit_psd,
    white_noise_psd,
    white_noise_with_limit_psd,
)

# =============================================================================
# Public API
# =============================================================================

__all__ = [
    # Version
    "__version__",
    # New modules
    "core",
    "noise",
    "optimization",
    "validation",
    "visualization",
    "hyperopt",
    "monitoring",
    # Backward compatible: filter_function
    "filter_function",
    "calcu_psd_Hc",
    "calcu_psd_Vns",
    "calcu_psd_Vns_Hc",
    "calcu_robust_infide_Hc",
    "calcu_robust_infide_Vns",
    "calcu_robust_infide_Vns_Hc",
    # Backward compatible: noise_utils
    "noise_utils",
    "lorentzian_psd",
    "lorentzian_multi_psd",
    "white_noise_psd",
    "white_noise_with_limit_psd",
    "pink_noise_psd",
    "pink_noise_with_limit_psd",
    "generate_noise_from_psd",
    "generate_noise_trigonometric",
    "normalize_psd",
]
