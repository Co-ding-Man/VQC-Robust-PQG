"""
Visualization module for quantum control.

This module provides tools for visualizing:
- Fidelity landscapes (heatmaps, contours, curves)
- Pulse waveforms and comparisons
- Parameter evolution over rotation angles
- Filter functions and power spectral densities
"""

from .filter_function import (
    plot_ff_comparison,
    plot_ff_with_psd,
    plot_filter_function,
    plot_pulse_and_ff,
    plot_robust_infidelity_breakdown,
)
from .landscape import (
    plot_fidelity_curves,
    plot_fidelity_heatmap,
    plot_infidelity_heatmap,
    plot_landscape_summary,
    plot_method_comparison,
)
from .params import (
    DEFAULT_PARAM_NAMES,
    plot_amplitude_phase_dual_axis,
    plot_amplitude_phase_separate,
    plot_param_comparison,
    plot_params_vs_angle,
    plot_single_param,
)
from .pulse import (
    plot_pulse_comparison,
    plot_pulse_family,
    plot_pulse_multi_panel,
    plot_pulse_waveform,
    plot_pulse_with_area,
)

__all__ = [
    # Landscape
    "plot_fidelity_heatmap",
    "plot_infidelity_heatmap",
    "plot_fidelity_curves",
    "plot_method_comparison",
    "plot_landscape_summary",
    # Pulse
    "plot_pulse_waveform",
    "plot_pulse_comparison",
    "plot_pulse_family",
    "plot_pulse_multi_panel",
    "plot_pulse_with_area",
    # Parameters
    "DEFAULT_PARAM_NAMES",
    "plot_params_vs_angle",
    "plot_amplitude_phase_separate",
    "plot_amplitude_phase_dual_axis",
    "plot_single_param",
    "plot_param_comparison",
    # Filter function
    "plot_filter_function",
    "plot_ff_comparison",
    "plot_ff_with_psd",
    "plot_pulse_and_ff",
    "plot_robust_infidelity_breakdown",
]
