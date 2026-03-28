"""
Single-qubit robust pulse optimization example.

This module demonstrates robust quantum gate pulse optimization for a single
control channel with a single noise source, using the Fourier-basis pulse
parameterization and filter function method.

Workflow:
    1. optimize_initial.py - Find optimal π-pulse parameters
    2. generate_pulse_family.py - Generate pulses from π to 2π
    3. validate_pulses.py - Validate with Monte Carlo simulation
    4. analyze_filter_function.py - Frequency-domain analysis
    5. visualize.py / visualize_anime.py - Interactive visualization
"""

from . import config
from .pulse import RobustPulseGenerator, benchmark_pulse, circ_pulse

__all__ = ["config", "RobustPulseGenerator", "circ_pulse", "benchmark_pulse"]
