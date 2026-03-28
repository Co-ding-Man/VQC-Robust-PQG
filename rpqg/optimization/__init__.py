"""
Optimization module for robust pulse design.

This module provides loss functions and optimization utilities
for designing noise-robust quantum control pulses.
"""

from .loss import (
    amplitude_penalty,
    create_loss_function,
    create_loss_function_v2,
    gate_fidelity_loss,
    pulse_area_loss,
    robust_pulse_loss,
    robust_pulse_loss_v2,
    smoothness_penalty,
)

__all__ = [
    # Original API (single-channel, pulse area constraint)
    "robust_pulse_loss",
    "create_loss_function",
    # V2 API (multi-channel, gate fidelity constraint)
    "robust_pulse_loss_v2",
    "create_loss_function_v2",
    # Individual loss components
    "smoothness_penalty",
    "amplitude_penalty",
    "pulse_area_loss",
    "gate_fidelity_loss",
]
