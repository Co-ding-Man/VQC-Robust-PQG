"""
Core module for quantum control primitives.

This module provides fundamental building blocks for quantum control:
- Physical constants (Pauli matrices)
- Quantum gates
- Pulse parameterization schemes
"""

from .constants import (
    I2,
    PAULI_MATRICES,
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    I,
    ZERO_2x2,
    get_pauli,
    sx,
    sy,
    sz,
)
from .gates import (
    Rx,
    Ry,
    Rz,
    rotation_gate,
)
from .pulse import (
    FourierSin2Pulse,
    FourierSinSqPulse,
    MultiChannelFourierPulse,
    PulseParameterization,
)

__all__ = [
    # Constants
    "ZERO_2x2",
    "I",
    "I2",
    "PAULI_X",
    "PAULI_Y",
    "PAULI_Z",
    "sx",
    "sy",
    "sz",
    "PAULI_MATRICES",
    "get_pauli",
    # Gates
    "Rx",
    "Ry",
    "Rz",
    "rotation_gate",
    # Pulse
    "PulseParameterization",
    "FourierSin2Pulse",
    "FourierSinSqPulse",
    "MultiChannelFourierPulse",
]
