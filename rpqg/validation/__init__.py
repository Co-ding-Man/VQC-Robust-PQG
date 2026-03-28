"""
Validation module for quantum control pulse evaluation.

This module provides tools for:
- Noisy quantum evolution simulation
- Fidelity computation (gate fidelity by default; state fidelity helper retained)
- Fidelity landscape generation over parameter sweeps
- Input validation utilities
"""

from .evolution import (
    create_hamiltonian_fn,
    evolve_batch,
    evolve_step,
    evolve_unitary_batch,
    evolve_unitary_with_noise,
    evolve_with_noise,
)
from .fidelity import (
    compute_average_fidelity,
    compute_average_gate_fidelity,
    compute_fidelity_statistics,
    compute_single_fidelity,
    create_fidelity_function,
    gate_fidelity,
    process_fidelity,
    state_fidelity,
)
from .landscape import (
    compare_pulse_methods,
    generate_fidelity_landscape,
    generate_noise_sweep,
    interpolate_params,
    load_landscape_results,
    save_landscape_results,
)
from .validators import (
    ValidationError,
    validate_array_shape,
    validate_control_pulse,
    validate_density_matrix,
    validate_dynamics_config,
    validate_hermitian,
    validate_noise_samples,
    validate_positive,
    validate_range,
)

__all__ = [
    # Evolution
    "create_hamiltonian_fn",
    "evolve_step",
    "evolve_with_noise",
    "evolve_unitary_with_noise",
    "evolve_batch",
    "evolve_unitary_batch",
    # Fidelity
    "state_fidelity",
    "gate_fidelity",
    "process_fidelity",
    "compute_single_fidelity",
    "compute_average_fidelity",
    "compute_average_gate_fidelity",
    "compute_fidelity_statistics",
    "create_fidelity_function",
    # Landscape
    "interpolate_params",
    "generate_fidelity_landscape",
    "generate_noise_sweep",
    "compare_pulse_methods",
    "save_landscape_results",
    "load_landscape_results",
    # Validators
    "ValidationError",
    "validate_array_shape",
    "validate_positive",
    "validate_range",
    "validate_dynamics_config",
    "validate_noise_samples",
    "validate_control_pulse",
    "validate_hermitian",
    "validate_density_matrix",
]
