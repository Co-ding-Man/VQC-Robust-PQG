"""Single-qubit reference model package.

Keep this package init lightweight so callers that only need a subset of the
reference functionality do not eagerly import JAX-backed modules at import time.
"""

__all__ = [
    "assets",
    "baseline",
    "dataset_generation",
    "exact_cost",
    "model_config",
    "pulse_math",
    "pulse_model",
]
