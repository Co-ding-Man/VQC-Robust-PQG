"""Oracle interfaces and concrete implementations."""

from typing import TYPE_CHECKING

from .cost_provider import CostGradientProvider
from .surrogate_cost import SurrogateCostProvider
from .theta_oracle import ThetaOracle

if TYPE_CHECKING:
    from .exact_psd_cost import ExactPsdCostProvider
    from .pulse_area_theta import PulseAreaThetaOracle


def __getattr__(name: str):
    if name == "ExactPsdCostProvider":
        from .exact_psd_cost import ExactPsdCostProvider

        return ExactPsdCostProvider
    if name == "PulseAreaThetaOracle":
        from .pulse_area_theta import PulseAreaThetaOracle

        return PulseAreaThetaOracle
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CostGradientProvider",
    "ExactPsdCostProvider",
    "PulseAreaThetaOracle",
    "SurrogateCostProvider",
    "ThetaOracle",
]
