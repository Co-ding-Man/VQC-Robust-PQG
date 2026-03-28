"""
Hyperparameter configuration and search space definitions.

超参数配置与搜索空间定义。
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np


@dataclass
class SearchSpace:
    """
    Definition of a hyperparameter search space.

    超参数搜索空间定义。

    Parameters
    ----------
    name : str
        Parameter name.
    param_type : str
        Type: 'float', 'int', 'categorical', 'log_float'.
    low : float, optional
        Lower bound for numerical parameters.
    high : float, optional
        Upper bound for numerical parameters.
    choices : list, optional
        List of choices for categorical parameters.
    default : Any, optional
        Default value.
    n_grid : int, optional
        Number of grid points for grid search.

    Examples
    --------
    >>> lr_space = SearchSpace("lr_init", "log_float", low=1e-5, high=1e-1)
    >>> optimizer_space = SearchSpace("optimizer", "categorical",
    ...                               choices=["adam", "sgd", "rmsprop"])
    """

    name: str
    param_type: Literal["float", "int", "categorical", "log_float"]
    low: Optional[float] = None
    high: Optional[float] = None
    choices: Optional[List[Any]] = None
    default: Optional[Any] = None
    n_grid: int = 5  # For grid search

    def __post_init__(self):
        if self.param_type in ("float", "int", "log_float"):
            if self.low is None or self.high is None:
                raise ValueError(f"low and high must be specified for {self.param_type}")
            if self.low >= self.high:
                raise ValueError("low must be less than high")
        elif self.param_type == "categorical":
            if not self.choices:
                raise ValueError("choices must be specified for categorical")

    def sample_random(self, rng: np.random.Generator) -> Any:
        """Sample a random value from this search space."""
        if self.param_type == "float":
            return rng.uniform(self.low, self.high)
        elif self.param_type == "log_float":
            log_low = np.log10(self.low)
            log_high = np.log10(self.high)
            return 10 ** rng.uniform(log_low, log_high)
        elif self.param_type == "int":
            return rng.integers(int(self.low), int(self.high) + 1)
        elif self.param_type == "categorical":
            return rng.choice(self.choices)

    def get_grid_values(self) -> List[Any]:
        """Get grid values for this search space."""
        if self.param_type == "float":
            return np.linspace(self.low, self.high, self.n_grid).tolist()
        elif self.param_type == "log_float":
            return np.logspace(np.log10(self.low), np.log10(self.high), self.n_grid).tolist()
        elif self.param_type == "int":
            return list(
                range(
                    int(self.low),
                    int(self.high) + 1,
                    max(1, (int(self.high) - int(self.low)) // (self.n_grid - 1)),
                )
            )
        elif self.param_type == "categorical":
            return list(self.choices)

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "name": self.name,
            "param_type": self.param_type,
            "low": self.low,
            "high": self.high,
            "choices": self.choices,
            "default": self.default,
            "n_grid": self.n_grid,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "SearchSpace":
        """Create from dictionary."""
        return cls(**d)


@dataclass
class HyperConfig:
    """
    Hyperparameter optimization configuration.

    超参数优化配置。

    Parameters
    ----------
    search_spaces : List[SearchSpace]
        List of hyperparameter search spaces.
    objective : str
        Objective to optimize: 'minimize' or 'maximize'.
    n_trials : int
        Number of trials for random/Bayesian search.
    n_jobs : int
        Number of parallel jobs (-1 for all CPUs).
    timeout : float, optional
        Maximum time in seconds.
    seed_list : List[int], optional
        List of seeds for sensitivity analysis.

    Attributes
    ----------
    optimization_params : List[SearchSpace]
        Parameters for optimization algorithm.
    loss_weight_params : List[SearchSpace]
        Parameters for loss function weights.
    pulse_params : List[SearchSpace]
        Parameters for pulse parameterization.
    noise_params : List[SearchSpace]
        Parameters for noise PSD.
    seed_params : List[SearchSpace]
        Seed parameters for reproducibility.
    """

    search_spaces: List[SearchSpace] = field(default_factory=list)
    objective: Literal["minimize", "maximize"] = "minimize"
    n_trials: int = 100
    n_jobs: int = 1
    timeout: Optional[float] = None
    seed_list: List[int] = field(default_factory=lambda: list(range(10)))

    # Predefined parameter groups
    optimization_params: List[SearchSpace] = field(default_factory=list)
    loss_weight_params: List[SearchSpace] = field(default_factory=list)
    pulse_params: List[SearchSpace] = field(default_factory=list)
    noise_params: List[SearchSpace] = field(default_factory=list)
    seed_params: List[SearchSpace] = field(default_factory=list)

    def __post_init__(self):
        # Combine all parameter groups
        all_spaces = (
            self.optimization_params
            + self.loss_weight_params
            + self.pulse_params
            + self.noise_params
            + self.seed_params
        )
        if all_spaces and not self.search_spaces:
            self.search_spaces = all_spaces

    @classmethod
    def default_robust_pulse(cls) -> "HyperConfig":
        """
        Create default configuration for robust pulse optimization.

        创建用于鲁棒脉冲优化的默认配置。
        """
        return cls(
            optimization_params=[
                SearchSpace("lr_init", "log_float", low=1e-5, high=1e-2, default=1e-3),
                SearchSpace("lr_decay", "float", low=0.99, high=0.9999, default=0.999),
                SearchSpace("iterations", "int", low=500, high=3000, default=1500),
            ],
            loss_weight_params=[
                SearchSpace("alpha", "log_float", low=1e-6, high=1e-2, default=1e-4),
                SearchSpace("beta", "log_float", low=1e-6, high=1e-2, default=1e-4),
                SearchSpace("gamma", "log_float", low=1e-4, high=1e-1, default=3e-2),
            ],
            pulse_params=[
                SearchSpace("N_BASIS", "int", low=2, high=6, default=3),
                SearchSpace("Nt", "categorical", choices=[200, 300, 500, 800, 1000], default=500),
            ],
            seed_params=[
                SearchSpace("noise_seed", "int", low=0, high=99999, default=42),
                SearchSpace("optim_seed", "int", low=0, high=99999, default=0),
            ],
            n_trials=100,
        )

    @classmethod
    def sensitivity_analysis(cls, n_seeds: int = 50) -> "HyperConfig":
        """
        Create configuration for sensitivity analysis with seed sweeps.

        创建用于灵敏度分析（种子扫描）的配置。
        """
        return cls(
            seed_params=[
                SearchSpace("noise_seed", "int", low=0, high=n_seeds - 1, n_grid=n_seeds),
                SearchSpace("optim_seed", "int", low=0, high=n_seeds - 1, n_grid=n_seeds),
            ],
            seed_list=list(range(n_seeds)),
            n_trials=n_seeds * n_seeds,  # Full grid
        )

    def get_param_names(self) -> List[str]:
        """Get all parameter names."""
        return [sp.name for sp in self.search_spaces]

    def get_param_by_name(self, name: str) -> Optional[SearchSpace]:
        """Get search space by parameter name."""
        for sp in self.search_spaces:
            if sp.name == name:
                return sp
        return None

    def get_defaults(self) -> Dict[str, Any]:
        """Get default values for all parameters."""
        return {sp.name: sp.default for sp in self.search_spaces if sp.default is not None}

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "search_spaces": [sp.to_dict() for sp in self.search_spaces],
            "objective": self.objective,
            "n_trials": self.n_trials,
            "n_jobs": self.n_jobs,
            "timeout": self.timeout,
            "seed_list": self.seed_list,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "HyperConfig":
        """Create from dictionary."""
        d = d.copy()
        d["search_spaces"] = [SearchSpace.from_dict(sp) for sp in d.get("search_spaces", [])]
        return cls(**d)

    def save(self, path: Union[str, Path]) -> None:
        """Save configuration to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "HyperConfig":
        """Load configuration from JSON file."""
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# Predefined search spaces for common use cases
COMMON_SEARCH_SPACES = {
    # Optimization parameters
    "lr_init": SearchSpace("lr_init", "log_float", low=1e-5, high=1e-1, default=1e-3),
    "lr_decay": SearchSpace("lr_decay", "float", low=0.98, high=0.9999, default=0.999),
    "iterations": SearchSpace("iterations", "int", low=500, high=5000, default=1500),
    # Loss weights
    "alpha": SearchSpace("alpha", "log_float", low=1e-7, high=1e-1, default=1e-4),
    "beta": SearchSpace("beta", "log_float", low=1e-7, high=1e-1, default=1e-4),
    "gamma": SearchSpace("gamma", "log_float", low=1e-5, high=1.0, default=3e-2),
    # Pulse parameterization
    "N_BASIS": SearchSpace("N_BASIS", "int", low=1, high=10, default=3),
    "Nt": SearchSpace("Nt", "int", low=100, high=2000, default=500),
    "Tf": SearchSpace("Tf", "float", low=10.0, high=200.0, default=50.0),
    # Seeds
    "noise_seed": SearchSpace("noise_seed", "int", low=0, high=99999, default=42),
    "optim_seed": SearchSpace("optim_seed", "int", low=0, high=99999, default=0),
    "init_seed": SearchSpace("init_seed", "int", low=0, high=99999, default=0),
}
