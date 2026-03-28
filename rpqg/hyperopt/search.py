"""
Hyperparameter search algorithms.

Implements multiple search strategies:
1. Grid Search - exhaustive search over parameter grid
2. Random Search - random sampling from search space
3. Optuna Search - Bayesian optimization with TPE

超参数搜索算法。

实现多种搜索策略：
1. 网格搜索 - 遍历参数网格
2. 随机搜索 - 从搜索空间随机采样
3. Optuna 搜索 - 使用 TPE 的贝叶斯优化
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import product
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .config import HyperConfig
from .utils import TrialLogger


@dataclass
class SearchResult:
    """
    Result of a hyperparameter search.

    超参数搜索结果。
    """

    best_params: Dict[str, Any]
    best_value: float
    all_params: List[Dict[str, Any]]
    all_values: List[float]
    all_aux_data: List[Dict[str, Any]]
    n_trials: int
    search_method: str

    def summary(self) -> str:
        """Generate a summary string."""
        lines = [
            f"Search Method: {self.search_method}",
            f"Total Trials: {self.n_trials}",
            f"Best Value: {self.best_value:.6e}",
            "Best Parameters:",
        ]
        for k, v in self.best_params.items():
            lines.append(f"  {k}: {v}")
        return "\n".join(lines)

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "best_params": self.best_params,
            "best_value": self.best_value,
            "all_params": self.all_params,
            "all_values": self.all_values,
            "all_aux_data": self.all_aux_data,
            "n_trials": self.n_trials,
            "search_method": self.search_method,
        }


class BaseSearcher(ABC):
    """
    Abstract base class for hyperparameter searchers.

    超参数搜索器的抽象基类。
    """

    def __init__(
        self,
        config: HyperConfig,
        objective_fn: Callable[[Dict[str, Any]], Tuple[float, Dict]],
        logger: Optional[TrialLogger] = None,
        verbose: bool = True,
    ):
        """
        Initialize searcher.

        Parameters
        ----------
        config : HyperConfig
            Search configuration.
        objective_fn : callable
            Objective function with signature:
            objective_fn(params: dict) -> (value: float, aux_data: dict)
        logger : TrialLogger, optional
            Trial logger.
        verbose : bool
            Print progress.
        """
        self.config = config
        self.objective_fn = objective_fn
        self.logger = logger
        self.verbose = verbose

        self.trials: List[Dict] = []
        self.best_value = float("inf") if config.objective == "minimize" else float("-inf")
        self.best_params = None

    @abstractmethod
    def search(self) -> SearchResult:
        """Run the search and return results."""
        pass

    def _is_better(self, value: float) -> bool:
        """Check if value is better than current best."""
        if self.config.objective == "minimize":
            return value < self.best_value
        else:
            return value > self.best_value

    def _evaluate(self, params: Dict[str, Any], trial_id: int) -> Tuple[float, Dict]:
        """Evaluate objective function with logging."""
        try:
            value, aux_data = self.objective_fn(params)
            status = "completed"
        except Exception as e:
            value = float("inf") if self.config.objective == "minimize" else float("-inf")
            aux_data = {"error": str(e)}
            status = "failed"

        # Update best
        if status == "completed" and self._is_better(value):
            self.best_value = value
            self.best_params = params.copy()

        # Log
        if self.logger:
            self.logger.log_trial(trial_id, params, value, aux_data, status)

        self.trials.append(
            {
                "trial_id": trial_id,
                "params": params,
                "value": value,
                "aux_data": aux_data,
                "status": status,
            }
        )

        return value, aux_data

    def _create_result(self) -> SearchResult:
        """Create SearchResult from trials."""
        completed = [t for t in self.trials if t["status"] == "completed"]
        return SearchResult(
            best_params=self.best_params or {},
            best_value=self.best_value,
            all_params=[t["params"] for t in completed],
            all_values=[t["value"] for t in completed],
            all_aux_data=[t["aux_data"] for t in completed],
            n_trials=len(self.trials),
            search_method=self.__class__.__name__,
        )


class GridSearcher(BaseSearcher):
    """
    Grid search over all parameter combinations.

    网格搜索：遍历所有参数组合。

    Best for:
    - Small parameter spaces
    - Sensitivity analysis
    - When you need to evaluate ALL combinations

    适用于：
    - 小参数空间
    - 灵敏度分析
    - 需要评估所有组合时
    """

    def search(self) -> SearchResult:
        """Run grid search."""
        # Generate all grid combinations
        param_names = [sp.name for sp in self.config.search_spaces]
        param_grids = [sp.get_grid_values() for sp in self.config.search_spaces]

        all_combinations = list(product(*param_grids))
        n_total = len(all_combinations)

        if self.verbose:
            print(f"Grid Search: {n_total} combinations")

        # Progress bar
        if self.verbose:
            try:
                from tqdm import tqdm

                iterator = tqdm(enumerate(all_combinations), total=n_total, desc="Grid Search")
            except ImportError:
                iterator = enumerate(all_combinations)
        else:
            iterator = enumerate(all_combinations)

        for trial_id, values in iterator:
            params = dict(zip(param_names, values))
            value, _ = self._evaluate(params, trial_id)

            if self.verbose and hasattr(iterator, "set_postfix"):
                iterator.set_postfix(best=f"{self.best_value:.4e}")

        return self._create_result()


class RandomSearcher(BaseSearcher):
    """
    Random search with uniform sampling.

    随机搜索：从搜索空间均匀采样。

    Best for:
    - Large parameter spaces
    - Quick exploration
    - When grid search is too expensive

    适用于：
    - 大参数空间
    - 快速探索
    - 网格搜索代价过高时
    """

    def __init__(
        self,
        config: HyperConfig,
        objective_fn: Callable,
        logger: Optional[TrialLogger] = None,
        verbose: bool = True,
        seed: int = 42,
    ):
        super().__init__(config, objective_fn, logger, verbose)
        self.rng = np.random.default_rng(seed)

    def search(self) -> SearchResult:
        """Run random search."""
        n_trials = self.config.n_trials

        if self.verbose:
            print(f"Random Search: {n_trials} trials")

        # Progress bar
        if self.verbose:
            try:
                from tqdm import trange

                iterator = trange(n_trials, desc="Random Search")
            except ImportError:
                iterator = range(n_trials)
        else:
            iterator = range(n_trials)

        for trial_id in iterator:
            # Sample random parameters
            params = {}
            for sp in self.config.search_spaces:
                params[sp.name] = sp.sample_random(self.rng)

            value, _ = self._evaluate(params, trial_id)

            if self.verbose and hasattr(iterator, "set_postfix"):
                iterator.set_postfix(best=f"{self.best_value:.4e}")

        return self._create_result()


class OptunaSearcher(BaseSearcher):
    """
    Bayesian optimization using Optuna (TPE sampler).

    使用 Optuna 的贝叶斯优化（TPE 采样器）。

    Best for:
    - Finding optimal parameters
    - Expensive objective functions
    - Continuous parameter spaces

    适用于：
    - 寻找最优参数
    - 评估代价高的目标函数
    - 连续参数空间

    Requires: pip install optuna
    """

    def __init__(
        self,
        config: HyperConfig,
        objective_fn: Callable,
        logger: Optional[TrialLogger] = None,
        verbose: bool = True,
        seed: int = 42,
        pruner: Optional[Any] = None,
    ):
        super().__init__(config, objective_fn, logger, verbose)
        self.seed = seed
        self.pruner = pruner

    def _create_optuna_objective(self):
        """Create Optuna-compatible objective function."""
        try:
            import optuna
        except ImportError:
            raise ImportError("Optuna is not installed. Install with: pip install optuna")

        def optuna_objective(trial: optuna.Trial) -> float:
            params = {}
            for sp in self.config.search_spaces:
                if sp.param_type == "float":
                    params[sp.name] = trial.suggest_float(sp.name, sp.low, sp.high)
                elif sp.param_type == "log_float":
                    params[sp.name] = trial.suggest_float(sp.name, sp.low, sp.high, log=True)
                elif sp.param_type == "int":
                    params[sp.name] = trial.suggest_int(sp.name, int(sp.low), int(sp.high))
                elif sp.param_type == "categorical":
                    params[sp.name] = trial.suggest_categorical(sp.name, sp.choices)

            value, aux_data = self._evaluate(params, trial.number)

            # Store aux_data in trial
            for k, v in aux_data.items():
                if isinstance(v, (int, float, str, bool)):
                    trial.set_user_attr(k, v)

            return value

        return optuna_objective

    def search(self) -> SearchResult:
        """Run Optuna search."""
        try:
            import optuna
        except ImportError:
            raise ImportError("Optuna is not installed. Install with: pip install optuna")

        # Suppress Optuna logs if not verbose
        if not self.verbose:
            optuna.logging.set_verbosity(optuna.logging.WARNING)

        # Create study
        direction = self.config.objective
        sampler = optuna.samplers.TPESampler(seed=self.seed)

        study = optuna.create_study(
            direction=direction,
            sampler=sampler,
            pruner=self.pruner,
        )

        if self.verbose:
            print(f"Optuna Search: {self.config.n_trials} trials")

        # Run optimization
        study.optimize(
            self._create_optuna_objective(),
            n_trials=self.config.n_trials,
            timeout=self.config.timeout,
            show_progress_bar=self.verbose,
            n_jobs=self.config.n_jobs if self.config.n_jobs > 0 else 1,
        )

        # Update best from Optuna
        self.best_params = study.best_params
        self.best_value = study.best_value

        return self._create_result()


def run_hyperparameter_search(
    config: HyperConfig,
    objective_fn: Callable[[Dict[str, Any]], Tuple[float, Dict]],
    method: str = "optuna",
    log_dir: Optional[str] = None,
    seed: int = 42,
    verbose: bool = True,
) -> SearchResult:
    """
    Run hyperparameter search with specified method.

    使用指定方法运行超参数搜索。

    Parameters
    ----------
    config : HyperConfig
        Search configuration.
    objective_fn : callable
        Objective function: params -> (value, aux_data)
    method : str
        Search method: 'grid', 'random', or 'optuna'.
    log_dir : str, optional
        Directory for logging.
    seed : int
        Random seed.
    verbose : bool
        Print progress.

    Returns
    -------
    SearchResult
        Search results.

    Examples
    --------
    >>> config = HyperConfig.default_robust_pulse()
    >>> def objective(params):
    ...     loss = train_with_params(params)
    ...     return loss, {"final_loss": loss}
    >>> result = run_hyperparameter_search(config, objective, method="optuna")
    >>> print(result.best_params)
    """
    # Setup logger
    logger = None
    if log_dir:
        logger = TrialLogger(log_dir, f"hyperopt_{method}")

    # Create searcher
    if method == "grid":
        searcher = GridSearcher(config, objective_fn, logger, verbose)
    elif method == "random":
        searcher = RandomSearcher(config, objective_fn, logger, verbose, seed)
    elif method == "optuna":
        searcher = OptunaSearcher(config, objective_fn, logger, verbose, seed)
    else:
        raise ValueError(f"Unknown search method: {method}")

    # Run search
    result = searcher.search()

    # Save summary
    if logger:
        logger.save_summary()

    if verbose:
        print("\n" + result.summary())

    return result
