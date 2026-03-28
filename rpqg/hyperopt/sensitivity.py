"""
Sensitivity analysis for robust pulse optimization.

Provides tools for:
1. Seed sweeping - analyze robustness across random seeds
2. Parameter sensitivity - one-at-a-time sensitivity analysis
3. Variance decomposition - identify most important parameters

灵敏度分析模块。

提供以下功能：
1. 种子扫描 - 分析跨随机种子的鲁棒性
2. 参数灵敏度 - 单因素灵敏度分析
3. 方差分解 - 识别最重要的参数
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from .config import HyperConfig, SearchSpace
from .utils import save_search_results


@dataclass
class SensitivityResult:
    """
    Result of sensitivity analysis.

    灵敏度分析结果。
    """

    param_name: str
    param_values: List[Any]
    objective_values: List[float]
    objective_std: List[float]  # Standard deviation from seed sweeps
    baseline_value: float
    sensitivity_index: float  # Normalized sensitivity measure
    aux_data: List[Dict[str, Any]] = field(default_factory=list)

    def summary(self) -> str:
        """Generate summary string."""
        lines = [
            f"Parameter: {self.param_name}",
            f"Baseline: {self.baseline_value:.6e}",
            f"Range: [{min(self.objective_values):.6e}, {max(self.objective_values):.6e}]",
            f"Sensitivity Index: {self.sensitivity_index:.4f}",
        ]
        return "\n".join(lines)


@dataclass
class SeedSweepResult:
    """
    Result of seed sweep analysis.

    种子扫描分析结果。
    """

    seeds: List[int]
    objective_values: List[float]
    mean: float
    std: float
    min_value: float
    max_value: float
    cv: float  # Coefficient of variation
    best_seed: int
    worst_seed: int
    aux_data: List[Dict[str, Any]] = field(default_factory=list)

    def summary(self) -> str:
        """Generate summary string."""
        return (
            f"Seed Sweep Analysis ({len(self.seeds)} seeds)\n"
            f"  Mean: {self.mean:.6e}\n"
            f"  Std:  {self.std:.6e}\n"
            f"  CV:   {self.cv:.2%}\n"
            f"  Range: [{self.min_value:.6e}, {self.max_value:.6e}]\n"
            f"  Best seed:  {self.best_seed} (value: {self.min_value:.6e})\n"
            f"  Worst seed: {self.worst_seed} (value: {self.max_value:.6e})"
        )

    def is_robust(self, cv_threshold: float = 0.1) -> bool:
        """
        Check if results are robust (low variance).

        检查结果是否稳健（方差低）。

        Parameters
        ----------
        cv_threshold : float
            Maximum acceptable coefficient of variation.

        Returns
        -------
        bool
            True if CV < threshold.
        """
        return self.cv < cv_threshold


class SeedSweeper:
    """
    Analyze robustness across random seeds.

    分析跨随机种子的鲁棒性。

    This class evaluates the objective function across multiple random seeds
    to assess the stability and reproducibility of the optimization.

    本类通过多个随机种子评估目标函数，以评估优化的稳定性和可复现性。
    """

    def __init__(
        self,
        objective_fn: Callable[[Dict[str, Any]], Tuple[float, Dict]],
        base_params: Dict[str, Any],
        seed_param_names: List[str] = None,
        verbose: bool = True,
    ):
        """
        Initialize seed sweeper.

        Parameters
        ----------
        objective_fn : callable
            Objective function: params -> (value, aux_data)
        base_params : dict
            Base parameters (non-seed parameters).
        seed_param_names : list of str
            Names of seed parameters to sweep.
            Default: ['noise_seed', 'optim_seed']
        verbose : bool
            Print progress.
        """
        self.objective_fn = objective_fn
        self.base_params = base_params.copy()
        self.seed_param_names = seed_param_names or ["noise_seed", "optim_seed"]
        self.verbose = verbose

    def sweep_single_seed(
        self,
        seed_name: str,
        seeds: List[int],
    ) -> SeedSweepResult:
        """
        Sweep a single seed parameter.

        扫描单个种子参数。

        Parameters
        ----------
        seed_name : str
            Name of seed parameter to sweep.
        seeds : list of int
            List of seed values.

        Returns
        -------
        SeedSweepResult
            Analysis results.
        """
        if self.verbose:
            print(f"Sweeping {seed_name}: {len(seeds)} values")

        objective_values = []
        aux_data_list = []

        # Progress bar
        if self.verbose:
            try:
                from tqdm import tqdm

                iterator = tqdm(seeds, desc=f"Sweep {seed_name}")
            except ImportError:
                iterator = seeds
        else:
            iterator = seeds

        for seed in iterator:
            params = self.base_params.copy()
            params[seed_name] = seed

            try:
                value, aux = self.objective_fn(params)
                objective_values.append(value)
                aux_data_list.append(aux)
            except Exception as e:
                objective_values.append(float("nan"))
                aux_data_list.append({"error": str(e)})

        # Compute statistics (ignoring NaN)
        valid_values = [v for v in objective_values if not np.isnan(v)]
        if not valid_values:
            raise ValueError("All evaluations failed")

        values_arr = np.array(valid_values)
        mean = np.mean(values_arr)
        std = np.std(values_arr)
        cv = std / abs(mean) if mean != 0 else float("inf")

        min_idx = np.nanargmin(objective_values)
        max_idx = np.nanargmax(objective_values)

        return SeedSweepResult(
            seeds=seeds,
            objective_values=objective_values,
            mean=float(mean),
            std=float(std),
            min_value=float(values_arr.min()),
            max_value=float(values_arr.max()),
            cv=float(cv),
            best_seed=seeds[min_idx],
            worst_seed=seeds[max_idx],
            aux_data=aux_data_list,
        )

    def sweep_all_seeds(
        self,
        seeds: List[int],
        mode: str = "independent",
    ) -> Dict[str, SeedSweepResult]:
        """
        Sweep all seed parameters.

        扫描所有种子参数。

        Parameters
        ----------
        seeds : list of int
            List of seed values.
        mode : str
            'independent': sweep each seed parameter independently
            'joint': sweep all seeds together (same value)

        Returns
        -------
        dict
            {seed_name: SeedSweepResult}
        """
        results = {}

        if mode == "independent":
            for seed_name in self.seed_param_names:
                results[seed_name] = self.sweep_single_seed(seed_name, seeds)

        elif mode == "joint":
            # All seeds use same value
            if self.verbose:
                print(f"Joint seed sweep: {len(seeds)} values")

            objective_values = []
            aux_data_list = []

            if self.verbose:
                try:
                    from tqdm import tqdm

                    iterator = tqdm(seeds, desc="Joint sweep")
                except ImportError:
                    iterator = seeds
            else:
                iterator = seeds

            for seed in iterator:
                params = self.base_params.copy()
                for seed_name in self.seed_param_names:
                    params[seed_name] = seed

                try:
                    value, aux = self.objective_fn(params)
                    objective_values.append(value)
                    aux_data_list.append(aux)
                except Exception:
                    objective_values.append(float("nan"))
                    aux_data_list.append({})

            # Compute statistics
            valid_values = np.array([v for v in objective_values if not np.isnan(v)])
            mean = np.mean(valid_values)
            std = np.std(valid_values)
            cv = std / abs(mean) if mean != 0 else float("inf")

            min_idx = np.nanargmin(objective_values)
            max_idx = np.nanargmax(objective_values)

            results["joint"] = SeedSweepResult(
                seeds=seeds,
                objective_values=objective_values,
                mean=float(mean),
                std=float(std),
                min_value=float(valid_values.min()),
                max_value=float(valid_values.max()),
                cv=float(cv),
                best_seed=seeds[min_idx],
                worst_seed=seeds[max_idx],
                aux_data=aux_data_list,
            )

        else:
            raise ValueError(f"Unknown mode: {mode}")

        return results


class ParameterSensitivityAnalyzer:
    """
    One-at-a-time parameter sensitivity analysis.

    单因素参数灵敏度分析。

    Varies one parameter at a time while keeping others at baseline values
    to understand the effect of each parameter on the objective.
    """

    def __init__(
        self,
        objective_fn: Callable[[Dict[str, Any]], Tuple[float, Dict]],
        search_spaces: List[SearchSpace],
        baseline_params: Optional[Dict[str, Any]] = None,
        n_seeds_per_point: int = 3,
        verbose: bool = True,
    ):
        """
        Initialize analyzer.

        Parameters
        ----------
        objective_fn : callable
            Objective function.
        search_spaces : list of SearchSpace
            Parameter search spaces.
        baseline_params : dict, optional
            Baseline parameter values. Uses defaults if not provided.
        n_seeds_per_point : int
            Number of seeds to average over at each point.
        verbose : bool
            Print progress.
        """
        self.objective_fn = objective_fn
        self.search_spaces = search_spaces
        self.n_seeds_per_point = n_seeds_per_point
        self.verbose = verbose

        # Set baseline
        if baseline_params is None:
            self.baseline_params = {
                sp.name: sp.default for sp in search_spaces if sp.default is not None
            }
        else:
            self.baseline_params = baseline_params.copy()

    def analyze_parameter(
        self,
        param_name: str,
        n_points: int = 10,
        seeds: List[int] = None,
    ) -> SensitivityResult:
        """
        Analyze sensitivity to a single parameter.

        分析单个参数的灵敏度。

        Parameters
        ----------
        param_name : str
            Parameter name.
        n_points : int
            Number of points to evaluate.
        seeds : list of int
            Seeds for averaging.

        Returns
        -------
        SensitivityResult
            Analysis results.
        """
        # Find search space
        space = None
        for sp in self.search_spaces:
            if sp.name == param_name:
                space = sp
                break

        if space is None:
            raise ValueError(f"Unknown parameter: {param_name}")

        # Generate parameter values
        space.n_grid = n_points
        param_values = space.get_grid_values()

        if seeds is None:
            seeds = list(range(self.n_seeds_per_point))

        if self.verbose:
            print(f"Analyzing sensitivity: {param_name}")

        # Evaluate at each point
        objective_means = []
        objective_stds = []
        all_aux = []

        if self.verbose:
            try:
                from tqdm import tqdm

                iterator = tqdm(param_values, desc=param_name)
            except ImportError:
                iterator = param_values
        else:
            iterator = param_values

        for value in iterator:
            # Evaluate with multiple seeds
            values_at_point = []
            aux_at_point = []

            for seed in seeds:
                params = self.baseline_params.copy()
                params[param_name] = value
                params["optim_seed"] = seed

                try:
                    obj_value, aux = self.objective_fn(params)
                    values_at_point.append(obj_value)
                    aux_at_point.append(aux)
                except Exception:
                    pass

            if values_at_point:
                objective_means.append(np.mean(values_at_point))
                objective_stds.append(np.std(values_at_point))
            else:
                objective_means.append(float("nan"))
                objective_stds.append(float("nan"))
            all_aux.append(aux_at_point)

        # Compute baseline value
        baseline_value = None
        baseline_param_value = self.baseline_params.get(param_name, space.default)
        if baseline_param_value is not None:
            # Find closest evaluated point
            idx = np.argmin(np.abs(np.array(param_values) - baseline_param_value))
            baseline_value = objective_means[idx]
        else:
            baseline_value = np.nanmean(objective_means)

        # Compute sensitivity index
        # Normalized range / baseline
        obj_range = np.nanmax(objective_means) - np.nanmin(objective_means)
        sensitivity_index = obj_range / abs(baseline_value) if baseline_value != 0 else float("inf")

        return SensitivityResult(
            param_name=param_name,
            param_values=param_values,
            objective_values=objective_means,
            objective_std=objective_stds,
            baseline_value=baseline_value,
            sensitivity_index=sensitivity_index,
            aux_data=all_aux,
        )

    def analyze_all(
        self,
        n_points: int = 10,
        seeds: List[int] = None,
        exclude_params: List[str] = None,
    ) -> Dict[str, SensitivityResult]:
        """
        Analyze sensitivity to all parameters.

        分析所有参数的灵敏度。

        Parameters
        ----------
        n_points : int
            Number of points per parameter.
        seeds : list of int
            Seeds for averaging.
        exclude_params : list of str
            Parameters to exclude.

        Returns
        -------
        dict
            {param_name: SensitivityResult}
        """
        results = {}
        exclude = set(exclude_params or [])

        for space in self.search_spaces:
            if space.name not in exclude:
                results[space.name] = self.analyze_parameter(space.name, n_points, seeds)

        return results

    def rank_parameters(
        self,
        results: Dict[str, SensitivityResult],
    ) -> List[Tuple[str, float]]:
        """
        Rank parameters by sensitivity.

        按灵敏度排序参数。

        Returns
        -------
        list of (param_name, sensitivity_index)
            Sorted by sensitivity (descending).
        """
        ranking = [(name, r.sensitivity_index) for name, r in results.items()]
        ranking.sort(key=lambda x: x[1], reverse=True)
        return ranking


def run_sensitivity_analysis(
    objective_fn: Callable[[Dict[str, Any]], Tuple[float, Dict]],
    config: HyperConfig,
    analysis_type: str = "seed_sweep",
    seeds: List[int] = None,
    n_points: int = 10,
    output_dir: Optional[str] = None,
    verbose: bool = True,
) -> Union[Dict[str, SeedSweepResult], Dict[str, SensitivityResult]]:
    """
    Run sensitivity analysis.

    运行灵敏度分析。

    Parameters
    ----------
    objective_fn : callable
        Objective function.
    config : HyperConfig
        Configuration with search spaces.
    analysis_type : str
        Type of analysis:
        - 'seed_sweep': Sweep random seeds
        - 'parameter': One-at-a-time parameter sensitivity
        - 'both': Run both analyses
    seeds : list of int
        Seeds for analysis.
    n_points : int
        Number of points for parameter sensitivity.
    output_dir : str, optional
        Directory to save results.
    verbose : bool
        Print progress.

    Returns
    -------
    dict
        Analysis results.

    Examples
    --------
    >>> config = HyperConfig.sensitivity_analysis(n_seeds=20)
    >>> results = run_sensitivity_analysis(objective_fn, config, "seed_sweep")
    >>> print(results["noise_seed"].summary())
    """
    if seeds is None:
        seeds = config.seed_list

    results = {}

    if analysis_type in ("seed_sweep", "both"):
        if verbose:
            print("\n" + "=" * 50)
            print("SEED SWEEP ANALYSIS")
            print("=" * 50)

        # Get base params (non-seed)
        base_params = config.get_defaults()
        seed_names = [sp.name for sp in config.seed_params]
        for name in seed_names:
            base_params.pop(name, None)

        sweeper = SeedSweeper(
            objective_fn=objective_fn,
            base_params=base_params,
            seed_param_names=seed_names,
            verbose=verbose,
        )

        seed_results = sweeper.sweep_all_seeds(seeds, mode="independent")
        results["seed_sweep"] = seed_results

        if verbose:
            for name, res in seed_results.items():
                print(f"\n{res.summary()}")

    if analysis_type in ("parameter", "both"):
        if verbose:
            print("\n" + "=" * 50)
            print("PARAMETER SENSITIVITY ANALYSIS")
            print("=" * 50)

        # Exclude seed params from parameter analysis
        seed_names = {sp.name for sp in config.seed_params}
        non_seed_spaces = [sp for sp in config.search_spaces if sp.name not in seed_names]

        analyzer = ParameterSensitivityAnalyzer(
            objective_fn=objective_fn,
            search_spaces=non_seed_spaces,
            baseline_params=config.get_defaults(),
            verbose=verbose,
        )

        param_results = analyzer.analyze_all(n_points=n_points, seeds=seeds[:3])
        results["parameter"] = param_results

        if verbose:
            ranking = analyzer.rank_parameters(param_results)
            print("\nParameter Sensitivity Ranking:")
            for i, (name, idx) in enumerate(ranking, 1):
                print(f"  {i}. {name}: {idx:.4f}")

    # Save results
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Convert results to serializable format
        save_data = {}
        for key, value in results.items():
            if isinstance(value, dict):
                save_data[key] = {
                    k: v.__dict__ if hasattr(v, "__dict__") else v for k, v in value.items()
                }
            else:
                save_data[key] = value

        save_search_results(save_data, output_path / "sensitivity_analysis", format="json")
        if verbose:
            print(f"\nResults saved to: {output_path / 'sensitivity_analysis.json'}")

    return results
