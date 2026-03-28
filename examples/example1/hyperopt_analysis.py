"""
Hyperparameter optimization and sensitivity analysis for robust pulses.

This script demonstrates how to:
1. Search for optimal hyperparameters using Optuna
2. Perform sensitivity analysis across random seeds
3. Validate the robustness of the optimization method

超参数优化与灵敏度分析脚本。

本脚本演示：
1. 使用 Optuna 搜索最优超参数
2. 跨随机种子的灵敏度分析
3. 验证优化方法的鲁棒性
"""

import os
from pathlib import Path
from typing import Any, Dict, Tuple

# Configure JAX memory
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import optax

from rpqg.filter_function import calcu_robust_infide_Vns
from rpqg.hyperopt import (
    HyperConfig,
    SearchSpace,
    run_hyperparameter_search,
    run_sensitivity_analysis,
    set_global_seed,
)
from rpqg.optimization import amplitude_penalty, smoothness_penalty

from . import config
from .pulse import circ_pulse


def create_objective_function(
    fixed_params: Dict[str, Any] = None,
    n_iterations: int = None,
) -> callable:
    """
    Create objective function for hyperparameter search.

    创建用于超参数搜索的目标函数。

    Parameters
    ----------
    fixed_params : dict, optional
        Fixed parameters that won't be searched.
    n_iterations : int, optional
        Override iteration count for faster evaluation.

    Returns
    -------
    callable
        Objective function: params -> (loss, aux_data)
    """
    fixed = fixed_params or {}

    def objective(params: Dict[str, Any]) -> Tuple[float, Dict]:
        """Objective function for hyperparameter optimization."""
        # Merge with fixed params
        all_params = {**fixed, **params}

        # Extract hyperparameters
        lr_init = all_params.get("lr_init", config.LR_INIT)
        lr_decay = all_params.get("lr_decay", config.LR_DECAY)
        iterations = n_iterations or all_params.get("iterations", 500)
        alpha = all_params.get("alpha", config.ALPHA)
        beta = all_params.get("beta", config.BETA)
        gamma = all_params.get("gamma", config.GAMMA)
        optim_seed = all_params.get("optim_seed", 0)

        # Set random seed
        set_global_seed(optim_seed)
        key = jax.random.PRNGKey(optim_seed)

        # Initialize parameters (with small random perturbation)
        key, subkey = jax.random.split(key)
        init_params = config.PARAMS_INIT + 0.01 * jax.random.normal(
            subkey, config.PARAMS_INIT.shape
        )

        # Create loss function
        def loss_fn(params):
            ucs_ts = circ_pulse(params)
            ts = config.ts
            dts = jnp.diff(ts)

            _, psd_loss = calcu_robust_infide_Vns(
                ucs_ts=ucs_ts,
                dim=config.DYNAMICS_CONFIG_ROI["dim"],
                P=config.DYNAMICS_CONFIG_ROI["P"],
                ts=ts,
                dts=dts,
                ws=config.DYNAMICS_CONFIG_ROI["ws"],
                H0=config.DYNAMICS_CONFIG_ROI["H0"],
                Hcs=config.DYNAMICS_CONFIG_ROI["Hcs"],
                Vns=config.DYNAMICS_CONFIG_ROI["Vns"],
                S_Vns_ws=config.S_Vns_ws_roi,
            )

            pulse_area = jnp.sum(0.5 * (ucs_ts[:, :-1] + ucs_ts[:, 1:]) * dts[None, :])
            smooth_loss = smoothness_penalty(ucs_ts, dts)
            amp_loss = amplitude_penalty(ucs_ts)

            gammas = jnp.ones(len(config.DYNAMICS_CONFIG_ROI["Vns"])) * gamma

            total_loss = (
                (pulse_area - config.TARGET_AREA) ** 2
                + alpha * smooth_loss
                + beta * amp_loss
                + gammas @ psd_loss
            )

            return total_loss, {"psd_loss": psd_loss[0], "pulse_area": pulse_area}

        # JIT compile
        loss_grad_fn = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))

        # Setup optimizer
        lr_schedule = optax.exponential_decay(lr_init, 1, lr_decay, 800)
        optimizer = optax.adam(learning_rate=lr_schedule)

        params = init_params.copy()
        opt_state = optimizer.init(params)

        # Optimization loop
        final_loss = float("inf")
        final_psd_loss = float("inf")

        for _ in range(iterations):
            (loss, aux), grad = loss_grad_fn(params)
            updates, opt_state = optimizer.update(grad, opt_state, params)
            params = optax.apply_updates(params, updates)
            final_loss = float(loss)
            final_psd_loss = float(aux["psd_loss"])

        # Return final robust infidelity as objective
        aux_data = {
            "final_loss": final_loss,
            "psd_loss": final_psd_loss,
            "lr_init": lr_init,
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
        }

        return final_psd_loss, aux_data

    return objective


def run_hyperopt_search(
    method: str = "random",
    n_trials: int = 50,
    n_iterations: int = 300,
    output_dir: str = None,
    verbose: bool = True,
):
    """
    Run hyperparameter optimization search.

    运行超参数优化搜索。

    Parameters
    ----------
    method : str
        Search method: 'grid', 'random', or 'optuna'.
    n_trials : int
        Number of trials.
    n_iterations : int
        Optimization iterations per trial (smaller for faster search).
    output_dir : str, optional
        Output directory.
    verbose : bool
        Print progress.

    Returns
    -------
    SearchResult
        Search results.
    """
    if output_dir is None:
        output_dir = Path(__file__).parent / "hyperopt_results"

    # Define search configuration
    hyperopt_config = HyperConfig(
        search_spaces=[
            SearchSpace("lr_init", "log_float", low=1e-5, high=1e-2, default=1e-3),
            SearchSpace("alpha", "log_float", low=1e-6, high=1e-2, default=1e-4),
            SearchSpace("beta", "log_float", low=1e-6, high=1e-2, default=1e-4),
            SearchSpace("gamma", "log_float", low=1e-4, high=1e-1, default=3e-2),
        ],
        objective="minimize",
        n_trials=n_trials,
    )

    # Create objective function
    objective_fn = create_objective_function(n_iterations=n_iterations)

    if verbose:
        print("=" * 60)
        print(f"Hyperparameter Search ({method})")
        print("=" * 60)
        print(f"Trials: {n_trials}")
        print(f"Iterations per trial: {n_iterations}")
        print(f"Parameters: {hyperopt_config.get_param_names()}")
        print("=" * 60)

    # Run search
    result = run_hyperparameter_search(
        config=hyperopt_config,
        objective_fn=objective_fn,
        method=method,
        log_dir=output_dir,
        verbose=verbose,
    )

    return result


def run_seed_sensitivity(
    n_seeds: int = 20,
    n_iterations: int = 500,
    output_dir: str = None,
    verbose: bool = True,
):
    """
    Run seed sensitivity analysis.

    运行种子灵敏度分析。

    Parameters
    ----------
    n_seeds : int
        Number of seeds to test.
    n_iterations : int
        Optimization iterations per seed.
    output_dir : str, optional
        Output directory.
    verbose : bool
        Print progress.

    Returns
    -------
    dict
        Sensitivity analysis results.
    """
    if output_dir is None:
        output_dir = Path(__file__).parent / "sensitivity_results"

    # Create configuration for seed sweep
    sensitivity_config = HyperConfig(
        optimization_params=[
            SearchSpace("lr_init", "log_float", low=1e-5, high=1e-2, default=config.LR_INIT),
            SearchSpace("alpha", "log_float", low=1e-6, high=1e-2, default=config.ALPHA),
            SearchSpace("beta", "log_float", low=1e-6, high=1e-2, default=config.BETA),
            SearchSpace("gamma", "log_float", low=1e-4, high=1e-1, default=config.GAMMA),
        ],
        seed_params=[
            SearchSpace("optim_seed", "int", low=0, high=n_seeds - 1, default=0),
        ],
        seed_list=list(range(n_seeds)),
    )

    # Create objective function with default hyperparameters
    objective_fn = create_objective_function(n_iterations=n_iterations)

    if verbose:
        print("=" * 60)
        print("Seed Sensitivity Analysis")
        print("=" * 60)
        print(f"Number of seeds: {n_seeds}")
        print(f"Iterations per seed: {n_iterations}")
        print("=" * 60)

    # Run seed sweep
    results = run_sensitivity_analysis(
        objective_fn=objective_fn,
        config=sensitivity_config,
        analysis_type="seed_sweep",
        seeds=list(range(n_seeds)),
        output_dir=output_dir,
        verbose=verbose,
    )

    return results


def run_parameter_sensitivity(
    n_points: int = 5,
    n_iterations: int = 300,
    output_dir: str = None,
    verbose: bool = True,
):
    """
    Run parameter sensitivity analysis.

    运行参数灵敏度分析。

    Parameters
    ----------
    n_points : int
        Number of points per parameter.
    n_iterations : int
        Optimization iterations per point.
    output_dir : str, optional
        Output directory.
    verbose : bool
        Print progress.

    Returns
    -------
    dict
        Sensitivity analysis results.
    """
    if output_dir is None:
        output_dir = Path(__file__).parent / "sensitivity_results"

    # Configuration for parameter sensitivity
    param_config = HyperConfig(
        search_spaces=[
            SearchSpace(
                "lr_init", "log_float", low=1e-5, high=1e-2, default=config.LR_INIT, n_grid=n_points
            ),
            SearchSpace(
                "alpha", "log_float", low=1e-6, high=1e-2, default=config.ALPHA, n_grid=n_points
            ),
            SearchSpace(
                "beta", "log_float", low=1e-6, high=1e-2, default=config.BETA, n_grid=n_points
            ),
            SearchSpace(
                "gamma", "log_float", low=1e-4, high=1e-1, default=config.GAMMA, n_grid=n_points
            ),
        ],
        seed_params=[
            SearchSpace("optim_seed", "int", low=0, high=2, default=0),
        ],
        seed_list=[0, 1, 2],
    )

    # Create objective function
    objective_fn = create_objective_function(n_iterations=n_iterations)

    if verbose:
        print("=" * 60)
        print("Parameter Sensitivity Analysis")
        print("=" * 60)
        print(f"Points per parameter: {n_points}")
        print(f"Iterations per point: {n_iterations}")
        print(f"Parameters: {param_config.get_param_names()}")
        print("=" * 60)

    # Run parameter sensitivity
    results = run_sensitivity_analysis(
        objective_fn=objective_fn,
        config=param_config,
        analysis_type="parameter",
        n_points=n_points,
        output_dir=output_dir,
        verbose=verbose,
    )

    return results


def main():
    """Run all analyses."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Hyperparameter optimization and sensitivity analysis"
    )
    parser.add_argument(
        "--mode",
        choices=["search", "seed", "param", "all"],
        default="seed",
        help="Analysis mode",
    )
    parser.add_argument("--method", default="random", help="Search method (grid/random/optuna)")
    parser.add_argument("--n-trials", type=int, default=20, help="Number of search trials")
    parser.add_argument("--n-seeds", type=int, default=10, help="Number of seeds for sensitivity")
    parser.add_argument("--n-points", type=int, default=5, help="Points per parameter")
    parser.add_argument("--n-iterations", type=int, default=300, help="Optimization iterations")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")

    args = parser.parse_args()

    if args.mode in ("search", "all"):
        print("\n" + "=" * 70)
        print("HYPERPARAMETER SEARCH")
        print("=" * 70)
        result = run_hyperopt_search(
            method=args.method,
            n_trials=args.n_trials,
            n_iterations=args.n_iterations,
            output_dir=args.output_dir,
        )
        print("\nBest parameters found:")
        for k, v in result.best_params.items():
            print(f"  {k}: {v:.6e}")

    if args.mode in ("seed", "all"):
        print("\n" + "=" * 70)
        print("SEED SENSITIVITY ANALYSIS")
        print("=" * 70)
        seed_results = run_seed_sensitivity(
            n_seeds=args.n_seeds,
            n_iterations=args.n_iterations,
            output_dir=args.output_dir,
        )

        # Check robustness
        if "seed_sweep" in seed_results:
            for name, res in seed_results["seed_sweep"].items():
                is_robust = res.is_robust(cv_threshold=0.1)
                status = "ROBUST" if is_robust else "NOT ROBUST"
                print(f"\n{name}: {status} (CV = {res.cv:.2%})")

    if args.mode in ("param", "all"):
        print("\n" + "=" * 70)
        print("PARAMETER SENSITIVITY ANALYSIS")
        print("=" * 70)
        param_results = run_parameter_sensitivity(
            n_points=args.n_points,
            n_iterations=args.n_iterations,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
