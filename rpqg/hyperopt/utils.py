"""
Utility functions for hyperparameter optimization.

超参数优化工具函数。
"""

import hashlib
import json
import os
import pickle
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np

# Try to import JAX (optional dependency for seed setting)
try:
    import jax

    HAS_JAX = True
except ImportError:
    HAS_JAX = False


def set_global_seed(seed: int) -> None:
    """
    Set random seed for reproducibility across all libraries.

    设置全局随机种子以确保可复现性。

    Parameters
    ----------
    seed : int
        Random seed value.

    Notes
    -----
    Sets seeds for: Python random, NumPy, and JAX (if available).
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if HAS_JAX:
        # JAX uses explicit key-based randomness
        # We store the key globally for convenience
        global _JAX_KEY
        _JAX_KEY = jax.random.PRNGKey(seed)


def get_jax_key(seed: Optional[int] = None) -> "jax.random.PRNGKey":
    """
    Get a JAX random key.

    Parameters
    ----------
    seed : int, optional
        If provided, create a new key from this seed.
        Otherwise, use the global key.

    Returns
    -------
    jax.random.PRNGKey
        JAX random key.
    """
    if not HAS_JAX:
        raise ImportError("JAX is not installed")

    if seed is not None:
        return jax.random.PRNGKey(seed)

    global _JAX_KEY
    if "_JAX_KEY" not in globals():
        _JAX_KEY = jax.random.PRNGKey(0)

    # Split and update global key
    _JAX_KEY, subkey = jax.random.split(_JAX_KEY)
    return subkey


def create_trial_id(params: Dict[str, Any], prefix: str = "trial") -> str:
    """
    Create a unique trial ID from parameters.

    从参数创建唯一的试验 ID。

    Parameters
    ----------
    params : dict
        Trial parameters.
    prefix : str
        Prefix for the ID.

    Returns
    -------
    str
        Unique trial identifier.
    """
    # Create hash from parameters
    param_str = json.dumps(params, sort_keys=True, default=str)
    hash_suffix = hashlib.md5(param_str.encode()).hexdigest()[:8]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}_{hash_suffix}"


def save_search_results(
    results: Dict[str, Any],
    path: Union[str, Path],
    format: str = "npz",
) -> Path:
    """
    Save hyperparameter search results.

    保存超参数搜索结果。

    Parameters
    ----------
    results : dict
        Search results dictionary.
    path : str or Path
        Output path (without extension).
    format : str
        Output format: 'npz', 'json', or 'pickle'.

    Returns
    -------
    Path
        Path to saved file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if format == "npz":
        # Convert to numpy-compatible format
        np_results = {}
        for key, value in results.items():
            if isinstance(value, (list, tuple)):
                try:
                    np_results[key] = np.array(value)
                except (ValueError, TypeError):
                    # For non-homogeneous lists, save as object array
                    np_results[key] = np.array(value, dtype=object)
            elif isinstance(value, dict):
                # Serialize dict as JSON string
                np_results[key] = json.dumps(value, default=str)
            else:
                np_results[key] = value

        save_path = path.with_suffix(".npz")
        np.savez(save_path, **np_results)

    elif format == "json":
        save_path = path.with_suffix(".json")
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)

    elif format == "pickle":
        save_path = path.with_suffix(".pkl")
        with open(save_path, "wb") as f:
            pickle.dump(results, f)

    else:
        raise ValueError(f"Unknown format: {format}")

    return save_path


def load_search_results(path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load hyperparameter search results.

    加载超参数搜索结果。

    Parameters
    ----------
    path : str or Path
        Path to results file.

    Returns
    -------
    dict
        Search results dictionary.
    """
    path = Path(path)

    if path.suffix == ".npz":
        data = np.load(path, allow_pickle=True)
        results = {}
        for key in data.files:
            value = data[key]
            # Try to parse JSON strings back to dicts
            if isinstance(value, np.ndarray) and value.dtype.kind in ("U", "S"):
                try:
                    value = json.loads(str(value))
                except json.JSONDecodeError:
                    pass
            results[key] = value
        return results

    elif path.suffix == ".json":
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    elif path.suffix == ".pkl":
        with open(path, "rb") as f:
            return pickle.load(f)

    else:
        raise ValueError(f"Unknown file format: {path.suffix}")


class TrialLogger:
    """
    Logger for tracking hyperparameter search trials.

    超参数搜索试验日志记录器。
    """

    def __init__(self, log_dir: Union[str, Path], experiment_name: str = "hyperopt"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name
        self.trials: List[Dict] = []

        # Create log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.log_dir / f"{experiment_name}_{timestamp}.log"

    def log_trial(
        self,
        trial_id: int,
        params: Dict[str, Any],
        result: float,
        aux_data: Optional[Dict] = None,
        status: str = "completed",
    ) -> None:
        """Log a single trial."""
        trial_data = {
            "trial_id": trial_id,
            "params": params,
            "result": result,
            "aux_data": aux_data or {},
            "status": status,
            "timestamp": datetime.now().isoformat(),
        }
        self.trials.append(trial_data)

        # Append to log file
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(trial_data, default=str) + "\n")

    def get_best_trial(self, minimize: bool = True) -> Optional[Dict]:
        """Get the best trial based on result."""
        if not self.trials:
            return None

        completed = [t for t in self.trials if t["status"] == "completed"]
        if not completed:
            return None

        key_fn = lambda t: t["result"]
        return min(completed, key=key_fn) if minimize else max(completed, key=key_fn)

    def save_summary(self, path: Optional[Union[str, Path]] = None) -> Path:
        """Save trial summary."""
        if path is None:
            path = self.log_dir / f"{self.experiment_name}_summary.json"
        else:
            path = Path(path)

        summary = {
            "experiment_name": self.experiment_name,
            "n_trials": len(self.trials),
            "n_completed": len([t for t in self.trials if t["status"] == "completed"]),
            "best_trial": self.get_best_trial(),
            "all_trials": self.trials,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)

        return path


def parallel_map(
    fn: Callable,
    args_list: List[Any],
    n_jobs: int = 1,
    backend: str = "threading",
    verbose: bool = False,
) -> List[Any]:
    """
    Parallel map function with optional progress bar.

    并行 map 函数，支持进度条。

    Parameters
    ----------
    fn : callable
        Function to apply.
    args_list : list
        List of arguments.
    n_jobs : int
        Number of parallel jobs.
    backend : str
        Parallelization backend: 'threading', 'multiprocessing', or 'sequential'.
    verbose : bool
        Show progress bar.

    Returns
    -------
    list
        Results.
    """
    if n_jobs == 1 or backend == "sequential":
        # Sequential execution
        if verbose:
            try:
                from tqdm import tqdm

                args_list = tqdm(args_list, desc="Processing")
            except ImportError:
                pass
        return [fn(args) for args in args_list]

    # Parallel execution
    try:
        from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

        if backend == "threading":
            Executor = ThreadPoolExecutor
        elif backend == "multiprocessing":
            Executor = ProcessPoolExecutor
        else:
            raise ValueError(f"Unknown backend: {backend}")

        n_workers = n_jobs if n_jobs > 0 else os.cpu_count()

        with Executor(max_workers=n_workers) as executor:
            if verbose:
                try:
                    from tqdm import tqdm

                    results = list(
                        tqdm(executor.map(fn, args_list), total=len(args_list), desc="Processing")
                    )
                except ImportError:
                    results = list(executor.map(fn, args_list))
            else:
                results = list(executor.map(fn, args_list))

        return results

    except Exception as e:
        # Fallback to sequential if parallel fails
        print(f"Parallel execution failed ({e}), falling back to sequential")
        return [fn(args) for args in args_list]
