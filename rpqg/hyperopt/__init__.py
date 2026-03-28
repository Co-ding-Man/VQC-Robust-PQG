"""
Hyperparameter optimization and sensitivity analysis module.

This module provides tools for:
1. Hyperparameter search (Grid, Random, Bayesian/Optuna)
2. Sensitivity analysis (seed sweeps, parameter sensitivity)
3. Robustness validation across random seeds

超参数优化与灵敏度分析模块。

本模块提供以下功能：
1. 超参数搜索（网格、随机、贝叶斯/Optuna）
2. 灵敏度分析（种子扫描、参数敏感度）
3. 跨随机种子的鲁棒性验证
"""

from .config import HyperConfig, SearchSpace
from .search import (
    GridSearcher,
    OptunaSearcher,
    RandomSearcher,
    run_hyperparameter_search,
)
from .sensitivity import (
    ParameterSensitivityAnalyzer,
    SeedSweeper,
    run_sensitivity_analysis,
)
from .utils import (
    create_trial_id,
    load_search_results,
    save_search_results,
    set_global_seed,
)

__all__ = [
    # Configuration
    "HyperConfig",
    "SearchSpace",
    # Search methods
    "GridSearcher",
    "RandomSearcher",
    "OptunaSearcher",
    "run_hyperparameter_search",
    # Sensitivity analysis
    "SeedSweeper",
    "ParameterSensitivityAnalyzer",
    "run_sensitivity_analysis",
    # Utilities
    "set_global_seed",
    "create_trial_id",
    "save_search_results",
    "load_search_results",
]
