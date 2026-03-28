# rpqg - Robust Parametric Quantum Gates Core Library / 鲁棒参数量子门核心库

The `rpqg` package provides the core functionality for designing and evaluating quantum control pulses that are robust against time-varying stochastic noise.

`rpqg` 包提供了设计和评估对时变随机噪声具有鲁棒性的量子控制脉冲的核心功能。

---

## Module Overview | 模块概览

```text
rpqg/
├── core/           # Fundamental quantum computing primitives | 基础量子计算组件
├── noise/          # Noise modeling and filter function | 噪声建模与滤波函数
├── optimization/   # Loss functions and optimization utilities | 损失函数与优化工具
├── validation/     # Pulse evaluation and fidelity calculation | 脉冲评估与保真度计算
├── visualization/  # Plotting utilities | 绘图工具
├── hyperopt/       # Hyperparameter optimization & sensitivity analysis | 超参数优化与灵敏度分析
├── monitoring/     # Progress and experiment monitoring | 进度与实验监控
└── filter_function.py  # Unified filter-function implementation | 统一滤波函数实现
```

---

## rpqg.core - Core Components | 核心组件

Fundamental building blocks for quantum control.

量子控制的基础构建块。

### Constants | 常量

```python
from rpqg.core import sx, sy, sz, I2, ZERO_2x2

# Pauli matrices (2x2 complex)
sx  # σₓ
sy  # σᵧ
sz  # σ_z
I2  # 2x2 identity
ZERO_2x2  # 2x2 zero matrix
```

### Quantum Gates | 量子门

```python
from rpqg.core import Rx, Ry, Rz, rotation_gate

# Rotation gates | 旋转门
U = Rx(theta)  # exp(-i θ σₓ/2)
U = Ry(theta)  # exp(-i θ σᵧ/2)
U = Rz(theta)  # exp(-i θ σ_z/2)

# General rotation | 通用旋转
U = rotation_gate(theta, axis='x')  # axis ∈ {'x', 'y', 'z'}
```

### Pulse Parameterization | 脉冲参数化

```python
import jax.numpy as jnp
from rpqg.core import FourierSin2Pulse, MultiChannelFourierPulse

ts = jnp.linspace(0.0, 50.0, 501)

# Single-channel pulse generator | 单通道脉冲生成器
pulse_gen = FourierSin2Pulse(Tf=50.0, n_basis=3)
params = jnp.array([a0, a1, a2, a3, phi1, phi2, phi3])
ucs_ts = pulse_gen(params, ts)  # shape: (1, Nt+1)

# Multi-channel pulse generator | 多通道脉冲生成器
multi_pulse_gen = MultiChannelFourierPulse(Tf=50.0, n_basis=3, n_channels=2)
multi_params = jnp.zeros(multi_pulse_gen.n_params)
multi_ucs_ts = multi_pulse_gen(multi_params, ts)  # shape: (2, Nt+1)
```

---

## rpqg.noise - Noise Modeling | 噪声建模

Tools for defining noise power spectral densities and computing filter functions.

定义噪声功率谱密度和计算滤波函数的工具。

### Power Spectral Density Functions | 功率谱密度函数

```python
from rpqg.noise import (
    lorentzian_psd,
    lorentzian_multi_psd,
    white_noise_psd,
    pink_noise_psd,
    normalize_psd,
)

# Single Lorentzian | 单洛伦兹
psd = lorentzian_psd(sigma=1.0, gamma=0.01, omega_0=0.0)

# Multi-peak Lorentzian | 多峰洛伦兹
params = [(1.0, 0.005, 0.0), (0.5, 0.01, 0.5)]  # (sigma, gamma, omega_0)
psd = lorentzian_multi_psd(params)

# White noise | 白噪声
psd = white_noise_psd(sigma=1.0)

# Normalize PSD | 归一化 PSD
psd_normalized = normalize_psd(psd, freq_range=(0, 10), method='trapz')
```

### Noise Sample Generation | 噪声样本生成

```python
from rpqg.noise import (
    generate_noise_trigonometric,
    generate_noise_batch,
    generate_noise_multi_channel,
)

# Generate single noise realization | 生成单个噪声实现
t, noise = generate_noise_trigonometric(
    target_psd_func=psd,
    freq_range=(omega_min, omega_max),
    fs=sampling_rate,
    duration=duration,
    num_freqs=500,
    seed=42,
)

# Generate batch of noise samples | 批量生成噪声样本
noise_batch = generate_noise_batch(
    target_psd_func=psd,
    freq_range=(omega_min, omega_max),
    fs=sampling_rate,
    duration=duration,
    num_samples=100,
    num_freqs=500,
    seed=42,
)

# Generate multi-channel Monte Carlo noise | 生成多通道 Monte Carlo 噪声
t, multi_noise = generate_noise_multi_channel(
    psd_funcs=[psd_x, psd_y, psd_z],
    freq_range=(omega_min, omega_max),
    fs=sampling_rate,
    duration=duration,
    n_samples=100,
    num_freqs=500,
    seed=42,
)
```

### Filter Function Calculation | 滤波函数计算

```python
from rpqg.filter_function import calcu_robust_infide_Vns, calcu_psd_Vns

# Compute robust infidelity | 计算鲁棒不保真度
roi_result = calcu_robust_infide_Vns(
    ucs_ts,
    S_Vns_ws=S_Vns_ws,
    return_structured=True,
    **dynamics_config,
)
total_infidelity = roi_result.total_infidelity
per_channel_infidelity = roi_result.infidelities

# Compute filter function | 计算滤波函数
ff_result = calcu_psd_Vns(ucs_ts, **dynamics_config)
F_ws = ff_result.filter_functions
```

---

## rpqg.optimization - Optimization Tools | 优化工具

Loss functions and utilities for pulse optimization.

脉冲优化的损失函数和工具。

### Loss Functions | 损失函数

```python
from rpqg.core import Rx
from rpqg.optimization import (
    create_loss_function,
    create_loss_function_v2,
    smoothness_penalty,
    amplitude_penalty,
    pulse_area_loss,
    gate_fidelity_loss,
)

# Single-channel loss factory | 单通道损失工厂
loss_fn, grad_fn = create_loss_function(
    pulse_fn=circ_pulse,
    calcu_robust_infide_fn=calcu_robust_infide_Vns,
    dynm_config=dynamics_config,
    S_Vns_ws=S_Vns_ws,
    target_area=jnp.pi,
)

# Generalized multi-channel / gate-target loss | 多通道/门约束损失工厂
loss_fn_v2, grad_fn_v2 = create_loss_function_v2(
    pulse_fn=circ_pulse,
    calcu_robust_infide_fn=calcu_robust_infide_Vns,
    dynm_config=dynamics_config,
    S_Vns_ws=S_Vns_ws,
    U_target=Rx(jnp.pi),
)

# Individual penalties | 单独惩罚项
smooth_loss = smoothness_penalty(ucs_ts, dts)
amp_loss = amplitude_penalty(ucs_ts)
area_loss = pulse_area_loss(ucs_ts, dts, target_area=jnp.pi)
gate_loss = gate_fidelity_loss(U_actual, U_target)
```

---

## rpqg.validation - Validation Tools | 验证工具

Tools for evaluating pulse performance under noisy conditions.

评估噪声条件下脉冲性能的工具。

### Quantum Evolution | 量子演化

```python
from rpqg.validation import (
    evolve_with_noise,
    evolve_batch,
    evolve_unitary_with_noise,
)

# Single noisy evolution | 单次含噪声演化
rho_final = evolve_with_noise(
    ucs_ts=pulse,
    noise_ts=noise,
    rho0=initial_state,
    dts=time_steps,
    H0=drift_hamiltonian,
    Hcs=control_hamiltonians,
    Vns=noise_operators,
)

# Batch evolution (vectorized) | 批量演化（向量化）
rho_finals = evolve_batch(
    ucs_ts=pulse,
    noise_samples=noise_batch,
    rho0=initial_state,
    dts=time_steps,
    H0=H0, Hcs=Hcs, Vns=Vns,
)
```

### Fidelity Computation | 保真度计算

```python
from rpqg.validation import (
    state_fidelity,
    gate_fidelity,
    compute_average_fidelity,
    compute_average_gate_fidelity,
    compute_fidelity_statistics,
)

# State fidelity | 态保真度
fid = state_fidelity(rho, target_state)

# Gate fidelity | 门保真度
fid = gate_fidelity(U_actual, U_target)

# Monte Carlo average fidelity | Monte Carlo 平均门保真度（统一后的默认含义）
avg_fid = compute_average_fidelity(
    ucs_ts, noise_samples, U_target, rho0, dts, H0, Hcs, Vns
)

# Monte Carlo average gate fidelity | Monte Carlo 平均门保真度
avg_gate_fid = compute_average_gate_fidelity(
    ucs_ts, noise_samples, U_target, dts, H0, Hcs, Vns
)

# Fidelity statistics | 门保真度统计
stats = compute_fidelity_statistics(...)
# stats = {'mean': ..., 'std': ..., 'min': ..., 'max': ..., 'all_fidelities': ...}
```

### Fidelity Landscape | 保真度景观

```python
from rpqg.validation import (
    generate_fidelity_landscape,
    generate_noise_sweep,
    compare_pulse_methods,
    interpolate_params,
)

# Generate fidelity landscape | 生成保真度景观
results = generate_fidelity_landscape(
    pulse_fn=circ_pulse,
    params_fn=interpolate_params(thetas, cparams),
    target_fn=get_target_gate,
    theta_range=(np.pi, 2*np.pi),
    noise_strengths=np.linspace(0, 0.3, 20),
    noise_samples=normalized_noise,
    n_thetas=50,
    **dynamics_args,
)

# Compare different methods | 比较不同方法
comparison = compare_pulse_methods(
    methods={'Robust': robust_pulse_fn, 'Baseline': baseline_pulse_fn},
    target=target_state,
    noise_strengths=strengths,
    noise_samples=samples,
    **dynamics_args,
)
```

---

## rpqg.visualization - Visualization Tools | 可视化工具

Plotting utilities for pulse analysis and presentation.

用于脉冲分析和展示的绘图工具。

### Landscape Visualization | 景观可视化

```python
from rpqg.visualization import (
    plot_fidelity_heatmap,
    plot_infidelity_heatmap,
    plot_fidelity_curves,
    plot_method_comparison,
    plot_landscape_summary,
)

# Fidelity heatmap | 保真度热力图
fig, ax = plot_fidelity_heatmap(
    target_angles, noise_strengths, fidelities,
    title="Fidelity Landscape", cmap="viridis"
)

# Method comparison | 方法对比
fig, ax = plot_method_comparison(
    noise_strengths, results,
    title="Robust vs Baseline"
)
```

### Pulse Visualization | 脉冲可视化

```python
from rpqg.visualization import (
    plot_pulse_waveform,
    plot_pulse_comparison,
    plot_pulse_family,
    plot_pulse_with_area,
)

# Single pulse | 单个脉冲
fig, ax = plot_pulse_waveform(ts, pulse, title="Robust Pulse")

# Pulse comparison | 脉冲对比
fig, ax = plot_pulse_comparison(
    ts, {'Robust': robust_pulse, 'Baseline': baseline_pulse}
)

# Pulse family with colormap | 带颜色映射的脉冲族
fig, ax = plot_pulse_family(ts, pulses, angles, cmap="viridis")
```

### Parameter Visualization | 参数可视化

```python
from rpqg.visualization import (
    plot_params_vs_angle,
    plot_amplitude_phase_separate,
    plot_amplitude_phase_dual_axis,
)

# All parameters | 所有参数
fig, ax = plot_params_vs_angle(thetas, cparams)

# Amplitude/phase separated | 幅度/相位分离
fig, axes = plot_amplitude_phase_separate(thetas, cparams, n_amplitude=4)
```

### Filter Function Visualization | 滤波函数可视化

```python
from rpqg.visualization import (
    plot_filter_function,
    plot_ff_comparison,
    plot_ff_with_psd,
    plot_pulse_and_ff,
    plot_robust_infidelity_breakdown,
)

# FF comparison with PSD | 滤波函数与 PSD 对比
fig, ax = plot_ff_comparison(
    ws, {'Robust': FF_robust, 'Baseline': FF_baseline},
    psd=noise_psd
)

# Pulse and FF side-by-side | 脉冲与滤波函数并排
fig, axes = plot_pulse_and_ff(ts, pulse, ws, FF, psd=noise_psd)

# Infidelity breakdown | 不保真度分解
fig, axes = plot_robust_infidelity_breakdown(ws, FF, psd)
```

---

## rpqg.hyperopt - Hyperparameter Optimization | 超参数优化

Tools for hyperparameter search and sensitivity analysis.

超参数搜索和灵敏度分析工具。

### Search Methods | 搜索方法

```python
from rpqg.hyperopt import (
    HyperConfig,
    SearchSpace,
    run_hyperparameter_search,
    GridSearcher,
    RandomSearcher,
    OptunaSearcher,
)

# Define search space | 定义搜索空间
config = HyperConfig(
    search_spaces=[
        SearchSpace("lr_init", "log_float", low=1e-5, high=1e-2, default=1e-3),
        SearchSpace("alpha", "log_float", low=1e-6, high=1e-2, default=1e-4),
        SearchSpace("gamma", "log_float", low=1e-4, high=1e-1, default=3e-2),
        SearchSpace("optimizer", "categorical", choices=["adam", "sgd"]),
    ],
    objective="minimize",
    n_trials=100,
)

# Or use default config | 或使用默认配置
config = HyperConfig.default_robust_pulse()

# Define objective function | 定义目标函数
def objective(params):
    # Train with params and return (loss, aux_data)
    loss = train_with_hyperparams(**params)
    return loss, {"final_loss": loss}

# Run search | 运行搜索
result = run_hyperparameter_search(
    config=config,
    objective_fn=objective,
    method="optuna",  # or "grid", "random"
    log_dir="./hyperopt_logs",
    seed=42,
)

print(f"Best params: {result.best_params}")
print(f"Best value: {result.best_value}")
```

### Sensitivity Analysis | 灵敏度分析

```python
from rpqg.hyperopt import (
    run_sensitivity_analysis,
    SeedSweeper,
    ParameterSensitivityAnalyzer,
)

# Seed sweep - test robustness across random seeds
# 种子扫描 - 测试跨随机种子的鲁棒性
config = HyperConfig.sensitivity_analysis(n_seeds=50)

results = run_sensitivity_analysis(
    objective_fn=objective,
    config=config,
    analysis_type="seed_sweep",  # or "parameter", "both"
    seeds=list(range(50)),
    output_dir="./sensitivity_results",
)

# Check robustness | 检查鲁棒性
for name, res in results["seed_sweep"].items():
    print(f"{name}: CV = {res.cv:.2%}")
    print(f"  Is robust (CV < 10%): {res.is_robust(0.1)}")

# Manual seed sweep | 手动种子扫描
sweeper = SeedSweeper(
    objective_fn=objective,
    base_params={"lr": 1e-3, "alpha": 1e-4},
    seed_param_names=["optim_seed", "noise_seed"],
)

result = sweeper.sweep_single_seed("optim_seed", list(range(20)))
print(f"Mean: {result.mean:.4f} ± {result.std:.4f}")
print(f"Best seed: {result.best_seed}")

# Parameter sensitivity | 参数灵敏度
analyzer = ParameterSensitivityAnalyzer(
    objective_fn=objective,
    search_spaces=config.search_spaces,
    baseline_params=config.get_defaults(),
)

# Analyze single parameter | 分析单个参数
result = analyzer.analyze_parameter("gamma", n_points=10)
print(f"Sensitivity index: {result.sensitivity_index:.4f}")

# Rank all parameters by sensitivity | 按灵敏度排序所有参数
all_results = analyzer.analyze_all(n_points=5)
ranking = analyzer.rank_parameters(all_results)
for name, idx in ranking:
    print(f"  {name}: {idx:.4f}")
```

### Utilities | 工具函数

```python
from rpqg.hyperopt import (
    set_global_seed,
    save_search_results,
    load_search_results,
    create_trial_id,
)

# Set reproducible seed | 设置可复现的种子
set_global_seed(42)

# Save/load results | 保存/加载结果
save_search_results(results, "my_results", format="npz")  # or "json", "pickle"
loaded = load_search_results("my_results.npz")

# Create unique trial ID | 创建唯一试验 ID
trial_id = create_trial_id({"lr": 1e-3, "alpha": 1e-4})
```

---

## Dynamics Configuration | 动力学配置

Most functions require a dynamics configuration dictionary:

大多数函数需要一个动力学配置字典：

```python
dynamics_config = {
    "dim": 2,                          # Hilbert space dimension | 希尔伯特空间维度
    "ts": ts,                          # Time points | 时间点
    "dts": jnp.diff(ts),               # Time step sizes | 时间步长
    "ws": ws,                          # Frequency sampling points | 频率采样点
    "H0": ZERO_2x2,                    # Drift Hamiltonian | 漂移哈密顿量
    "Hcs": jnp.array([sx / 2.0]),      # Control Hamiltonians | 控制哈密顿量
    "Vns": jnp.array([sz / 2.0]),      # Noise coupling operators | 噪声耦合算符
    "P": jnp.array([[1, 0], [0, 0]]),  # Target projector (optional) | 目标投影（可选）
    "S_Vns_ws": S_ws,                  # Noise PSD values | 噪声 PSD 值
}
```

---

## Example Workflow | 示例工作流

```python
import jax
import jax.numpy as jnp

from rpqg.core import sx, sz, ZERO_2x2, FourierSin2Pulse
from rpqg.filter_function import calcu_robust_infide_Vns
from rpqg.noise import lorentzian_multi_psd, normalize_psd
from rpqg.optimization import create_loss_function

# Enable 64-bit precision | 启用 64 位精度
jax.config.update("jax_enable_x64", True)

# 1. Setup | 设置
Tf, Nt = 50.0, 500
ts = jnp.linspace(0, Tf, Nt + 1)
ws = jnp.linspace(0, 10, 1000)

# 2. Noise PSD | 噪声 PSD
noise_params = [(1.0, 0.005, 0.0), (0.5, 0.01, 0.5)]
noise_psd = lorentzian_multi_psd(noise_params)
S_ws = normalize_psd(noise_psd, (0, 10))(ws)

# 3. Dynamics config | 动力学配置
config = dict(dim=2, ts=ts, dts=jnp.diff(ts), ws=ws,
              H0=ZERO_2x2, Hcs=jnp.array([sx/2]), Vns=jnp.array([sz/2]),
              P=jnp.eye(2, dtype=complex))

# 4. Pulse generator | 脉冲生成器
pulse_gen = FourierSin2Pulse(Tf=Tf, n_basis=3)

def pulse_fn(params):
    return pulse_gen(params, ts)

# 5. Loss function | 损失函数
loss_fn, grad_fn = create_loss_function(
    pulse_fn=pulse_fn,
    calcu_robust_infide_fn=calcu_robust_infide_Vns,
    dynm_config=config,
    S_Vns_ws=jnp.array([S_ws]),
    target_area=jnp.pi,
)

# 6. Evaluate | 评估
params = jnp.zeros(7)
(loss_value, aux), grads = grad_fn(params)

print(f"Initial loss: {loss_value:.6f}")
print(f"Initial robust infidelity: {jnp.sum(aux['psd_loss']):.6e}")
```

---

## API Reference | API 参考

For detailed API documentation, see the docstrings in each module or use:

详细的 API 文档请查看各模块的文档字符串，或使用：

```python
help(rpqg.validation.compute_average_gate_fidelity)
```
