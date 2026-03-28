# 单比特鲁棒脉冲示例指南（纯经典计算）

本文档用于说明仓库内基于 `rpqg/` 的 **单比特鲁棒脉冲准经典计算示例**（`single_qubit_robust`）。

该部分当前仓库中的 `examples/example1/`。

请注意，这条流程与当前仓库主流程有所区别：

- 它依赖仓库内的 `rpqg/` 模块；
- 它 **不使用** 当前主流程中的 `src/`；
- 它是经典计算示例，而不是 `scripts/` + `src/` 的量子经典混合 workflow 的组成部分。

如果你想运行当前仓库的主 workflow，请优先阅读：

- `../README.md`
- `minimal-reproduction-guide.md`
- `../examples/example2/README.md`

---

## 1. 目录定位

### 1.1 这条线路负责什么

该示例展示如何在 **单控制通道 + 单噪声源** 设置下，使用滤波函数方法与 JAX 自动微分来：

1. 优化一个鲁棒的 $\pi$ 脉冲；
2. 从 $\pi$ 推进到 $2\pi$，生成一族控制脉冲；
3. 通过蒙特卡洛仿真验证保真度景观；
4. 在频域分析滤波函数与噪声抑制效果。

### 1.2 与主流程的边界

| 路线 | 主要目录 | 作用 |
| --- | --- | --- |
| 当前主流程 | `src/` + `scripts/` | canonical dataset、QCRL、RIPV、validation、filter analysis |
| 本文档对应线路 | `rpqg/` + `examples/example1/` | 独立的单比特鲁棒脉冲优化与验证示例 |

如果你的目标是：

- 复现实验主链路：看 `src/` / `scripts/` / `example2`
- 理解早期 `rpqg` 风格的单比特鲁棒脉冲方法：看本文档与 `example1`

---

## 2. 快速开始

### 2.1 环境

建议使用仓库根目录提供的统一环境：

```powershell
conda env create -f environment.yml
conda activate vqc-robust-pqg
```

本示例主要依赖：

- Python 3.11（按当前仓库统一环境）
- JAX / JAXlib
- NumPy / SciPy
- Matplotlib
- Optax（用于优化）

### 2.2 最短运行顺序

在仓库根目录执行：

```powershell
python -m examples.example1.optimize_initial
python -m examples.example1.generate_pulse_family
python -m examples.example1.validate_pulses
python -m examples.example1.analyze_filter_function
```

如果想直接跑完整流程，可使用：

```powershell
python -m examples.example1.run_full_workflow
```

如果希望一次性运行验证并保存日志，可使用：

```powershell
python -m examples.example1.run_validation
```

---

## 3. 示例工作流说明

`examples/example1/` 中的推荐工作流如下。

### 3.1 初始优化：`optimize_initial.py`

目标：求解一个鲁棒的 $\pi$ 脉冲参数。

命令：

```powershell
python -m examples.example1.optimize_initial
```

主要输出：

- `examples/example1/Rx_robust_params.npy`

该文件保存优化得到的单个鲁棒脉冲参数，可作为后续生成脉冲族的起点。

### 3.2 生成脉冲族：`generate_pulse_family.py`

目标：从 $\pi$ 脉冲沿参数流形继续推进，生成从 $\pi$ 到 $2\pi$ 的控制参数族。

命令：

```powershell
python -m examples.example1.generate_pulse_family
```

主要输出：

- `examples/example1/thetas.npy`
- `examples/example1/cparams.npy`

其中：

- `thetas.npy`：目标旋转角采样点；
- `cparams.npy`：与各角度对应的控制参数。

### 3.3 蒙特卡洛验证：`validate_pulses.py`

目标：在时域噪声样本下比较鲁棒脉冲与基线脉冲的平均保真度表现。

命令：

```powershell
python -m examples.example1.validate_pulses
```

主要输出通常包括：

- `examples/example1/fidelity_landscape_robust.npz`
- `examples/example1/fidelity_landscape_baseline.npz`

### 3.4 滤波函数分析：`analyze_filter_function.py`

目标：在频域比较鲁棒脉冲与基线脉冲的噪声抑制能力。

命令：

```powershell
python -m examples.example1.analyze_filter_function
```

典型输出为保存在 `figs/` 下的滤波函数相关图像。

### 3.5 可视化：`visualize.py` / `visualize_anime.py`

用于交互式查看脉冲族、对比基线脉冲，以及导出动画。

例如：

```powershell
python -m examples.example1.visualize --comparison
```

---

## 4. `examples/example1/` 文件说明

| 文件 | 作用 |
| --- | --- |
| `config.py` | 系统参数、噪声 PSD 与动力学配置 |
| `pulse.py` | 基于 Fourier basis 的脉冲参数化与生成 |
| `optimize_initial.py` | 求鲁棒 $\pi$ 脉冲 |
| `generate_pulse_family.py` | 生成 $\pi \to 2\pi$ 脉冲族 |
| `validate_pulses.py` | 蒙特卡洛验证 |
| `analyze_filter_function.py` | 滤波函数与 PSD 分析 |
| `visualize.py` | 交互式可视化 |
| `visualize_anime.py` | 动画可视化 |
| `run_full_workflow.py` | 一键串联完整工作流 |
| `run_validation.py` | 一键运行验证并保存日志 |

常见结果文件：

- `Rx_robust_params.npy`
- `thetas.npy`
- `cparams.npy`
- `fidelity_landscape_robust.npz`
- `fidelity_landscape_baseline.npz`

---

## 5. `rpqg/` 模块概览

本示例依赖的核心模块位于 `rpqg/`。

| 模块 | 主要职责 |
| --- | --- |
| `rpqg/core/` | Pauli 矩阵、量子门、脉冲参数化基础组件 |
| `rpqg/noise/` | PSD 建模、噪声样本生成、滤波函数相关实现 |
| `rpqg/optimization/` | 损失函数与优化惩罚项 |
| `rpqg/validation/` | 含噪声演化、保真度与 landscape 评估 |
| `rpqg/visualization/` | 脉冲、景观、滤波函数可视化 |
| `rpqg/hyperopt/` | 超参数搜索相关工具 |
| `rpqg/monitoring/` | 进度与控制台辅助工具 |

如果只关注 `example1`，最常接触的是：

- `rpqg.filter_function`
- `rpqg.noise`
- `rpqg.optimization`
- `rpqg.validation`
- `rpqg.visualization`

---

## 6. 理论与实现对应关系

完整理论请统一参考：`theory-reference.md`。

为避免重复，本文档只保留 **示例实现与理论概念的映射**。

### 6.1 建议阅读方式

如果你在阅读 `example1`，建议按下面顺序对照：

1. 先看 `theory-reference.md` 中的“物理模型”和“代价函数”；
2. 再回到 `examples/example1/config.py` 与 `pulse.py`；
3. 然后看 `optimize_initial.py`、`generate_pulse_family.py`；
4. 最后看 `validate_pulses.py` 与 `analyze_filter_function.py`。

### 6.2 理论概念在 `example1` 中的落点

| 理论概念 | 在本示例中的对应实现 |
| --- | --- |
| 单比特物理模型 | `config.py` 中的时间网格、频率网格、`H0`、`Hcs`、`Vns` |
| Fourier 脉冲参数化 | `pulse.py` 中的脉冲生成逻辑与 7 维参数表示 |
| 滤波函数鲁棒性代价 | `rpqg.filter_function` 与 `optimize_initial.py` 中的损失计算 |
| 平滑度 / 幅度惩罚 | `rpqg.optimization` 与 `optimize_initial.py` |
| 约束推进生成脉冲族 | `generate_pulse_family.py` 中的 projection method |
| 时域验证与频域分析 | `validate_pulses.py` 与 `analyze_filter_function.py` |

---

## 7. 适用场景

推荐在以下场景阅读或运行本示例：

1. 你想单独理解 `rpqg` 形式的鲁棒脉冲设计思路；
2. 你只关心单比特、单噪声源下的经典工作流；
3. 你希望查看与当前 `src/` 主流程不同的纯经典计算实现线路。

如果你想做的是：

- canonical dataset 生成；
- QCRL surrogate 训练；
- surrogate 驱动的 RIPV；
- 统一 `run_dir` 的 artifact 管理；

则应改看主流程文档，而不是本文档。

---

## 8. TODO / 后续扩展

- `multi_qubit_robust` 的纯经典计算示例当前 **未纳入** 本仓库，但其核心功能已在 `rpqg/` 模块中实现。
