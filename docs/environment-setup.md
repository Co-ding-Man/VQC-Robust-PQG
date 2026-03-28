# 环境配置说明

本文档面向 **使用者 / 论文读者**，说明如何创建本项目的最小复现实验环境。

## 1. 推荐环境

当前仓库推荐使用：

- **Conda 环境名**：`vqc-robust-pqg`
- **Python**：`3.11`
- **运行平台**：Windows + CPU 已验证

主流程依赖以下关键库：

- `numpy`
- `scipy`
- `matplotlib`
- `PyYAML`
- `tqdm`
- `jax`
- `jaxlib`
- `optax`
- `mindspore`
- `mindquantum`

其中：

- `mindquantum` 用于 `mq_minimal` 真实量子 QCRL 后端；
- `jax` / `jaxlib` 用于参考模型、validation 和 filter analysis；
- `optax` 用于 `examples/example1/` 与 `rpqg/` 中的优化脚本；
- `PyYAML` 用于配置加载；
- `numpy` / `scipy` / `matplotlib` 用于数值处理与结果导出。

---

## 2. 一键创建环境

仓库根目录已提供：

- `environment.yml`
- `requirements.txt`
- `pyproject.toml`

推荐直接执行：

```powershell
conda env create -f environment.yml
conda activate vqc-robust-pqg
```

创建完成后，可快速检查：

```powershell
python -c "import numpy, scipy, yaml, jax, optax, mindspore, mindquantum; print('ok')"
```

如果你不使用 Conda，也可以使用 pip：

```powershell
python -m pip install -r requirements.txt
```

或者基于 `pyproject.toml` 安装当前源码目录：

```powershell
python -m pip install .
```

---

## 3. 当前锁定的关键版本

当前用于整理环境文件的已知版本如下：

- `python=3.11`
- `numpy=1.26.4`
- `scipy=1.17.0`
- `matplotlib=3.10.8`
- `PyYAML=6.0.3`
- `tqdm=4.67.3`
- `jax=0.7.0`
- `jaxlib=0.7.0`
- `optax=0.2.5`
- `mindspore=2.8.0`
- `mindquantum=0.11.0`

如果你在其他操作系统、CUDA 环境或不同芯片平台复现，建议：

1. 优先保持上述关键库的主版本一致；
2. 如 `mindspore` / `mindquantum` 官方安装要求与本文件冲突，以官方兼容矩阵为准；
3. 调整后记录实际安装版本，并保留新的环境导出文件。

---

## 4. Notebook 相关依赖

本项目主流程不依赖 Notebook。

如果你确实需要交互式环境，可在激活环境后额外安装：

```powershell
conda install ipykernel jupyterlab
```

这些包**不是主流程复现的硬性依赖**，因此未默认写入最小环境文件。

---

## 5. 复现实验前的最小检查

在运行任何主流程脚本前，建议先确认：

```powershell
conda activate vqc-robust-pqg
python -c "import numpy as np; import jax; import optax; import mindquantum; import mindspore; print(np.__version__)"
```

若导入成功，则可继续运行：

- `scripts/generate_canonical_dataset.py`
- `scripts/train_qcrl.py`
- `scripts/run_ripv.py`
- `scripts/validate_family.py`
- `scripts/analyze_filter.py`
- `scripts/run_workflow.py`

---

## 6. 常见说明

### 6.1 为什么推荐 Conda？

因为本项目同时依赖：

- 量子训练后端：`mindquantum`
- 数值 / 自动微分：`jax`
- 科学计算库：`numpy` / `scipy`

用 Conda 更容易稳定管理 Python 版本与底层依赖。

### 6.2 什么时候用 `requirements.txt`，什么时候用 `pyproject.toml`？

- `environment.yml`：推荐的主方式，适合完整复现实验；
- `requirements.txt`：适合已有 Python 环境、只想快速安装运行依赖；
- `pyproject.toml`：适合用标准 Python 打包方式安装当前项目源码，例如 `pip install .`。

对于论文复现，仍优先推荐 `environment.yml`。

### 6.3 环境名一定要叫 `vqc-robust-pqg` 吗？

不一定，但仓库文档默认都使用这个名字。为了减少歧义，建议直接保持一致。
