# 最小复现实验指南（量子+经典混合）

本项目的全流程：

1. 训练 QCRL surrogate；
2. 用 surrogate 驱动 RIPV；
3. 做 validation landscape；
4. 做 filter analysis；
5. 理解配置文件和输出工件代表的实际功能效果。

---

## 1. 这套流程实际在做什么

本项目的主流程可以概括为：

```text
canonical 数据集
  -> 训练 surrogate: C -> R(C)
  -> surrogate 提供 R(C), grad R(C)
  -> 结合 theta(C), grad theta(C) 做 RIPV
  -> 输出参数轨迹 trajectory.npz
  -> 对 trajectory 做 validation / filter analysis
```

其中：

- `C` 是 7 维控制参数：
  - `[a0, a1, a2, a3, phi1, phi2, phi3]`
- `R(C)` 是鲁棒性代价函数（当前固定为 `psd_loss_total`）
- `theta(C)` 是经典 oracle 给出的目标门参数

这条链路的意义是：

1. 先用数据训练一个能近似 `R(C)` 的 surrogate；
2. 再利用 surrogate 提供的梯度，在 RIPV 中沿着“尽量不破坏鲁棒性”的方向推进 `theta`；
3. 最后对得到的脉冲家族做验证和滤波函数分析。

---

## 2. 环境准备

当前推荐环境：

- 使用仓库根目录的 `environment.yml` 创建 Conda 环境；
- 详细说明见 `docs/environment-setup.md`。

```powershell
conda env create -f environment.yml
conda activate vqc-robust-pqg
```

从仓库根目录运行脚本：

```powershell
cd /path/to/VQC-robust-PQG
```

如果你只想先检查某份配置会生成什么样的 MindQuantum 电路，而不想运行训练，可直接执行：

```powershell
conda activate vqc-robust-pqg
python scripts/print_circuit.py --config examples/example2/config.yaml
```

这会导出：

- `circuit_summary.txt`
- `circuit.svg`（若支持）

---

## 3. 你需要准备的输入

当前最推荐的方式是：**先生成 canonical 数据集，再把生成出来的 `.npz` 路径写进训练配置。**

至少需要两类输入：

### 3.1 QCRL 训练数据集

训练脚本所需的 `.npz`，至少包含：

- `controls`: shape `(N, 7)`
- `costs`: shape `(N,)`

配置中对应：

```yaml
data:
  qcrl_dataset_files:
    - path/to/dataset.npz
  cost_name_expected: psd_loss_total
  required_keys:
    controls: controls
    costs: costs
```

如果你还没有数据集，当前仓库已经提供 canonical 数据集生成脚本：

```powershell
conda activate vqc-robust-pqg
python scripts/generate_canonical_dataset.py `
  --num-samples 512 `
  --output-dir scratch/generated_sqr_dataset
```

默认会输出：

- `dataset_full.npz`
- `train.npz`
- `val.npz`
- `test.npz`
- `metadata.json`

然后把其中一个或多个 `.npz` 写到配置里，例如：

```yaml
data:
  qcrl_dataset_files:
    - scratch/generated_sqr_dataset/train.npz
    - scratch/generated_sqr_dataset/val.npz
    - scratch/generated_sqr_dataset/test.npz
```

### 3.2 RIPV 初始 seed

RIPV 需要一个初始控制参数。当前主流程推荐：

- 直接 inline 写在配置里；
- 或使用 canonical `.npz` seed。

`.npy` 也支持，但更适合作为历史文件导入方式。

如果你确实希望继续使用 `.npy` seed，仓库主体中已内置一份：

```text
src/reference/sqr/assets/Rx_robust_params.npy
```

同时也提供了更推荐的 canonical seed 文件：

```text
src/reference/sqr/assets/Rx_robust_seed.npz
```

当前可用：

- inline
- canonical `.npz`
- `.npy`

最推荐的最小写法：

```yaml
ripv:
  initial_control:
    source: inline
    inline_control: [-0.40744108, -1.31139457, -1.05872405, -0.26162016, 0.16287045, 0.29961431, -0.30800274]
    theta0: 3.141592653589793
```

若改用内置 `.npy`，则可写成：

```yaml
ripv:
  initial_control:
    source: npy
    file_path: src/reference/sqr/assets/Rx_robust_params.npy
    theta0: 3.141592653589793
```

若改用更推荐的 canonical `.npz` seed，则可写成：

```yaml
ripv:
  initial_control:
    source: npz
    file_path: src/reference/sqr/assets/Rx_robust_seed.npz
    theta0: 3.141592653589793
```

---

## 4. 最小 smoke 流程

当前更推荐直接从以下两份用户模板出发：

- `examples/config.yaml.example`
- `examples/example2/config.yaml`

其中：

- `examples/config.yaml.example`：更适合作为你自己的新实验模板；
- `examples/example2/config.yaml`：更适合作为带详细注释的完整 workflow 示例。

### 4.1 训练

```powershell
conda activate vqc-robust-pqg
python scripts/train_qcrl.py --config scratch/canonical_smoke/smoke_config_mq.yaml
```

如果你面向公开仓库复现，建议替换为：

```powershell
conda activate vqc-robust-pqg
python scripts/train_qcrl.py --config examples/example2/config.yaml --run-dir scratch/example2-workflow
```

训练完成后，核心输出包括：

- `checkpoints/surrogate_checkpoint.npz`
- `checkpoints/surrogate_checkpoint.manifest.json`
- `checkpoints/mq_backend_summary.json`
- `metrics/training_context_summary.json`
- `metrics/training_history.npz`
- `metrics/training_artifacts_manifest.json`
- `predictions/test_predictions.npz`
- `predictions/test_gradient_comparison.npz`（若启用 `eval.export_gradients.enabled`）

这些文件的含义见第 7 节。

### 4.2 运行 RIPV（surrogate 模式）

找到训练输出目录中的 checkpoint 后执行：

```powershell
conda activate vqc-robust-pqg
python scripts/run_ripv.py `
  --config scratch/canonical_smoke/smoke_config_mq.yaml `
  --provider surrogate `
  --checkpoint <训练输出目录>\checkpoints\surrogate_checkpoint.npz
```

输出核心文件：

- `ripv/trajectory.npz`

若配置中启用：

```yaml
ripv:
  gradient_compare:
    enabled: true
```

并且本次 RIPV 使用：

```text
--provider surrogate
```

则还会额外输出：

- `ripv/gradient_comparison.npz`
- `ripv/value_comparison.npz`

### 4.3 做 validation landscape

```powershell
conda activate vqc-robust-pqg
python scripts/validate_family.py `
  --config scratch/canonical_smoke/smoke_config_mq.yaml `
  --trajectory <RIPV输出目录>\ripv\trajectory.npz
```

输出核心文件：

- `metrics/fidelity_landscape_robust.npz`
- `metrics/fidelity_landscape_baseline.npz`（若 baseline 启用）
- `metrics/validation_summary.json`

其中 `fidelity_landscape_*.npz` 当前除平均门保真度外，也会导出：

- `std_fidelities`

用于表示每个 `theta × noise_strength` 网格点上，Monte Carlo 噪声样本下保真度的标准差。

### 4.4 做 filter analysis

```powershell
conda activate vqc-robust-pqg
python scripts/analyze_filter.py `
  --config scratch/canonical_smoke/smoke_config_mq.yaml `
  --trajectory <RIPV输出目录>\ripv\trajectory.npz
```

输出核心文件：

- `metrics/filter_analysis_single.npz`
- `metrics/filter_analysis_summary.json`

---

## 5. 配置文件应该怎么写

最重要的是先理解 **哪些字段必须改，哪些字段通常不用动**。

### 5.1 你通常必须改的字段

#### 数据路径

```yaml
data:
  qcrl_dataset_files:
    - path/to/your_dataset.npz
```

#### 模型规模与读出

```yaml
model:
  name: small_reupload_ring        # 或 medium_reupload_cz
  n_qubits: 4
  n_blocks: 2
  readout:
    head_type: single_observable   # 或 linear_z_expectation
    observable: z0
```

#### 训练后端

```yaml
train:
  backend: mq_minimal              # 真实量子后端
```

如果只是先 dry-run，可以先用：

```yaml
train:
  backend: scaffold
```

#### RIPV 初始 seed 与扫描范围

```yaml
ripv:
  initial_control:
    source: inline
    inline_control: [-0.40744108, -1.31139457, -1.05872405, -0.26162016, 0.16287045, 0.29961431, -0.30800274]
    theta0: 3.141592653589793
  theta_scan:
    start: 3.141592653589793
    target: 3.241592653589793
    delta: 0.02
```

#### 输出目录

```yaml
artifacts:
  root_dir: outputs/
  run_name_pattern: "{date}-{experiment_name}-{model_name}"
```

### 5.2 建议重点理解的字段

#### `model.readout`

两种最常用模式：

##### 单观测值读出

```yaml
readout:
  head_type: single_observable
  observable: z0
```

功能效果：

- 输出只基于一个局部 observable；
- 结构简单，适合 baseline 或 smoke。

##### 多局部 `Z` + 线性读出

```yaml
readout:
  head_type: linear_z_expectation
  observables: [z0, z1, z2, z3]
  trainable_weights: true
  trainable_bias: true
```

功能效果：

- surrogate 可以组合多个局部 `Z` 期望值；
- 表达能力更强；
- 当前是 `mq_minimal` 的推荐增强模式。

#### `data.sampling.max_samples`

```yaml
sampling:
  max_samples: 12
```

#### `eval.export_gradients`

```yaml
eval:
  export_gradients:
    enabled: true
    sample_count: 8
```

功能效果：

- 在训练评估阶段，从 test split 中选取若干样本；
- 计算 surrogate gradient 与 exact/reference gradient；
- 导出 `predictions/test_gradient_comparison.npz`；
- 用于判断 surrogate 的局部几何是否已经足够支撑 RIPV。

#### `ripv.gradient_compare`

```yaml
ripv:
  gradient_compare:
    enabled: true
```

功能效果：

- 在 surrogate RIPV 完成后，基于 surrogate 实际走过的 `controls_path`；
- 逐点比较 surrogate vs exact 的 gradient 和 value；
- 导出：
  - `ripv/gradient_comparison.npz`
  - `ripv/value_comparison.npz`

这比单独比较测试集更贴近 RIPV 真正访问到的控制空间区域。

#### 独立 RIPV ablation 分析（不影响主流程）

如果你想进一步说明“surrogate 提供的梯度方向确实有效”，建议使用独立分析脚本：

```powershell
python scripts/run_ripv_ablation.py \
  --config path/to/config.yaml \
  --run-dir scratch/test_2/outputs/workflow-001 \
  --checkpoint path/to/surrogate_checkpoint.npz \
  --modes exact_projected surrogate_projected random_projected theta_direct \
  --random-seeds 0 1 2 3
```

这个入口有几个特点：

- **不新增 YAML schema**，直接复用现有 `ripv.theta_scan`、`ripv.projector`、`ripv.stability` 与初始 seed；
- **不影响主流程**，所有输出都写到 `<run_dir>/analysis/ripv_ablation/`；
- **纯经典求解**，轨迹生成后统一用 exact cost 做复评；
- 重点对比四类模式：
  - `exact_projected`：reference；
  - `surrogate_projected`：主实验；
  - `random_projected`：负对照，证明“不是任意方向正交化都行”；
  - `theta_direct`：消融，验证“不做投影直接沿 `grad_theta` 更新”会不会更容易破坏鲁棒性。

默认输出包括：

- `analysis/ripv_ablation/<mode>/trajectory.npz`
- `analysis/ripv_ablation/<mode>/exact_eval.npz`
- `analysis/ripv_ablation/summary.json`

如果 `random_projected` 启用多个 seed，则会写成：

- `analysis/ripv_ablation/random_projected/seed-000/trajectory.npz`
- `analysis/ripv_ablation/random_projected/seed-000/exact_eval.npz`
- `...`

#### 单角度 ablation pulse validation

如果你想进一步比较这些 ablation trajectory 在某一给定角度下的真实噪声鲁棒性，可以继续运行：

```powershell
python scripts/run_ripv_ablation_validation.py \
  --config path/to/config.yaml \
  --run-dir scratch/test_2/outputs/workflow-001 \
  --theta 3.1415926 \
  --aggregate-random \
  --include-baseline
```

这个入口会：

- 自动读取 `analysis/ripv_ablation/` 下的各类 trajectory；
- 在给定 `theta` 处插值出对应 control；
- 对每条 pulse 在 `validation.noise_strengths` 上计算 fidelity 曲线；
- 将结果写到 `analysis/ripv_ablation_validation/`。

默认输出包括：

- `analysis/ripv_ablation_validation/<label>/single_theta_landscape.npz`
- `analysis/ripv_ablation_validation/random_projected/aggregate_single_theta_landscape.npz`（启用 `--aggregate-random` 时）
- `analysis/ripv_ablation_validation/baseline/single_theta_landscape.npz`（启用 `--include-baseline` 时）
- `analysis/ripv_ablation_validation/summary.json`

功能效果：

- 用于 smoke 和快速调试；
- 不会改变数据 schema，只会限制实际参与训练的样本数。

#### `train.gradient_clip` / `train.early_stopping`

```yaml
gradient_clip:
  enabled: true
  max_norm: 1.0
early_stopping:
  enabled: true
  patience: 4
```

功能效果：

- 提高 `mq_minimal` 训练稳定性；
- 尤其适合当前逐样本量子训练路径。

---

## 6. 如何理解输出工件

### 6.1 训练阶段

#### `surrogate_checkpoint.npz`

真正的模型权重、transform 状态和模型摘要。

#### `surrogate_checkpoint.manifest.json`

方便快速查看：

- backend 版本
- ansatz 名称
- observable 列表
- 参数规模

适合不加载 checkpoint 时做检查。

#### `mq_backend_summary.json`

只对 `mq_minimal` 有意义，记录：

- observable 数量
- variational 参数数量
- training/profile 摘要
- `predict_batch_time_ms`
- `input_grad_time_ms`

#### `training_context_summary.json`

更偏“这次训练 run 的总览”：

- 训练/验证/测试集大小
- best epoch / best val loss
- backend metadata
- test metrics

#### `training_history.npz`

用于画训练曲线或离线分析：

- `train_loss`
- `val_loss`
- `learning_rate`
- `grad_norm`
- `meta_json`

#### `training_artifacts_manifest.json`

一次训练 run 的“目录索引”。

如果你想从结果倒推这次实验有哪些核心文件，优先看这个。

### 6.2 RIPV 阶段

#### `trajectory.npz`

最重要的 RIPV 结果文件，里面记录：

- `controls_path`
- `theta_path`
- `cost_path`
- `grad_cost_path`
- `grad_theta_path`
- `projected_theta_grad_path`
- `step_path`

它表示：

- 参数怎样随扫描推进而变化；
- surrogate 预测的鲁棒性代价是否被尽量保持；
- `theta` 是否按预期向目标推进。

#### `analysis/ripv_ablation/`

如果运行 `scripts/run_ripv_ablation.py`，则会额外生成一组 **分析专用** 工件：

- `<mode>/trajectory.npz`
  - 保存该模式实际走过的 `theta_path`、`controls_path`、`theta_grad_path`、`driver_grad_path`、`projected_theta_grad_path`、`step_path`；
- `<mode>/exact_eval.npz`
  - 保存统一 exact 复评得到的 `exact_cost_path`、`exact_grad_cost_path`、`cost_drift_path` 等；
- `summary.json`
  - 汇总各模式是否到达目标角度、exact cost 漂移、以及相对 `exact_projected` 的轨迹偏差。

这组工件的目标不是替代主流程 RIPV 输出，而是回答：

- surrogate 的 cost-gradient 几何，是否真的比随机方向更有用；
- 投影机制本身是否必要；
- 在统一 exact 评判标准下，哪条轨迹更能保持鲁棒性。

#### `analysis/ripv_ablation_validation/`

如果运行 `scripts/run_ripv_ablation_validation.py`，则会额外生成单角度 pulse validation 工件：

- `<label>/single_theta_landscape.npz`
  - 保存该 trajectory 在指定 `theta` 下，随 `noise_strengths` 变化的 `avg_fidelities`、`avg_infidelities` 与 `std_fidelities`；
- `random_projected/aggregate_single_theta_landscape.npz`
  - 对多 seed 随机负对照进行均值/方差聚合；
- `summary.json`
  - 汇总每条曲线在零噪声、最大噪声、全噪声区间平均 fidelity 和 AUC 等指标。

这组工件用于回答：

- 在同一个目标角度下，哪条 ablation trajectory 对应的 pulse 真正更鲁棒；
- surrogate-guided pulse 是否更接近 exact-guided，而显著优于随机负对照与 `theta_direct`。

### 6.3 validation 阶段

#### `fidelity_landscape_robust.npz`

表示使用 RIPV 生成的脉冲家族，在不同角度/噪声强度下的验证结果。

你可以把它理解为：

- “这条通过 surrogate + RIPV 得到的脉冲家族，真实控制效果怎么样？”

### 6.4 filter analysis 阶段

#### `filter_analysis_single.npz`

用于看某个典型角度下：

- robust pulse 的 filter function
- baseline pulse 的 filter function
- ROI 积分对比

你可以把它理解为：

- “为什么这个脉冲更鲁棒？”

---

## 7. 实际使用时最容易踩的点

### 7.1 每个脚本默认都会创建 run 目录

`train_qcrl.py`、`run_ripv.py`、`validate_family.py`、`analyze_filter.py` 都会调用：

- `create_run_directories(cfg)`

如果 `artifacts.run_name_pattern` 包含时间戳（默认就是），那么不同阶段通常会落到不同目录。

因此串流程时，建议：

1. 用 `--checkpoint` 显式传训练输出的 checkpoint；
2. 用 `--trajectory` 显式传 RIPV 输出的 trajectory；
3. 更推荐的是：显式传同一个 `--run-dir`，让多个脚本共享同一个 workflow 目录；
4. 或者把 `run_name_pattern` 改成固定值，让多个脚本共享同一个 run 目录。

例如更规范的 workflow 用法：

```powershell
$runDir = "scratch/test_2/outputs/manual-workflow-001"

python scripts/train_qcrl.py --config path/to/config.yaml --run-dir $runDir
python scripts/run_ripv.py --config path/to/config.yaml --provider surrogate --checkpoint "$runDir/checkpoints/surrogate_checkpoint.npz" --run-dir $runDir
python scripts/validate_family.py --config path/to/config.yaml --trajectory "$runDir/ripv/trajectory.npz" --run-dir $runDir
python scripts/analyze_filter.py --config path/to/config.yaml --trajectory "$runDir/ripv/trajectory.npz" --run-dir $runDir
```

这样更符合“**一次 workflow = 一个 run directory**”的组织方式。

例如：

```yaml
artifacts:
  root_dir: outputs/
  run_name_pattern: "manual-smoke-shared"
```

### 7.2 `validate_family.py` 和 `analyze_filter.py` 不会自动寻找上一次 RIPV 结果

若 run 目录不同，请始终显式传：

```powershell
--trajectory <path-to-trajectory.npz>
```

---

## 8. 一套推荐命令模板

### 8.1 训练

```powershell
conda activate vqc-robust-pqg
python scripts/train_qcrl.py --config path/to/config.yaml
```

### 8.2 surrogate RIPV

```powershell
conda activate vqc-robust-pqg
python scripts/run_ripv.py --config path/to/config.yaml --provider surrogate --checkpoint path/to/surrogate_checkpoint.npz
```

### 8.3 RIPV ablation 分析

```powershell
conda activate vqc-robust-pqg
python scripts/run_ripv_ablation.py \
  --config path/to/config.yaml \
  --run-dir scratch/test_2/outputs/workflow-001 \
  --checkpoint path/to/surrogate_checkpoint.npz \
  --modes exact_projected surrogate_projected random_projected theta_direct \
  --random-seeds 0 1 2 3
```

说明：

- 若不提供 `--checkpoint`，则不要选择 `surrogate_projected`；
- 若 `--run-dir` 指向已有 workflow 目录，ablation 结果会写到其子目录 `analysis/ripv_ablation/`；
- 该脚本只做分析，不会覆盖主流程里的 `ripv/trajectory.npz`。

### 8.4 单角度 ablation pulse validation

```powershell
conda activate vqc-robust-pqg
python scripts/run_ripv_ablation_validation.py \
  --config path/to/config.yaml \
  --run-dir scratch/test_2/outputs/workflow-001 \
  --theta 3.1415926 \
  --aggregate-random \
  --include-baseline
```

说明：

- 默认从 `<run_dir>/analysis/ripv_ablation/` 读取 trajectory；
- 若 ablation 结果不在默认目录，可额外传 `--analysis-root`；
- 该脚本不会修改主流程 validation 输出，只会新增 `analysis/ripv_ablation_validation/`；
- 推荐在完成 `run_ripv_ablation.py` 后再运行。

### 8.5 validation

```powershell
conda activate vqc-robust-pqg
python scripts/validate_family.py --config path/to/config.yaml --trajectory path/to/trajectory.npz
```

### 8.6 filter analysis

```powershell
conda activate vqc-robust-pqg
python scripts/analyze_filter.py --config path/to/config.yaml --trajectory path/to/trajectory.npz
```

### 8.7 一次性串完整 workflow

如果你希望把训练、RIPV、validation、filter analysis 串成一次 workflow，推荐直接用：

```powershell
conda activate vqc-robust-pqg
python scripts/run_workflow.py `
  --config path/to/config.yaml `
  --run-dir scratch/test_2/outputs/workflow-001
```

默认会执行：

1. `train_qcrl.py`
2. `run_ripv.py --provider surrogate`
3. `validate_family.py`
4. `analyze_filter.py`

并把所有产物写到同一个 `run_dir` 下。

对于公开仓库中的推荐示例，更建议直接固定一个共享目录，例如：

```powershell
conda activate vqc-robust-pqg
python scripts/run_workflow.py `
  --config examples/example2/config.yaml `
  --run-dir scratch/example2-workflow
```

这样同一次实验的训练、RIPV、validation、filter analysis 都会集中写入：

- `scratch/example2-workflow/checkpoints/`
- `scratch/example2-workflow/metrics/`
- `scratch/example2-workflow/predictions/`
- `scratch/example2-workflow/ripv/`

如果你已经完成训练，只想复用现有 checkpoint 继续后处理，可以在同一个目录下重跑：

```powershell
conda activate vqc-robust-pqg
python scripts/run_workflow.py `
  --config examples/example2/config.yaml `
  --run-dir scratch/example2-workflow `
  --skip-train
```
