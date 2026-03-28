# 基于变分量子线路的量子门控制脉冲优化（VQC-Robust-PQG）

The repository is dedicated to the paper *Robust Parametric Quantum Gate Against Stochastic Time-Varying Noise* ([arXiv:2603.24345](https://arxiv.org/abs/2603.24345)).

基于变分量子线路的量子门控制脉冲优化库，专门设计用于生成对随机时变噪声具有鲁棒性的量子控制脉冲。

本仓库面向 **论文读者与使用者**，重点提供：

- 项目介绍
- 环境安装
- 最小复现实验入口
- 示例配置与输出工件说明

如有疑问或建议，请随时通过 Issues 或 Discussions 联系我们，欢迎交流讨论。

## 项目主链路

当前的主流程为：

```text
canonical dataset
  -> QCRL train
  -> checkpoint / predictor
  -> surrogate RIPV
  -> validation landscape
  -> filter analysis
```

项目主体流程围绕单比特、傅里叶参数化控制脉冲与在给定功率谱密度的噪声（以多峰 lorentzian 噪声为例）下的鲁棒性代价建模展开，目标是提供一条可复现实验链路，而不是通用软件平台。

## 环境配置

当前推荐使用 Conda 环境：`vqc-robust-pqg`。

仓库根目录已提供：

- `environment.yml`
- `requirements.txt`
- `pyproject.toml`

推荐直接执行：

```powershell
conda env create -f environment.yml
conda activate vqc-robust-pqg
```

更完整的环境说明见：`docs/environment-setup.md`。

## 面向读者的核心文档

- `docs/environment-setup.md`
- `docs/minimal-reproduction-guide.md`
- `docs/single-qubit-robust-guide.md`
- `docs/theory-reference.md`

## 经典计算示例

除当前 `src/` + `scripts/` 的量子+经典计算主流程外，仓库还保留一份独立的单比特鲁棒脉冲经典计算示例：

- 目录：`examples/example1/`（`single_qubit_robust`）
- 依赖：仓库内 `rpqg/`
- 边界：**不使用**当前主流程中的 `src/`

该线路适合用来查看滤波函数方法下的单比特鲁棒脉冲优化、脉冲族生成、蒙特卡洛验证与频域分析。

完整说明见：`docs/single-qubit-robust-guide.md`

## 最小复现入口

### 1. 创建环境

```powershell
conda env create -f environment.yml
conda activate vqc-robust-pqg
```

### 2. 生成 canonical 数据集

```powershell
python scripts/generate_canonical_dataset.py `
  --num-samples 256 `
  --output-dir scratch/generated_sqr_dataset
```

### 3. 运行完整 workflow

```powershell
python scripts/run_workflow.py `
  --config examples/example2/config.yaml `
  --run-dir scratch/example2-workflow
```

更详细的参数说明、分步运行方式与输出解释见：`docs/minimal-reproduction-guide.md`。

## 主要脚本入口

- `scripts/generate_canonical_dataset.py`
- `scripts/print_circuit.py`
- `scripts/run_workflow.py`
- `scripts/train_qcrl.py`
- `scripts/run_ripv.py`
- `scripts/validate_family.py`
- `scripts/analyze_filter.py`

## 配置示例

如果你希望从一份**带详细注释的可修改模板**开始，推荐直接参考：

- `examples/example2/config.yaml`
- `examples/example2/README.md`

这套示例面向使用者，重点说明不同配置如何影响：

- 数据规模与划分
- ansatz / readout 结构
- 训练耗时与 checkpoint
- RIPV / validation / filter analysis 的输出
- workflow 工件目录组织

## 示例配置与输入资产

推荐优先使用：

- `examples/example2/config.yaml`
- `examples/example2/README.md`
- `examples/config.yaml.example`

当前主体流程支持：

- 基于 `src/reference/sqr/` 生成 canonical QCRL 数据集；
- 使用内置初始 seed：`src/reference/sqr/assets/Rx_robust_seed.npz`；
- 通过同一个 `--run-dir` 串联训练、RIPV、validation 与 filter analysis。

如果你希望了解输出工件含义、共享 `run_dir` 的组织方式，或需要分步运行命令模板，请查看：

- `docs/minimal-reproduction-guide.md`

## 独立线路打印

如果你只想查看当前配置对应的 MindQuantum 电路结构，而不运行训练或 RIPV，可直接使用：

```powershell
conda activate vqc-robust-pqg
python scripts/print_circuit.py --config examples/example2/config.yaml
```

默认会输出：

- 控制台 `circuit.summary()`
- `circuit_summary.txt`
- `circuit.svg`（若当前 MindQuantum 对象支持写出）

## 引用

To cite our work, please use the following BibTeX entry:

```bibtex
@misc{he2026robustparametricquantumgate,
      title={Robust Parametric Quantum Gate Against Stochastic Time-Varying Noise}, 
      author={Yang He and Zigui Zhang and Zibo Miao},
      year={2026},
      eprint={2603.24345},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
      url={https://arxiv.org/abs/2603.24345}, 
}
```

### 相关软件包

[MindSpore Quantum 代码仓](https://atomgit.com/mindspore/mindquantum)

```bibtex
@misc{xu2024mindspore,
      title={MindSpore Quantum: A User-Friendly, High-Performance, and AI-Compatible Quantum Computing Framework},
      author={Xusheng Xu and Jiangyu Cui and Zidong Cui and Runhong He and Qingyu Li and Xiaowei Li and Yanling Lin and Jiale Liu and Wuxin Liu and Jiale Lu and others},
      year={2024},
      eprint={2406.17248},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
      url={https://arxiv.org/abs/2406.17248},
}
```

[JAX 代码仓](https://github.com/jax-ml/jax)

```bibtex
@software{jax2018github,
  author = {James Bradbury and Roy Frostig and Peter Hawkins and Matthew James Johnson and Chris Leary and Dougal Maclaurin and George Necula and Adam Paszke and Jake Vander{P}las and Skye Wanderman-{M}ilne and Qiao Zhang},
  title = {{JAX}: composable transformations of {P}ython+{N}um{P}y programs},
  url = {http://github.com/jax-ml/jax},
  version = {0.10.0},
  year = {2018},
}
```

## 许可证

[Apache License 2.0](LICENSE)
