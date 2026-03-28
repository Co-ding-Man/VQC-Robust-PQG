# Example 2：注释版 canonical workflow 配置

这个目录提供一份 **面向使用者** 的配置示例：

- 主文件：`config.yaml`
- 参考边界：该文件优先保留 **当前实现真实使用的字段**，省略了部分历史预留位
- 目标：帮助你理解不同配置项会如何影响
  - 训练规模与耗时
  - RIPV 扫描长度
  - validation / filter analysis 的输出
  - 最终工件目录结构

---

## 推荐使用方式

先准备 canonical 数据集，例如：

```powershell
conda activate vqc-robust-pqg
python scripts/generate_canonical_dataset.py `
  --num-samples 512 `
  --output-dir scratch/generated_sqr_dataset
```

然后直接跑完整 workflow：

```powershell
conda activate vqc-robust-pqg
python scripts/run_workflow.py `
  --config examples/example2/config.yaml `
  --run-dir scratch/example2-workflow
```

---

## 关于路径

`config.yaml` 中大多数 `*_path` / `*_dir` / `*_file` / `*_files` 字段，
都会 **相对配置文件所在目录** 解析。

因此本示例里：

- 数据集路径默认指向 `examples/generated_sqr_dataset/`
- 若不显式传 `--run-dir`，输出默认落到 `examples/example2/outputs/`

`workflow-output/` 下的内容是历史运行产物与配置快照，**不是** 建议直接复制的模板；当前应以本目录下的 `config.yaml` 为准。

如果你希望同一次 workflow 的所有工件都集中到一个目录，
仍建议在命令行显式传：

```powershell
--run-dir scratch/example2-workflow
```

---

## 如何阅读这份配置

建议按以下顺序看 `config.yaml` 中的注释：

1. `data`：决定训练样本来源、规模、划分方式
2. `model`：决定电路结构、读出方式、参数规模
3. `train`：决定训练耗时、稳定性与 checkpoint 行为
4. `ripv`：决定轨迹长度、步长、停止条件
5. `validation`：决定 fidelity landscape 评估粒度
6. `artifacts`：决定输出目录组织方式
