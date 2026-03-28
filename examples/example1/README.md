# Example 1：单比特鲁棒脉冲经典计算示例

`example1/` 是仓库中的经典计算示例（`single_qubit_robust`）。

它的特点是：

- 使用仓库内 `rpqg/` 模块；
- **不依赖** 当前主流程中的 `src/`；
- 关注单比特、单噪声源下的鲁棒脉冲优化与验证。

完整说明请看：`../../docs/single-qubit-robust-guide.md`

---

## 快速入口

在仓库根目录执行：

```powershell
python -m examples.example1.optimize_initial
python -m examples.example1.generate_pulse_family
python -m examples.example1.validate_pulses
python -m examples.example1.analyze_filter_function
```

一键完整流程：

```powershell
python -m examples.example1.run_full_workflow
```

---

## 本目录主要文件

- `config.py`：系统参数与噪声配置
- `pulse.py`：脉冲参数化与生成
- `optimize_initial.py`：鲁棒 $\pi$ 脉冲优化
- `generate_pulse_family.py`：脉冲族生成
- `validate_pulses.py`：蒙特卡洛验证
- `analyze_filter_function.py`：滤波函数分析
- `visualize.py` / `visualize_anime.py`：可视化
- `run_full_workflow.py`：串联全流程
- `run_validation.py`：集中执行验证并落盘日志

---

## 常见输出文件

- `Rx_robust_params.npy`
- `thetas.npy`
- `cparams.npy`
- `fidelity_landscape_robust.npz`
- `fidelity_landscape_baseline.npz`
- `figs/`

如需理论背景、`rpqg` 模块概览、目录映射与使用边界，请统一参考专题文档。
