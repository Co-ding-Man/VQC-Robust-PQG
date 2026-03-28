# Examples

当前的 `examples/` 目录包含两个示例，所考虑的物理问题设置是一致的：

- `example1/`：基于 `rpqg/` 的纯经典计算示例。
- `example2/`：基于 `src/` + `scripts/` 的量子+经典混合示例。

---

## 示例讲解

- `example1/`
  - 使用仓库内 `rpqg/` 模块，纯经典计算示例
  - **不依赖**当前主流程中的 `src/`
  - 适合查看单比特鲁棒脉冲优化、脉冲族生成、蒙特卡洛验证与滤波函数分析
  - 完整说明见：`../docs/single-qubit-robust-guide.md`

- `example2/`
  - 面向使用者的注释版配置示例（量子+经典混合流程）
  - 展示量子+经典混合流程的一套推荐写法
  - 适合参考“训练 / RIPV / validation / filter analysis”全流程配置
  - 以 `example2/config.yaml` 为准，`workflow-output/` 属于历史输出工件而非模板

- `config.yaml.example`
  - 面向用户的新实验配置模板，类似于 `example2/config.yaml`
  - 适合复制到 `scratch/<your-exp>/config.yaml` 后再按需修改
  - 已补充训练、RIPV、validation、线路打印、gradient/value diagnostics 的推荐注释

---

## 使用原则

项目主体流程（dataset generation / training / RIPV / validation / filter analysis）
应基于 `src/` 与 `scripts/` 下的 canonical 实现运行。

在运行示例前，建议先根据仓库根目录的 `environment.yml` 创建环境，
并参考 `docs/environment-setup.md` 完成基础检查。

如果你想找：

- **从零开始新建一份配置**：优先看 `config.yaml.example`
- **当前应该怎么配**：优先看 `example2/` 与 `docs/minimal-reproduction-guide.md`
