# 文档索引

`docs/` 目录面向 **公开仓库读者与使用者**。

如果你只是想安装环境、理解项目并复现实验，请优先阅读以下内容。

## 推荐阅读顺序

1. `../README.md`
2. `environment-setup.md`
3. `minimal-reproduction-guide.md`
4. `single-qubit-robust-guide.md`
5. `theory-reference.md`

## 各文档职责

- `environment-setup.md`
  - 环境创建、依赖版本与安装方式说明

- `minimal-reproduction-guide.md`
  - 面向使用者的最小复现实验指南
  - 回答“怎么把流程跑起来、配置怎么写、输出代表什么”

- `../examples/config.yaml.example`
  - 面向使用者的新实验配置模板

- `../examples/example2/config.yaml`
  - 带详细注释的完整 workflow 示例配置

- `theory-reference.md`
  - 项目所依赖的基础理论背景与算法参考

- `single-qubit-robust-guide.md`
  - 基于 `rpqg/` 的独立单比特鲁棒脉冲示例说明
  - 对应 `examples/example1/`
  - 明确其与当前 `src/` 主流程的边界

## 开发者入口

开发导向文档已迁移到：

- `../README_dev.md`
- `../docs-dev/README.md`
