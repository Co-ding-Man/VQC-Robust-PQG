# SQR reference assets

本目录保存项目主体可直接使用的参考资产。

当前包含：

- `Rx_robust_params.npy`
  - 从 legacy `examples/sqr_surrogate/Rx_robust_params.npy` 复制而来
  - 仅保存 7 维控制参数向量
- `Rx_robust_seed.npz`
  - 对同一组参数的 canonical `ControlSeed` 封装
  - 可直接用于 `ripv.initial_control.source: npz`

这些资产已进入主体目录，后续主流程不应再默认引用 legacy `examples/` 路径。
