# 理论参考

本文档提供仓库中的理论背景简述，具体参见文献 [arXiv:2603.24345](https://arxiv.org/abs/2603.24345) 及其参考文献。

## 物理背景

### 物理模型

对于单量子比特系统，总哈密顿量为：

$$
H_{\text{tot}}(t) = \frac{\delta(t)}{2} \sigma_z + \frac{u(t)}{2} \sigma_x
$$

其中：

- $u(t)$：傅里叶参数化的控制脉冲，形式为：
  $$u(t) = W(t)\left[a_0 + \sum_{l=1}^N a_l \cos\left(\frac{2l\pi t}{T} + \phi_l\right)\right], \quad W(t)=\sin\left(\frac{\pi t}{T}\right)$$
- $\delta(t)$：时变噪声，其统计特性由功率谱密度 $S(\omega)$ 描述。
- 控制参数集：$C = (a_0, a_1, ..., a_N, \phi_1, ..., \phi_N)$。

### 代价函数（Cost Function）

基于滤波器函数（Filter Function）理论，噪声引起的平均失真度（门保真度下降）可近似为：
$$
\mathcal{R}(C) = \int_0^\infty \frac{d\omega}{2\pi} S(\omega) F(\omega; C)
$$
其中滤波器函数 $F(\omega; C)$ 由控制脉冲通过耦合函数 $c_y(t) = \sin\phi(t)$ 和 $c_z(t) = \cos\phi(t)$ 决定：
$$
F(\omega; C) = \left| \int_0^T c_y(t) e^{-i\omega t} dt \right|^2 + \left| \int_0^T c_z(t) e^{-i\omega t} dt \right|^2, \quad \phi(t) = \int_0^t u(t') dt'
$$
$\mathcal{R}(C)$ 越小，表示脉冲对噪声的鲁棒性越强。

## 变分量子线路拟合代价函数

通过将傅里叶系数 $C = (a_0, a_1, ..., a_N, \phi_1, ..., \phi_N)$ 作为输入，变分量子线路可以拟合代价函数 $\mathcal{R}(C)$。 具体来说，量子线路的输出状态 $|\psi(C)\rangle$ 可以通过测量得到一个标量值 $f(C) = \langle \psi(C) | O | \psi(C) \rangle$，其中 $O$ 是一个适当选择的测量算符。通过训练变分量子线路，使得 $f(C)$ 尽可能接近 $\mathcal{R}(C)$，从而实现对代价函数的拟合。

其中，$(C, \mathcal{R}(C))$ 数据集可以通过数值模拟获得。可用于生成该数据集的代码已在别处提供。

## 参数迭代算法（QCRL与RIPV）

- **QCRL**：将控制参数 $C$ 映射到鲁棒性度量 $\mathcal{R}(C)$，即 $C \mapsto \mathcal{R}(C)$。
- **RIPV算法**：在保持鲁棒性 $\mathcal{R}$ 不变的前提下，遍历参数空间，生成不同目标门的控制脉冲。

  主要思想为：将目标变量 $\theta$ 的梯度投影到 $\mathcal{R}$ 的梯度正交子空间，沿该方向更新控制参数。

  RIPV算法伪代码：

  ```text
  1. 初始化 C = C_0, \theta = \theta_0
  2. while \theta < \theta_{\rm target}:
    a) Gram-Schmidt 正交化：
      \frac{\partial \theta}{\partial C}_{\perp} = \frac{\partial \theta}{\partial C} - \langle \frac{\partial \mathcal{R}}{\partial C}, \frac{\partial \theta}{\partial C} \rangle \frac{\partial \mathcal{R}/\partial C}{\|\partial \mathcal{R}/\partial C\|^2}
    b) 计算增量：
      \Delta C = \Delta \theta \cdot \frac{\partial \theta}{\partial C}_{\perp} / \langle \frac{\partial \theta}{\partial C}, \frac{\partial \theta}{\partial C}_{\perp} \rangle
    c) 更新 C = C + \Delta C
    d) 用新 C 计算 \theta
  ```

此处，$\theta$ 关于参数 $C$ 的梯度用经典计算计算得到，$\mathcal{R}(C)$ 关于参数 $C$ 的梯度也用训练好的变分量子线路计算得到。
