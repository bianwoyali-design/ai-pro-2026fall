# HW3 实验报告

## 1. 总体设计

五个模块均使用 CUDA C++ 实现，只接受 `float*`，所有张量按行主序存储（四维张量为 NCHW）。每个模块写在一个独立的 `.cu` 文件中，包含 CPU 参考实现、GPU 实现和 `main` 中的测试。公共工具放在 `common.cuh`：

- **kernel 启动**：使用 grid-stride 循环 `CUDA_KERNEL_LOOP`，block 固定为 256 线程。
- **参数初始化**：`init_uniform` 用 cuRAND 生成 $[0,1)$ 均匀分布，再线性映射到 $[lo, hi)$，种子固定，结果可复现。
- **行主序 GEMM**：cuBLAS 按列主序存储，一个行主序矩阵 $M$ 在 cuBLAS 看来就是 $M^T$。利用 $C = AB \iff C^T = B^T A^T$，`gemm_rowmajor` 交换 $A$、$B$ 的顺序并交换 $m$、$n$，就能直接计算行主序的 $C = \alpha\,\mathrm{op}(A)\,\mathrm{op}(B) + \beta C$，调用处不再需要考虑列主序。
- **全 1 向量**：`get_ones(n)` 缓存一段显存中的全 1 向量，用于以 GEMM 加偏置或求偏置梯度。

## 2. 各模块设计

### 2.1 全连接层

输入 $X \in \mathbb{R}^{N \times C_{in}}$，权重 $W \in \mathbb{R}^{C_{in} \times C_{out}}$，偏置 $b \in \mathbb{R}^{C_{out}}$。正向与反向都只用 `cublasSgemm`：

| 计算 | 公式 | 实现 |
| --- | --- | --- |
| 正向 | $Y = \mathbf{1}_N b^T + XW$ | 先以 $k=1$ 的 GEMM 把 $b$ 广播到每行，再以 $\beta=1$ 累加 $XW$ |
| 权重梯度 | $\partial L/\partial W = X^T \, \partial L/\partial Y$ | `transA = true` |
| 输入梯度 | $\partial L/\partial X = \partial L/\partial Y \, W^T$ | `transB = true` |
| 偏置梯度 | $\partial L/\partial b = (\partial L/\partial Y)^T \mathbf{1}_N$ | 实现为 $\mathbf{1}_N^T \, \partial L/\partial Y$，结果为 $1 \times C_{out}$ |

### 2.2 卷积层（im2col + GEMM）

卷积核为 $3 \times 3$，stride 1，zero padding 1。记 $K = C_{in} \cdot 9$，对单个样本，$\hat{X}$ 的形状为 $(K, HW)$，$W$ 为 $(C_{out}, K)$，$Y$ 为 $(C_{out}, HW)$。

**im2col**：每个线程负责 $\hat{X}$ 的一个元素。行号拆成 $(c, k_h, k_w)$，列号拆成输出位置 $(h, w)$，对应的输入坐标为 $(h + k_h - 1,\ w + k_w - 1)$，越界时写 0（即 zero padding）。

**col2im**：作业要求把 $\hat{X}$ 中的元素累加回输入位置。如果按 $\hat{X}$ 的元素分配线程向输入散射，同一输入像素会被最多 9 个线程同时写，需要 `atomicAdd`。这里改为**按输入像素分配线程的聚集写法**：每个线程负责一个输入像素 $(c, i_h, i_w)$，枚举 9 个 $(k_h, k_w)$，反推出包含它的输出位置 $(i_h - k_h + 1,\ i_w - k_w + 1)$，若该位置合法就累加 $\hat{X}$ 中对应的元素。每个输出元素只由一个线程写入，不需要原子操作，结果也是确定的。

**正向与反向**：为避免 $\hat{X}$ 占用 $N$ 倍显存，在 $N$ 维度上循环，只分配一个样本大小的 col 缓冲区并重复使用。

| 步骤（对每个样本 $n$） | 公式 |
| --- | --- |
| 正向 | $\hat{X} = \mathrm{im2col}(X_n)$；$Y_n = b\,\mathbf{1}^T$；$Y_n \mathrel{+}= W\hat{X}$ |
| 权重梯度 | $\partial L/\partial W \mathrel{+}= \partial L/\partial Y_n \, \hat{X}^T$ |
| 输入梯度 | $\partial L/\partial \hat{X} = W^T \, \partial L/\partial Y_n$（复用 col 缓冲区），再 $\partial L/\partial X_n = \mathrm{col2im}(\partial L/\partial \hat{X})$ |
| 偏置梯度 | $\partial L/\partial b \mathrel{+}= \partial L/\partial Y_n \, \mathbf{1}$ |

在 $N$ 上的累加通过 GEMM 的 $\beta$ 实现：$n = 0$ 时 $\beta = 0$ 覆盖旧值，之后 $\beta = 1$ 累加，因此调用前不需要清零 $\partial L/\partial W$、$\partial L/\partial b$。

### 2.3 Max Pooling 层

按附录 B 的接口实现，参数中保留了 kernel、stride 和 padding，测试时使用 $2 \times 2$、stride 2、无 padding。

- **正向**：每个线程负责一个输出位置，先把窗口裁剪到输入范围内，再求最大值写入 `out_data`，同时把最大值在该 $(n, c)$ 平面内的下标写入 `out_mask`。
- **反向**：同样采用**聚集写法**，每个线程负责一个输入元素。先算出覆盖它的输出窗口范围 $[ph_{start}, ph_{end}) \times [pw_{start}, pw_{end})$，再累加其中 `out_mask` 等于自身下标的 $\partial L/\partial Y$。其余位置梯度为 0。stride 小于 kernel、窗口重叠时也成立，且不需要原子操作。

### 2.4 SoftMax 层

按附录 C 的五个步骤计算，**一个 warp 负责一行**，共启动 $32N$ 个线程：

1. 各 lane 以步长 32 遍历该行求局部最大值，再用 `__shfl_xor_sync` 做蝶形归约。蝶形归约结束后，所有 lane 都持有整行的最大值 $m$，不需要再广播。
2. 计算 $e^{z_i - m}$（`__expf`）写入输出，同时累加局部和，再用同样的方法做 warp 求和得到 $s$。
3. 每个元素乘以 $1/s$。

减去最大值保证了指数不会溢出。各 lane 按步长 32 遍历，所以 $C$ 可以取任意值，包括小于 32 和远大于 32 的情况。

### 2.5 Cross Entropy Loss with SoftMax

设 $p = \mathrm{softmax}(z)$，label 为 $y_n$：

$$
L = -\frac{1}{N}\sum_{n=1}^{N} \log \max(p_{n,y_n},\ 10^{-12}),\qquad
\frac{\partial L}{\partial z_{n,i}} = \frac{1}{N}\left(p_{n,i} - \mathbb{1}[i = y_n]\right)
$$

**正向** `celoss_forward`：每个线程以 grid-stride 方式累加若干样本的 $-\log\max(p, 10^{-12})$；先在 warp 内用 shuffle 求和，再由每个 warp 的 lane 0 以 `atomicAdd` 累加到显存中的标量 `loss`（调用前需清零）。先做 warp 归约，原子操作次数就从 $N$ 次降到 $N/32$ 次。

**反向** `softmax_ce_backward`：每个线程负责一个元素，计算 $(p_{n,i} - \mathbb{1}[i = y_n]) / N$。

**合并求梯度的理由**：若分开计算，$\partial L/\partial p_{n,y_n} = -1/(N p_{n,y_n})$，$p$ 很小时会非常大；还要再乘上 $C \times C$ 的 softmax Jacobian $\partial p_i / \partial z_j = p_i(\delta_{ij} - p_j)$。链式法则展开后，$1/p$ 与 $p$ 恰好约掉，只剩 $p - \text{onehot}$：既没有除法带来的数值不稳定，计算量也从每行 $O(C^2)$ 降到 $O(C)$。因此 SoftMax 层不需要单独实现反向。

## 3. 正确性测试方法

所有模块都使用以下三类测试，判定阈值写在代码中，每项输出 `PASS` / `FAIL`。

**(1) 与 CPU 参考实现对比。** CPU 版本按定义直接用循环计算，累加使用 `double`，与 GPU 的实现路径相互独立。例如卷积的 CPU 版本直接按卷积定义计算，不经过 im2col，因此 im2col 的下标错误不会在两边同时出现而被掩盖。比较 GPU 与 CPU 结果的最大绝对误差。

**(2) 数值梯度检查。** 对有反向的模块，定义标量 $L = \sum Y \odot R$，于是 $\partial L/\partial Y = R$，以 $R$ 作为上游梯度运行反向。之后在 **device 上**扰动某个输入或参数元素，重新运行 **GPU 正向**，用中心差分 $\big(L(x+\varepsilon) - L(x-\varepsilon)\big) / 2\varepsilon$ 得到数值梯度，与解析梯度对比。这检验的是 GPU 正向与 GPU 反向之间的一致性，不依赖 CPU 实现。

**(3) 模块相关的检查：**

- **im2col / col2im 伴随测试**：col2im 在数学上是 im2col 的转置（伴随算子），因此对任意 $x$、$c$ 应有 $\langle \mathrm{im2col}(x), c\rangle = \langle x, \mathrm{col2im}(c)\rangle$。这一项单独验证两个 kernel 的下标是否互相匹配。
- **Max Pooling 的输入构造**：如果扰动 $\varepsilon$ 超过窗口内最大值与次大值之差，argmax 会改变，数值梯度就会失真。因此输入取打乱顺序的等间距数据，任意两数相差至少 0.01，大于 $\varepsilon = 10^{-3}$。此外还比较了 `out_mask`。
- **SoftMax**：检查每行概率之和为 1。
- **Cross Entropy**：
  - 检查每行梯度之和为 0（因为 $\sum p = 1$，onehot 之和也为 1）。
  - **截断测试**：构造 $z = (0, 0, 0, -100)$、label 为 3 的一行，其 $p \approx 10^{-44}$，在 float 中下溢。期望 loss 被截断为 $-\log 10^{-12} \approx 27.63$（与另一行正常样本取平均），梯度为有限值且该位置梯度为 $-1/N$。
  - **数值梯度的两点处理**：loss 带 $1/N$，梯度只有 $1/N$ 量级，大 batch 上的差分会被 float 误差淹没。由于各行相互独立，只取前 4 行作为子 batch 做差分，其解析梯度为 $\partial L/\partial z \cdot N/4$。另外，正向中 `__logf` 的误差是相对误差，$p$ 很小时 $|\log p|$ 较大，绝对误差可达 $10^{-5}$ 量级，会让梯度很小的元素的逐元素相对误差失真，因此按范数比较：$\max|g_{num} - g_{ana}| / \max|g_{ana}|$。
  - CPU 参考与 GPU 采用同一定义（从 $p$ 计算并做截断），输入为 GPU 算出的 $p$（SoftMax 已单独测试）。由于两边的算术运算完全相同，dZ 的误差为 0，这一项只说明 kernel 的下标和写入正确；梯度在数学上是否正确由数值梯度检查验证。

## 4. 测试结果

测试环境：WSL2（Linux 6.18）、CUDA 13.4、NVIDIA GeForce RTX 5070 Ti Laptop GPU（计算能力 12.0）。编译命令见 [README](README.md)，以下结果均来自本机实际运行。

### 默认尺寸

| 模块 | 尺寸 | 与 CPU 对比（最大绝对误差） | 数值梯度检查 | 其他检查 |
| --- | --- | --- | --- | --- |
| 全连接 | N=283, Cin=1302, Cout=29 | Y 9.5e-7，dX 1.8e-7，dW 4.8e-6，db 1.9e-6 | 最大相对误差 7.6e-4 | |
| 卷积 | N=3, Cin=5, Cout=7, H=7, W=11 | Y 6.0e-8，dX 1.2e-7，dW 1.9e-6，db 1.4e-6 | 最大相对误差 8.5e-5 | 伴随测试相对误差 3.7e-8 |
| 池化 | N=53, C=10, H=8, W=8 | Y、mask、dX 均为 0 | 最大误差 6.6e-3 | |
| SoftMax | N=1024, C=10 | Y 2.4e-7 | — | 行和与 1 的最大偏差 1.7e-7 |
| CE Loss | N=1024, C=10 | loss 相对误差 1.1e-7，dZ 为 0 | 范数相对误差 1.9e-4 | 行和 2.0e-7；截断测试 loss 相对误差 1.7e-9 |

### 其他尺寸

| 模块 | 尺寸 | 与 CPU 对比（最大绝对误差） | 数值梯度检查 | 其他检查 |
| --- | --- | --- | --- | --- |
| 全连接 | N=64, Cin=100, Cout=10 | Y 1.8e-7，dX 3.0e-8，dW 9.5e-7，db 4.8e-7 | 3.4e-5 | |
| 卷积 | N=2, Cin=3, Cout=16, H=16, W=16 | Y 6.0e-8，dX 1.8e-7，dW 2.9e-6，db 1.9e-6 | 2.3e-4 | 伴随测试 3.4e-8 |
| 池化 | N=4, C=3, H=6, W=10 | Y、mask、dX 均为 0 | 6.4e-5 | |
| SoftMax | N=37, C=1000 | Y 3.5e-8 | — | 行和 9.9e-8 |
| CE Loss | N=37, C=1000 | loss 相对误差 0，dZ 为 0 | 4.1e-4 | 行和 1.3e-7 |

阈值：与 CPU 对比为全连接、卷积 $10^{-4}$，池化、SoftMax、CE $10^{-5}$；数值梯度检查均为 $10^{-2}$。以上所有检查均为 PASS。

**结果分析：**

- 全连接与卷积的误差在 $10^{-7}$ 到 $10^{-6}$ 量级，来自 float 累加与 CPU 端 double 累加的差异；dW、db 需要在 batch 和空间维度上求和，累加项更多，误差相对大一些。
- 池化只做比较和复制，不涉及浮点运算，因此误差严格为 0。
- 数值梯度检查的误差（$10^{-5}$ 到 $10^{-3}$）主要来自用 float 正向做差分时的舍入误差，与解析梯度本身无关，远低于阈值 $10^{-2}$。
