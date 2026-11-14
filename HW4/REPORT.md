# HW4 实验报告

## 1. 实现方式

### 1.1 结构

| 层 | 位置 | 职责 |
| --- | --- | --- |
| 绑定 | `csrc/pybind.cpp` | 用 pybind11 暴露 `Tensor` 与算子 |
| 分发 | `csrc/ops/<op>.cpp` | 接收 `Tensor`，检查形状与设备，分配输出，按 `device()` 调用后端 |
| 后端 | `csrc/ops/cpu/`、`csrc/ops/cuda/` | 裸指针上的计算 |

每个算子都同时支持 CPU 和 GPU。以 softmax 为例，分发层的形式为：

```cpp
Tensor<float> softmax(const Tensor<float> &x) {
  detail::check_ndim(x, 2, "softmax: x");
  const int N = detail::dim(x, 0), C = detail::dim(x, 1);

  Tensor<float> y(x.shape(), x.device());

  if (x.device() == Device::CPU) {
    detail::softmax_cpu(x.data(), y.data(), N, C);
  } else {
    detail::softmax_cuda(x.data(), y.data(), N, C);
  }

  return y;
}
```

- kernel 与启动它的 launcher 只出现在 `.cu` 文件中，`ops/cuda/kernels.h` 只声明 launcher，因此分发层和绑定层都是普通 C++。各文件中的 kernel 位于匿名 namespace，不会在链接时重名。
- 输出 `Tensor` 由分发层分配，设备与输入相同；所有输入必须位于同一设备。
- C++ 异常由 pybind11 转换为 Python 异常：参数错误为 `ValueError`，CUDA / cuBLAS 错误为 `RuntimeError`，不会导致 Python 进程退出。
- 除 ReLU、Sigmoid 外，kernel 启动后只检查启动错误、不做设备同步，连续调用多个算子时 GPU 可以流水执行；kernel 执行中的错误在下一次同步（如 `numpy()`）时抛出。

### 1.2 Tensor 的封装

`Tensor<T>` 由 `shared_ptr<Storage<T>>` 和 `shape`、`stride` 组成。`Storage` 拥有一块 CPU 或 GPU 内存，不可拷贝；拷贝 `Tensor` 只增加引用计数，最后一个引用销毁时才释放内存。因此 pybind11 在 C++ 与 Python 之间按值传递、移动 `Tensor` 都是安全的，不会重复释放，也不会拷贝数据。

算子只有 `float` 版本，因此绑定的是 `Tensor<float>`。绑定的接口：

| 接口 | 说明 |
| --- | --- |
| `Tensor(shape, device=Device.CPU)` | 按形状分配 |
| `Tensor.from_numpy(array, device=Device.CPU)` | numpy → Tensor |
| `t.numpy()` | Tensor → numpy |
| `t.shape`、`t.device`、`t.numel()` | |
| `t.cpu()`、`t.gpu()`、`t.clone()` | 设备间拷贝与深拷贝 |

与 numpy 的转换：

- `from_numpy` 的参数类型为 `py::array_t<float, py::array::c_style | py::array::forcecast>`。`forcecast` 让任意 dtype（如 MNIST 的 `uint8`）自动转为 `float32`；`c_style` 让不连续的数组（如 `x.T`、`x[:, ::2]`）先转为行主序连续。因此 C++ 中只需在 CPU 上创建 `Tensor`、按行主序拷贝，再按需调用 `gpu()`。
- `numpy()` 先调用 `cpu()`，再把数据拷贝到新建的 `py::array_t<float>` 中，形状相同。
- 两个方向都拷贝数据，之后修改 numpy 数组或 `Tensor` 互不影响。

`mytensor/__init__.py` 先 `import torch` 再导入扩展模块 `mytensor._C`：扩展链接了 libtorch，需要先由 torch 加载这些动态库，使用时只需 `import mytensor`。

### 1.3 算子的封装

| 接口 | 对应的 PyTorch | 返回 |
| --- | --- | --- |
| `relu(x)`、`relu_backward(x, dy)` | `F.relu` | Tensor |
| `sigmoid(x)`、`sigmoid_backward(y, dy)` | `torch.sigmoid` | Tensor；反向传入输出 $y$ |
| `softmax(x)` | `F.softmax(x, dim=1)` | Tensor |
| `cross_entropy(logits, label)` | `F.cross_entropy` | `(loss, prob)` |
| `cross_entropy_backward(prob, label)` | | $\partial L/\partial \text{logits}$ |
| `linear(x, w, b)`、`linear_backward(x, w, dy)` | `F.linear` | Tensor；`(dx, dw, db)` |
| `conv2d(x, w, b)`、`conv2d_backward(x, w, dy)` | `F.conv2d(..., padding=1)` | Tensor；`(dx, dw, db)` |
| `max_pool2d(x, k=2, stride=2, padding=0)` | `F.max_pool2d` | `(y, mask)` |
| `max_pool2d_backward(x, mask, dy, k, stride, padding)` | | `dx` |

所有张量按行主序存储，四维张量为 NCHW。返回多个值的算子在 C++ 中返回 `std::tuple`，在 Python 中为 tuple。

以下各小节描述 GPU 实现。CPU 后端按各算子的数学定义直接循环计算（全连接、卷积用 `double` 累加），与 GPU 实现的计算路径互相独立。

#### ReLU、Sigmoid

逐元素 kernel，使用 grid-stride 循环（block 数不超过 SM 数的 4 倍）。Sigmoid 的反向 $dx = dy \cdot y(1 - y)$ 只需要输出 $y$，因此 `sigmoid_backward` 接收 $y$ 而不是 $x$，不必重新计算指数。

#### 全连接

$X \in \mathbb{R}^{N \times C_{in}}$，权重布局与 `F.linear` 相同，$W \in \mathbb{R}^{C_{out} \times C_{in}}$。$C_{in} = C_{out}$ 时 $W$ 与 $W^T$ 形状相同，形状检查无法发现布局用错，与 PyTorch 保持一致可以避免这种静默错误。

| 计算 | 公式 |
| --- | --- |
| 正向 | $Y = \mathbf{1}_N b^T + XW^T$ |
| 输入梯度 | $dX = dY\,W$ |
| 权重梯度 | $dW = dY^T X$ |
| 偏置梯度 | $db = \mathbf{1}_N^T\, dY$ |

GPU 端全部用 cuBLAS GEMM 实现：偏置的广播与求和分别是与全 1 向量做 $k = 1$ 和 $m = 1$ 的 GEMM。cuBLAS 按列主序存储，行主序矩阵 $M$ 在 cuBLAS 看来是 $M^T$；利用 $C = AB \iff C^T = B^T A^T$，`gemm_rowmajor` 交换 $A$、$B$ 和 $m$、$n$，直接完成行主序的 $C = \alpha\,\mathrm{op}(A)\,\mathrm{op}(B) + \beta C$。

#### 卷积

$3 \times 3$ 卷积核，stride 1，zero padding 1，输出与输入同为 $H \times W$。记 $K = 9C_{in}$，对每个样本 $n$：

| 计算 | 公式 |
| --- | --- |
| 正向 | $\hat X_n = \mathrm{im2col}(X_n) \in \mathbb{R}^{K \times HW}$；$Y_n = W\hat X_n + b\,\mathbf{1}^T$ |
| 权重梯度 | $dW \mathrel{+}= dY_n \hat X_n^T$ |
| 偏置梯度 | $db \mathrel{+}= dY_n \mathbf{1}$ |
| 输入梯度 | $dX_n = \mathrm{col2im}(W^T dY_n)$ |

- im2col 缓冲区只按一个样本分配，在 $N$ 上循环复用；$dW$、$db$ 在 $N$ 上的累加通过 GEMM 的 $\beta$ 完成（第一个样本 $\beta = 0$，之后为 1）。
- col2im 按**输入像素**分配线程：每个线程枚举 9 个卷积核位置，反推包含自己的输出位置并累加。每个输出元素只由一个线程写入，不需要原子操作，结果确定。

#### Max Pooling

支持任意正方形 kernel $k$、stride $s$ 和 padding $p$，输出尺寸 $\lfloor (H + 2p - k)/s \rfloor + 1$，与 PyTorch 相同。要求 $p \le k/2$，保证每个窗口都与输入有交集。

- 正向：每个线程负责一个输出，求窗口最大值，并把 argmax 在 $(n, c)$ 平面内的下标写入 `mask`。这与 `F.max_pool2d(..., return_indices=True)` 的约定相同。
- 反向：每个线程负责一个输入元素，枚举覆盖它的所有窗口，累加 `mask` 等于自身下标的 $dy$。窗口重叠（$s < k$）时也正确，同样不需要原子操作。

#### SoftMax

一个 warp 负责一行：各 lane 以步长 32 遍历该行，先用 `__shfl_xor_sync` 归约出行最大值 $m$，再计算 $e^{x_i - m}$ 并归约求和，最后归一化。减去最大值避免了指数溢出；按步长遍历使 $C$ 可以取任意值。

#### Cross Entropy

$$
L = -\frac{1}{N}\sum_{n} \log \max\left(p_{n, y_n},\ 10^{-12}\right),\qquad
\frac{\partial L}{\partial z_{n,i}} = \frac{1}{N}\left(p_{n,i} - \mathbb{1}[i = y_n]\right),\qquad p = \mathrm{softmax}(z)
$$

- `cross_entropy` 先调用 softmax 得到 $p$，返回 `(loss, prob)`，`prob` 供反向使用。softmax 与交叉熵合并求梯度后只剩 $p - \text{onehot}$，避免了单独对 $\log p$ 求导时 $1/p$ 的数值问题。
- loss 的归约：每个线程累加若干样本，先在 warp 内求和，再由每个 warp 一次 `atomicAdd` 写入结果。
- label 为以 float 存储的类别下标，可直接传入 `Tensor`。kernel 按 $p_{n, y_n}$ 读取，越界的 label 会造成越界访存，因此分发层先检查每个 label 都是 $[0, C)$ 中的整数。
- 概率下限截断为 $10^{-12}$，正确类别概率低于该值的样本 loss 为 $-\log 10^{-12} \approx 27.6$，比 PyTorch（log-softmax）给出的值小；梯度不经过 $\log$，不受影响。

#### 参数检查

所有分发层检查：维数、空张量、元素个数不超过 `INT_MAX`（kernel 使用 `int` 下标）、各输入形状互相匹配、所有输入位于同一设备。错误信息包含算子名和实际形状，例如：

```text
linear: x [2, 3] and weight [5, 4] (expects Cout x Cin) cannot be multiplied
conv2d: weight (expects Cout x Cin x 3 x 3): expected shape [4, 3, 3, 3], got [4, 3, 5, 5]
cross_entropy: label[1] = 10.000000 is not a class index in [0, 10)
```

### 1.4 MNIST 读取

MNIST 为 idx 格式，所有整数为大端序：

| 偏移 | 长度 | 内容 |
| --- | --- | --- |
| 0 | 2 | 0 |
| 2 | 1 | 数据类型，`0x08` 为 unsigned byte |
| 3 | 1 | 维数 $d$（图片 3，标签 1） |
| 4 | $4d$ | 各维大小 |
| $4 + 4d$ | — | 数据，行主序 |

`mnist.py` 的流程：

1. **下载**：首次运行时下载 4 个 `.gz` 文件到 `data/mnist/`，并校验 MD5。
2. **解析头部**：`struct.unpack_from(">HBB", data, 0)` 读出数据类型和维数，`struct.unpack_from(f">{d}I", data, 4)` 读出各维大小；数据类型不是 `0x08` 时报错。
3. **转为 numpy**：数据部分用 `np.frombuffer(data, np.uint8, offset=4 + 4d)` 直接解释为数组，再按头部的形状 reshape，并检查长度一致。训练集有 4700 万个像素，用 `frombuffer` 不拷贝，比逐个 `struct.unpack` 快得多。
4. **转为 Tensor**：`to_tensor` 把图片转为 `float32`、除以 255 并加上通道维，得到 $(N, 1, 28, 28)$，可直接送入 `conv2d`；label 为 $(N,)$，由 `from_numpy` 自动从 `uint8` 转为 `float32`，可直接送入 `cross_entropy`。两者都通过 `Tensor.from_numpy`（即 `py::array_t`）转换。
5. **按 batch 迭代**：`batches(images, labels, batch_size, rng=...)` 产出 `(x, y)`，传入 `rng` 时打乱顺序。

`python mnist.py` 的输出：

```text
train: images (60000, 28, 28) uint8, labels (60000,), classes [5923, 6742, 5958, 6131, 5842, 5421, 5918, 6265, 5851, 5949]
test : images (10000, 28, 28) uint8, labels (10000,), classes [980, 1135, 1032, 1010, 982, 892, 958, 1028, 974, 1009]
x = Tensor(shape=[64, 1, 28, 28], device=GPU), y = Tensor(shape=[64], device=GPU)
logits = Tensor(shape=[64, 10], device=GPU), loss = 2.3154 (random init, ~ln 10 = 2.30)
```

最后一行将一个 batch 依次通过 conv2d → relu → max_pool2d → linear → cross_entropy（随机参数），loss 接近 $\ln 10$。

## 2. 运行方式

```bash
uv sync                    # 安装依赖并编译
uv run pytest -v           # 单元测试
uv run python mnist.py     # MNIST 读取
```

## 3. 单元测试

### 3.1 方法

- 正向与 `torch.nn.functional` 对比；反向用同一个随机上游梯度调用 PyTorch autograd，与 `*_backward` 的结果对比。
- 每个算子在 CPU 和 GPU 上各测一遍。
- 用 `torch.testing.assert_close` 断言，判定条件为 $|a - b| \le \text{atol} + \text{rtol}\cdot|b|$：逐元素算子 $\text{atol} = \text{rtol} = 10^{-5}$；全连接与卷积包含长度为 $C_{in}$、$9C_{in}$ 或 $NHW$ 的 float 累加，取 $10^{-4}$。标量 loss 用 `pytest.approx(rel=1e-5)`。
- 随机数种子固定，结果可复现。

针对性的输入：

| 算子 | 输入 | 目的 |
| --- | --- | --- |
| Cross Entropy | $N = 1000$、$C = 100$ | 多个 block 原子累加 loss；每个 lane 处理多个类别 |
| | logits 整体加 1000 | 数值稳定性（softmax 平移不变） |
| | 正确类别概率下溢 | 验证截断后的 loss 与有限梯度 |
| 全连接 | $C_{in} = C_{out}$ | 权重布局转置时形状不变，只有数值能发现错误 |
| 卷积 | $1 \times 1$ 图像、$H \ne W$ | 边界全为 padding；非方形 |
| Max Pooling | $(k, s, p) = (3, 2, 1), (3, 1, 1)$ | 窗口重叠且带 padding |
| | 输入元素互不相同 | 避免并列最大值导致 argmax 不唯一 |

另外测试了：Tensor 与 numpy 的往返转换（不同维数、dtype、不连续数组）；非法输入（label 越界或非整数、形状不匹配、设备不一致、卷积核非 $3 \times 3$）应抛出 `ValueError`；MNIST 的 idx 解析（用 `struct.pack` 手工构造文件）、归一化与 batch 划分。

### 3.2 结果

环境：RTX 5070 Ti Laptop GPU，CUDA 13.4，PyTorch 2.14.1。**81 个用例全部通过**，完整输出见 [test_results.txt](test_results.txt)。

| 分组 | Tensor | ReLU | Sigmoid | SoftMax | Cross Entropy | 全连接 | 卷积 | Max Pooling | MNIST |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 用例数 | 15 | 6 | 6 | 6 | 17 | 7 | 7 | 9 | 8 |

与 PyTorch 的最大绝对误差（所有测试尺寸中的最大值）：

| 算子 | 输出 | CPU | GPU |
| --- | --- | ---: | ---: |
| ReLU | $y$ / $dx$ | 0 / 0 | 0 / 0 |
| Sigmoid | $y$ / $dx$ | 9.1e-13 / 3.0e-8 | 1.2e-7 / 3.0e-8 |
| SoftMax | $y$ | 6.6e-7 | 2.4e-7 |
| Cross Entropy | loss / $dz$ | 4.8e-7 / 1.5e-8 | 9.5e-7 / 1.5e-8 |
| 全连接 | $y$ / $dx$ / $dw$ / $db$ | 9.5e-7 / 1.8e-7 / 3.8e-6 / 9.5e-7 | 1.1e-6 / 2.4e-7 / 1.9e-6 / 1.9e-6 |
| 卷积 | $y$ / $dx$ / $dw$ / $db$ | 7.2e-7 / 1.4e-6 / 3.5e-5 / 1.1e-5 | 9.5e-7 / 1.9e-6 / 3.4e-5 / 1.3e-5 |
| Max Pooling | $y$ / mask / $dx$ | 0 / 0 / 0 | 0 / 0 / 0 |

- ReLU 与 Max Pooling 不涉及浮点运算，误差为 0，mask 与 PyTorch 的 argmax 下标完全一致。
- 其余误差为 float 舍入及累加顺序不同所致。卷积 $dw$ 的绝对误差最大，来自 $28 \times 28$ 输入上 1568 项的求和；此时 $|dw|$ 约为 117，相对误差约 $2 \times 10^{-7}$。
