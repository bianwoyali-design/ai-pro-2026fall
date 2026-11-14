# HW4：用 Pybind11 封装 Tensor 与 CNN 算子

将实现的 `Tensor` 和 7 个算子（ReLU、Sigmoid、全连接、卷积、Max Pooling、SoftMax、Cross Entropy）封装为 Python 模块 `mytensor`，所有算子都支持 CPU 与 GPU；读取 MNIST 并转换为 `Tensor`；以 `torch.nn.functional` 为参考进行单元测试。

## 项目结构

```text
HW4/
├── setup.py              # 用 torch 的 CUDAExtension 构建扩展 mytensor._C
├── pyproject.toml        # 依赖 (uv 管理)
├── mnist.py              # MNIST 读取 -> numpy -> Tensor
├── mytensor/__init__.py  # Python 包入口
├── csrc/
│   ├── pybind.cpp        # Python 绑定
│   ├── tensor/           # Tensor
│   └── ops/              # 算子: 分发层 (<op>.cpp) + cpu/、cuda/ 两个后端
├── test/
│   ├── test_ops.py       # Tensor 与 7 个算子的测试
│   └── test_mnist.py     # MNIST 读取与转换的测试
├── test_results.txt      # 测试输出
└── REPORT.md             # 实现方式与测试结果
```

## 环境

- WSL (Linux 6.18)
- CUDA Toolkit（已验证 13.4）
- Python 3.11、PyTorch 2.14.1 (CUDA 13.2)

## 运行

```bash
uv sync                    # 安装依赖并编译 mytensor
uv run pytest -v           # 单元测试 (81 个用例)
uv run python mnist.py     # 读取 MNIST 并转换为 Tensor
```

- `mnist.py` 首次运行会把 MNIST 下载到 `data/mnist/`；未下载时 `test_mnist.py` 中读取真实数据的两个用例会自动跳过。
- 修改 `csrc/` 后可用 `uv run python setup.py build_ext --inplace` 单独重新编译。

## 使用示例

```python
import numpy as np
import mytensor as mt

x = mt.Tensor.from_numpy(np.random.randn(4, 10), mt.Device.GPU)
y = mt.softmax(x)
print(y, y.numpy().sum(axis=1))  # Tensor(shape=[4, 10], device=GPU) [1. 1. 1. 1.]

# 返回多个值的算子返回 tuple
images = mt.Tensor.from_numpy(np.random.rand(2, 1, 28, 28), mt.Device.GPU)
out, mask = mt.max_pool2d(images, 2, 2, 0)  # out: (2, 1, 14, 14)
```

主要接口：

| 类别 | 接口 |
| --- | --- |
| Tensor | `Tensor(shape, device)`、`Tensor.from_numpy(array, device)`、`numpy()`、`shape`、`device`、`numel()`、`cpu()`、`gpu()`、`clone()` |
| 激活 | `relu`、`relu_backward`、`sigmoid`、`sigmoid_backward` |
| 全连接 / 卷积 | `linear`、`linear_backward`、`conv2d`、`conv2d_backward` |
| 池化 | `max_pool2d`、`max_pool2d_backward` |
| 分类 | `softmax`、`cross_entropy`、`cross_entropy_backward` |

各接口的参数、与 PyTorch 的对应关系及测试结果见 [REPORT.md](REPORT.md)。
