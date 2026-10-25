# HW3：CNN 常用模块的正向与反向传播

## 项目结构

```text
HW3/
├── HW3.md                  # 作业要求
├── README.md               # 环境与复现说明
├── REPORT.md               # 设计思路与测试结果
├── common.cuh              # 公共工具: 错误检查、cuRAND 初始化、行主序 GEMM 封装
├── fullyConnectedLayer.cu  # 全连接层 + 测试
├── convolutionLayer.cu     # 卷积层 (im2col + GEMM) + 测试
├── maxPoolingLayer.cu      # Max Pooling 层 + 测试
├── softMaxLayer.cu         # SoftMax 层 + 测试
└── crossEntropyLoss.cu     # Cross Entropy Loss with SoftMax + 测试
```

## 环境

- CUDA Toolkit / nvcc（已验证 13.4）及兼容的 NVIDIA 驱动
- cuBLAS、cuRAND（随 CUDA Toolkit 安装）
- 需要可用的 NVIDIA GPU

## 编译与运行

在 `HW3/` 目录下：

```bash
nvcc -O2 fullyConnectedLayer.cu -lcublas -lcurand -o fc
nvcc -O2 convolutionLayer.cu    -lcublas -lcurand -o conv
nvcc -O2 maxPoolingLayer.cu     -lcurand -o maxpool
nvcc -O2 softMaxLayer.cu        -lcurand -o softmax
nvcc -O2 crossEntropyLoss.cu    -lcurand -o celoss
```

不带参数运行时使用默认尺寸，也可以通过命令行指定：

| 程序 | 参数 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `./fc` | `[N Cin Cout]` | `283 1302 29` | |
| `./conv` | `[N Cin Cout H W]` | `3 5 7 7 11` | 卷积核 3×3，stride 1，zero padding 1 |
| `./maxpool` | `[N C H W]` | `53 10 8 8` | 2×2，stride 2；H、W 须为偶数 |
| `./softmax` | `[N C]` | `1024 10` | |
| `./celoss` | `[N C]` | `1024 10` | |

测试方法与结果见 [REPORT.md](REPORT.md)。
