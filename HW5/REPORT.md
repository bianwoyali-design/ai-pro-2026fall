# HW5 实验报告

## 1. 运算符的前向运算（`task1_operators.py`）

每个 `compute` 都直接调用对应的 numpy 运算：

| 算子 | `compute` |
| --- | --- |
| `PowerScalar` | `a ** scalar` |
| `EWiseDiv` / `DivScalar` | `a / b`、`a / scalar` |
| `Transpose` | `np.swapaxes`，`axes=None` 时交换最后两维，否则交换 `axes` 给出的两维 |
| `Reshape` | `np.reshape(a, shape)` |
| `BroadcastTo` | `np.broadcast_to(a, shape)` |
| `Summation` | `np.sum(a, axis=axes)`，`axes` 可以是 `None`、整数或元组 |
| `MatMul` | `np.matmul(a, b)`，支持批量矩阵乘法及批维广播 |
| `Negate` / `Log` / `Exp` / `ReLU` | `-a`、`np.log`、`np.exp`、`np.maximum(a, 0)` |

## 2. 梯度的反向计算（`task1_operators.py`）

所有 `gradient` 都只用 `Tensor` 运算（`+ * / @`、`summation`、`reshape`、`broadcast_to` 等）组合出梯度，不直接操作 numpy 数组。因此梯度本身也是计算图中的节点，可以再次求导（二阶导）。

| 算子 | 对输入的梯度（g 为 `out_grad`） |
| --- | --- |
| `PowerScalar` | g * n * a^(n-1) |
| `EWiseDiv` | g / b，  -g * a / b^2 |
| `DivScalar` | g / scalar |
| `Transpose` | 对 g 做同样的交换（交换两维是自身的逆） |
| `Reshape` | 把 g reshape 回输入形状 |
| `BroadcastTo` | 把 g 在被广播的维度上求和，再 reshape 回输入形状 |
| `Summation` | 在被求和的维度上把 g reshape 成大小 1，再 broadcast 回输入形状 |
| `MatMul` | g @ B^T，  A^T @ g，再各自求和回 A、B 的形状 |
| `Negate` | -g |
| `Log` | g / a |
| `Exp` | g * exp(a)，直接复用输出节点 `node` |
| `ReLU` | g * 1[a > 0]，掩码作为常量节点 |

广播的处理放在辅助函数 `_sum_to_shape(grad, shape)` 中：对 grad 多出的前导维，以及 `shape` 中为 1 而 grad 中不为 1 的维求和，再 reshape 成 `shape`。`BroadcastTo` 和 `MatMul` 共用它。例如 `(6, 6, 5, 4) @ (4, 3)` 中，B 的梯度 A^T @ g 的形状是 `(6, 6, 4, 3)`，需要对前两维求和才得到 `(4, 3)`。

`ReLU` 的掩码在 0 处不可导、其余处导数为 0，所以用 `Tensor.make_const` 作为常量参与运算，梯度不会流向它。

## 3. 拓扑排序（`task2_autodiff.py`）

`find_topo_sort` 对每个输出节点调用 `topo_sort_dfs`。`topo_sort_dfs` 沿 `node.inputs` 递归做后序 DFS：先访问全部输入，再把自己加入列表。`visited` 集合保证被多次使用的节点（如 `a * a` 中的 `a`）只加入一次。由于每个节点都排在它的所有输入之后，得到的就是拓扑序。

## 4. 自动微分（`task2_autodiff.py`）

`compute_gradient_of_variables` 按逆拓扑序遍历：

1. 取出 `node_to_output_grads_list[node]` 中收集到的全部梯度贡献，用 `Tensor` 加法求和，写入 `node.grad`。逆拓扑序保证此时所有使用 `node` 的节点都已处理，贡献已收齐。
2. 叶子节点（`op is None`）到此结束。
3. 否则调用 `node.op.gradient_as_tuple(grad, node)`，把每个输入的梯度追加到该输入的贡献列表中。同一节点被多次用作输入时，每次使用各追加一份，在第 1 步累加。

由于第 1、3 步都在构建计算图，对 `x.grad` 再调用 `backward()` 即得到二阶导，`test_task2_auto_diff.py` 中 gradient of gradient 的检验即验证了这一点。

## 5. 测试结果

```
$ python -m pytest test_task1_forward.py test_task1_backward.py test_task2_topo_sort.py test_task2_auto_diff.py
22 passed
```

另外对没有给出测试的部分做了补充检验，全部通过：

- `log`、`exp`、`relu` 的前向结果与数值梯度检验；
- `EWisePow` 的梯度（依赖 `Log`）；
- `power_scalar` 指数为 3（给出的测试中指数恒为 0）；
- 负数 / 整数 `axes` 的 `summation`，`axes=None` 的 `transpose`；
- 批维带广播的 `matmul`，如 `(1, 5, 4) @ (6, 4, 3)`、`(6, 1, 5, 4) @ (3, 4, 2)`；
- 含 `log`、`exp`、`relu`、`/`、`**` 的组合表达式经 `backward()` 的梯度；
- 二阶导：exp(x)^2 的二阶导为 4 exp(2x)，x^3 的二阶导为 6x。
