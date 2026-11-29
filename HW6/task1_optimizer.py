"""
本文件我们尝试实现一个Optimizer类，用于优化一个简单的双层Linear Network
本次作业主要的内容将会在opti_epoch内对于一个epoch的参数进行优化
分为SGD_epoch和Adam_epoch两个函数，分别对应SGD和Adam两种优化器
其余函数为辅助函数，也请一并填写
和大作业的要求一致，我们不对数据处理和读取做任何要求
因此你可以引入任何的库来帮你进行数据处理和读取
理论上我们也不需要依赖hw5的内容，如果你需要的话，你可以将hw5对应代码copy到对应位置
"""

import gzip
import struct
from pathlib import Path

import numpy as np
from task0_autodiff import *
from task0_operators import *


def parse_mnist():
    """
    读取MNIST数据集，并进行简单的处理，如归一化
    你可以可以引入任何的库来帮你进行数据处理和读取
    所以不会规定你的输入的格式
    但需要使得输出包括X_tr, y_tr和X_te, y_te
    """
    root = Path(__file__).resolve().parent / "data" / "mnist"

    def read_idx(path):
        with gzip.open(path, "rb") as f:
            data = f.read()
        _, _, ndim = struct.unpack_from(">HBB", data, 0)
        shape = struct.unpack_from(f">{ndim}I", data, 4)
        return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)

    def load(prefix):
        X = read_idx(root / f"{prefix}-images-idx3-ubyte.gz")
        y = read_idx(root / f"{prefix}-labels-idx1-ubyte.gz")
        X = X.reshape(X.shape[0], -1).astype(np.float32) / 255.0
        y = y.astype(np.int64)
        return X, y

    X_tr, y_tr = load("train")
    X_te, y_te = load("t10k")
    return X_tr, y_tr, X_te, y_te


def set_structure(n, hidden_dim, k):
    """
    定义你的网络结构，并进行简单的初始化
    一个简单的网络结构为两个Linear层，中间加上ReLU
    Args:
        n: input dimension of the data.
        hidden_dim: hidden dimension of the network.
        k: output dimension of the network, which is the number of classes.
    Returns:
        List of Weights matrix.
    Example:
    W1 = np.random.randn(n, hidden_dim).astype(np.float32) / np.sqrt(hidden_dim)
    W2 = np.random.randn(hidden_dim, k).astype(np.float32) / np.sqrt(k)
    return list(W1, W2)
    """

    W1 = np.random.randn(n, hidden_dim).astype(np.float32) / np.sqrt(hidden_dim)
    W2 = np.random.randn(hidden_dim, k).astype(np.float32) / np.sqrt(k)
    return [W1, W2]


def forward(X, weights):
    """
    使用你的网络结构，来计算给定输入X的输出
    Args:
        X : 2D input array of size (num_examples, input_dim).
        weights : list of 2D array of layers weights, of shape [(input_dim, hidden_dim)]
    Returns:
        Logits calculated by your network structure.
    Example:
    W1 = weights[0]
    W2 = weights[1]
    return np.maximum(X@W1,0)@W2
    """
    W1 = weights[0]
    W2 = weights[1]
    return np.maximum(X @ W1, 0) @ W2


def softmax_loss(Z, y):
    """
    一个写了很多遍的Softmax loss...

    Args:
        Z : 2D numpy array of shape (batch_size, num_classes),
        containing the logit predictions for each class.
        y : 1D numpy array of shape (batch_size, )
            containing the true label of each example.

    Returns:
        Average softmax loss over the sample.
    """
    m = Z.shape[0]
    Z = Z - Z.max(axis=1, keepdims=True)
    log_sum_exp = np.log(np.exp(Z).sum(axis=1))
    return np.mean(log_sum_exp - Z[np.arange(m), y])


def opti_epoch(
    X, y, weights, lr=0.1, batch=100, beta1=0.9, beta2=0.999, using_adam=False
):
    """
    优化一个epoch
    具体请参考SGD_epoch 和 Adam_epoch的代码
    """
    if using_adam:
        Adam_epoch(X, y, weights, lr=lr, batch=batch, beta1=beta1, beta2=beta2)
    else:
        SGD_epoch(X, y, weights, lr=lr, batch=batch)


def compute_grads(X, y, weights):
    W1, W2 = weights
    m = X.shape[0]
    Z1 = X @ W1
    A1 = np.maximum(Z1, 0)
    logits = A1 @ W2
    E = np.exp(logits - logits.max(axis=1, keepdims=True))
    S = E / E.sum(axis=1, keepdims=True)
    I_y = np.zeros_like(S)
    I_y[np.arange(m), y] = 1
    G2 = S - I_y
    G1 = (G2 @ W2.T) * (Z1 > 0)
    return [X.T @ G1 / m, A1.T @ G2 / m]


def SGD_epoch(X, y, weights, lr=0.1, batch=100):
    """
    SGD优化一个List of Weights
    本函数应该inplace地修改Weights矩阵来进行优化
    用学习率简单更新Weights

    Args:
        X : 2D input array of size (num_examples, input_dim).
        y : 1D class label array of size (num_examples,)
        weights : list of 2D array of layers weights, of shape [(input_dim, hidden_dim)]
        lr (float): step size (learning rate) for SGD
        batch (int): size of SGD minibatch

    Returns:
        None
    """
    for i in range(0, X.shape[0], batch):
        X_b, y_b = X[i : i + batch], y[i : i + batch]
        grads = compute_grads(X_b, y_b, weights)
        for j, g in enumerate(grads):
            weights[j] -= lr * g


_adam_state = {}


def Adam_epoch(X, y, weights, lr=0.1, batch=100, beta1=0.9, beta2=0.999):
    """
    ADAM优化一个
    本函数应该inplace地修改Weights矩阵来进行优化
    使用Adaptive Moment Estimation来进行更新Weights
    具体步骤可以是：
    1. 增加时间步 $t$。
    2. 计算当前梯度 $g$。
    3. 更新一阶矩向量：$m = \beta_1 \\cdot m + (1 - \beta_1) \\cdot g$。
    4. 更新二阶矩向量：$v = \beta_2 \\cdot v + (1 - \beta_2) \\cdot g^2$。
    5. 计算偏差校正后的一阶和二阶矩估计：$\\hat{m} = m / (1 - \beta_1^t)$ 和 $\\hat{v} = v / (1 - \beta_2^t)$。
    6. 更新参数：$\theta = \theta - \\eta \\cdot \\hat{m} / (\\sqrt{\\hat{v}} + \\epsilon)$。
    其中$\\eta$表示学习率，$\beta_1$和$\beta_2$是平滑参数，
    $t$表示时间步，$\\epsilon$是为了维持数值稳定性而添加的常数，如1e-8。

    Args:
        X : 2D input array of size (num_examples, input_dim).
        y : 1D class label array of size (num_examples,)
        weights : list of 2D array of layers weights, of shape [(input_dim, hidden_dim)]
        lr (float): step size (learning rate) for SGD
        batch (int): size of SGD minibatch
        beta1 (float): smoothing parameter for first order momentum
        beta2 (float): smoothing parameter for second order momentum

    Returns:
        None
    """
    eps = 1e-8
    s = _adam_state
    if s.get("weights") is not weights:
        s["weights"] = weights
        s["t"] = 0
        s["m"] = [np.zeros_like(W) for W in weights]
        s["v"] = [np.zeros_like(W) for W in weights]
    m, v = s["m"], s["v"]

    for i in range(0, X.shape[0], batch):
        X_b, y_b = X[i : i + batch], y[i : i + batch]
        s["t"] += 1
        t = s["t"]
        grads = compute_grads(X_b, y_b, weights)
        for j, g in enumerate(grads):
            m[j] = beta1 * m[j] + (1 - beta1) * g
            v[j] = beta2 * v[j] + (1 - beta2) * g**2
            m_hat = m[j] / (1 - beta1**t)
            v_hat = v[j] / (1 - beta2**t)
            weights[j] -= lr * m_hat / (np.sqrt(v_hat) + eps)


def loss_err(h, y):
    """
    计算给定预测结果h和真实标签y的loss和error
    """
    return softmax_loss(h, y), np.mean(h.argmax(axis=1) != y)


def train_nn(
    X_tr,
    y_tr,
    X_te,
    y_te,
    weights,
    hidden_dim=500,
    epochs=10,
    lr=0.5,
    batch=100,
    beta1=0.9,
    beta2=0.999,
    using_adam=False,
):
    """
    训练过程
    """
    n, k = X_tr.shape[1], y_tr.max() + 1
    weights = set_structure(n, hidden_dim, k)
    np.random.seed(0)

    print("| Epoch | Train Loss | Train Err | Test Loss | Test Err |")
    for epoch in range(epochs):
        opti_epoch(
            X_tr,
            y_tr,
            weights,
            lr=lr,
            batch=batch,
            beta1=beta1,
            beta2=beta2,
            using_adam=using_adam,
        )
        train_loss, train_err = loss_err(forward(X_tr, weights), y_tr)
        test_loss, test_err = loss_err(forward(X_te, weights), y_te)
        print(
            f"|  {epoch:>4} |    {train_loss:.5f} |   {train_err:.5f} |   {test_loss:.5f} |  {test_err:.5f} |"
        )


if __name__ == "__main__":
    X_tr, y_tr, X_te, y_te = parse_mnist()
    weights = set_structure(X_tr.shape[1], 100, y_tr.max() + 1)
    ## using SGD optimizer
    train_nn(
        X_tr,
        y_tr,
        X_te,
        y_te,
        weights,
        hidden_dim=100,
        epochs=20,
        lr=0.2,
        batch=100,
        beta1=0.9,
        beta2=0.999,
        using_adam=False,
    )
    ## using Adam optimizer
    # train_nn(X_tr, y_tr, X_te, y_te, weights, hidden_dim=100, epochs=20, lr = 0.2, batch=100, beta1=0.9, beta2=0.999, using_adam=True)
