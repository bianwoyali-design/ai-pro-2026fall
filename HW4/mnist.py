"""读取 MNIST (idx 格式), 转为 numpy 数组, 再转为自己的 mytensor.Tensor.

idx 文件格式 (http://yann.lecun.com/exdb/mnist/), 所有整数均为大端序:
    偏移 0: 2 字节 0x0000
    偏移 2: 1 字节 数据类型 (0x08 = unsigned byte)
    偏移 3: 1 字节 维数 ndim (图片 3, 标签 1)
    偏移 4: ndim 个 4 字节无符号整数, 各维大小
    之后:   数据本体, 行主序

用法: python mnist.py   (首次运行会下载数据到 data/mnist/)
"""

import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np

import mytensor as mt

DATA_ROOT = Path(__file__).parent / "data" / "mnist"

# torchvision 使用的镜像; yann.lecun.com 经常无法访问
MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = {  # 文件名 -> md5
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def download(root: Path = DATA_ROOT) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, md5 in FILES.items():
        path = root / name
        if not path.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(MIRROR + name, path)
        if hashlib.md5(path.read_bytes()).hexdigest() != md5:
            raise RuntimeError(f"{path}: md5 mismatch, delete it and retry")


def read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()

    zero, dtype, ndim = struct.unpack_from(">HBB", data, 0)
    if zero != 0 or dtype != 0x08:
        raise ValueError(f"{path}: not an unsigned-byte idx file")
    shape = struct.unpack_from(f">{ndim}I", data, 4)

    # 头部用 struct 解析; 数据本体有几千万字节, 逐个 struct.unpack 太慢,
    # 直接把剩余字节解释成 uint8 数组 (不拷贝)
    offset = 4 + 4 * ndim
    arr = np.frombuffer(data, dtype=np.uint8, offset=offset)
    if arr.size != np.prod(shape):
        raise ValueError(f"{path}: expected {shape}, got {arr.size} bytes")
    return arr.reshape(shape)


def load_mnist(
    root: Path = DATA_ROOT, train: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """返回 images (N, 28, 28) uint8 和 labels (N,) uint8."""
    download(root)
    prefix = "train" if train else "t10k"
    images = read_idx(root / f"{prefix}-images-idx3-ubyte.gz")
    labels = read_idx(root / f"{prefix}-labels-idx1-ubyte.gz")
    if len(images) != len(labels):
        raise ValueError("image / label count mismatch")
    return images, labels


def to_tensor(images: np.ndarray, labels: np.ndarray, device=mt.Device.GPU):
    """numpy -> mytensor.Tensor, 返回 (x, y).

    x: 图片, 归一化到 [0, 1] 并加上通道维 -> (N, 1, 28, 28), 可直接送入 conv2d
    y: 标签, 以 float 存的类别下标 -> (N,), 可直接送入 cross_entropy
    """
    x = images.astype(np.float32)[:, None] / 255.0
    return (
        mt.Tensor.from_numpy(x, device),
        mt.Tensor.from_numpy(labels, device),  # uint8 由 forcecast 转为 float32
    )


def batches(images, labels, batch_size, device=mt.Device.GPU, rng=None):
    """按 batch 产出 (x, y); 传入 rng 时打乱顺序."""
    idx = np.arange(len(images))
    if rng is not None:
        rng.shuffle(idx)
    for i in range(0, len(idx), batch_size):
        j = idx[i : i + batch_size]
        yield to_tensor(images[j], labels[j], device)


def main() -> None:
    for train in (True, False):
        images, labels = load_mnist(train=train)
        print(
            f"{'train' if train else 'test '}: images {images.shape} {images.dtype}, "
            f"labels {labels.shape}, classes {np.bincount(labels).tolist()}"
        )

    # 转为自己的 Tensor, 并跑一遍 conv -> relu -> pool -> linear -> CE,
    # 确认数据能直接被这些算子使用
    rng = np.random.default_rng(0)
    x, y = next(batches(images, labels, 64, rng=rng))
    print(f"x = {x}, y = {y}")

    def param(*shape, scale=0.1):
        return mt.Tensor.from_numpy(rng.standard_normal(shape) * scale, mt.Device.GPU)

    h = mt.relu(mt.conv2d(x, param(8, 1, 3, 3), param(8)))  # (64, 8, 28, 28)
    h, _ = mt.max_pool2d(h, 2, 2, 0)  # (64, 8, 14, 14)
    # Tensor 还没有 reshape, 借道 numpy 展平
    flat = mt.Tensor.from_numpy(h.numpy().reshape(len(h.numpy()), -1), mt.Device.GPU)
    logits = mt.linear(flat, param(10, 8 * 14 * 14, scale=0.01), param(10))
    loss, _ = mt.cross_entropy(logits, y)
    print(f"logits = {logits}, loss = {loss:.4f} (random init, ~ln 10 = 2.30)")


if __name__ == "__main__":
    main()
