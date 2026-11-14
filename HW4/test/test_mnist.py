import gzip
import struct

import mytensor as mt
import numpy as np
import pytest

import mnist


def write_idx(path, arr, dtype_code=0x08):
    """Build an idx file by hand, independent of mnist.read_idx."""
    header = struct.pack(">HBB", 0, dtype_code, arr.ndim)
    header += struct.pack(f">{arr.ndim}I", *arr.shape)
    with gzip.open(path, "wb") as f:
        f.write(header + arr.astype(np.uint8).tobytes())


@pytest.mark.parametrize("shape", [(5,), (3, 4, 6)])  # label-like, image-like
def test_read_idx(tmp_path, shape):
    arr = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    write_idx(tmp_path / "x.gz", arr)

    out = mnist.read_idx(tmp_path / "x.gz")
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, arr)


def test_read_idx_rejects_non_ubyte(tmp_path):
    write_idx(tmp_path / "x.gz", np.zeros(3), dtype_code=0x0D)  # 0x0D = float
    with pytest.raises(ValueError, match="unsigned-byte"):
        mnist.read_idx(tmp_path / "x.gz")


def test_read_idx_rejects_truncated(tmp_path):
    header = struct.pack(">HBBI", 0, 0x08, 1, 10)  # claims 10 bytes
    with gzip.open(tmp_path / "x.gz", "wb") as f:
        f.write(header + bytes(7))  # only 7
    with pytest.raises(ValueError, match="expected"):
        mnist.read_idx(tmp_path / "x.gz")


def test_to_tensor():
    images = np.array([[[0, 255], [51, 102]]], dtype=np.uint8)  # (1, 2, 2)
    labels = np.array([7], dtype=np.uint8)

    x, y = mnist.to_tensor(images, labels, mt.Device.GPU)
    assert x.shape == [1, 1, 2, 2]  # channel dim added
    assert y.shape == [1]
    np.testing.assert_allclose(x.numpy()[0, 0], [[0, 1], [0.2, 0.4]], rtol=1e-6)
    np.testing.assert_array_equal(y.numpy(), [7.0])


def test_batches_cover_every_sample_once():
    images = np.arange(10, dtype=np.uint8).reshape(10, 1, 1)
    labels = np.arange(10, dtype=np.uint8)
    seen = []
    for x, y in mnist.batches(images, labels, 4, rng=np.random.default_rng(0)):
        assert x.shape[0] == y.shape[0] <= 4
        # pixel value i was paired with label i, shuffling must keep pairs
        np.testing.assert_allclose(x.numpy().ravel() * 255, y.numpy(), atol=1e-4)
        seen += y.numpy().tolist()
    assert sorted(seen) == list(range(10))


@pytest.mark.skipif(
    not all((mnist.DATA_ROOT / name).exists() for name in mnist.FILES),
    reason="MNIST not downloaded (run `python mnist.py` once)",
)
@pytest.mark.parametrize("train, n", [(True, 60000), (False, 10000)])
def test_load_real_mnist(train, n):
    images, labels = mnist.load_mnist(train=train)
    assert images.shape == (n, 28, 28)
    assert labels.shape == (n,)
    assert labels.max() == 9
    x, y = mnist.to_tensor(images[:128], labels[:128])
    assert x.shape == [128, 1, 28, 28]
    np.testing.assert_array_equal(y.numpy(), labels[:128])
