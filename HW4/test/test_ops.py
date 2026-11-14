import mytensor as mt
import numpy as np
import pytest
import torch
import torch.nn.functional as F

DEVICES = [mt.Device.CPU, mt.Device.GPU]


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def to_mt(a, device):
    return mt.Tensor.from_numpy(np.asarray(a, dtype=np.float32), device)


def to_torch(a, grad=False):
    return torch.tensor(np.asarray(a, dtype=np.float32), requires_grad=grad)


def assert_close(
    actual: mt.Tensor, expected: torch.Tensor | None, atol=1e-5, rtol=1e-5
):
    assert expected is not None, "reference is None (forgot backward()?)"
    torch.testing.assert_close(
        torch.from_numpy(actual.numpy()), expected.detach(), atol=atol, rtol=rtol
    )


@pytest.mark.parametrize("device", DEVICES, ids=["cpu", "gpu"])
@pytest.mark.parametrize("shape", [(1, 10), (37, 10), (8, 100)])
def test_softmax(device, shape, rng):
    x = rng.standard_normal(shape) * 5
    assert_close(mt.softmax(to_mt(x, device)), F.softmax(to_torch(x), dim=1))


@pytest.mark.parametrize("device", DEVICES, ids=["cpu", "gpu"])
@pytest.mark.parametrize(
    "N, C",
    [
        (1, 10),  # single sample
        (64, 10),  # MNIST-like
        (1000, 10),  # > 256 rows: several blocks atomically add into one loss
        (16, 100),  # C > 32: each warp lane handles several classes
    ],
)
def test_cross_entropy(device, N, C, rng):
    z = rng.standard_normal((N, C)) * 3
    label = rng.integers(0, C, N)

    tz = to_torch(z, grad=True)
    ref = F.cross_entropy(tz, torch.from_numpy(label))
    ref.backward()

    loss, prob = mt.cross_entropy(to_mt(z, device), to_mt(label, device))
    assert loss == pytest.approx(ref.item(), rel=1e-5, abs=1e-6)
    assert_close(prob, F.softmax(to_torch(z), dim=1))
    assert_close(mt.cross_entropy_backward(prob, to_mt(label, device)), tz.grad)


@pytest.mark.parametrize("device", DEVICES, ids=["cpu", "gpu"])
def test_cross_entropy_large_logits(device, rng):
    # softmax is shift-invariant; +1000 overflows exp() unless the row max is
    # subtracted first, while leaving the probabilities (and torch's result)
    # unchanged
    z = rng.standard_normal((8, 10)) * 3 + 1000
    label = rng.integers(0, 10, 8)
    tz = to_torch(z, grad=True)
    ref = F.cross_entropy(tz, torch.from_numpy(label))
    ref.backward()

    loss, prob = mt.cross_entropy(to_mt(z, device), to_mt(label, device))
    assert np.isfinite(loss)
    assert loss == pytest.approx(ref.item(), rel=1e-4)
    assert_close(mt.cross_entropy_backward(prob, to_mt(label, device)), tz.grad)


@pytest.mark.parametrize("device", DEVICES, ids=["cpu", "gpu"])
def test_cross_entropy_clamps_underflow(device):
    # Row 0: p(label) ~ e^-100 underflows to 0 in float32; the implementation
    # clamps p >= 1e-12, so that row contributes -log(1e-12) instead of inf.
    # (torch uses log_softmax and would give ~101 here, so compare to the
    # clamped value, not to F.cross_entropy.)
    z = np.array([[0, 0, 0, -100], [1, 2, 3, 4]])
    label = np.array([3, 3])
    expect = (-np.log(1e-12) + np.log(1 + np.exp(-1) + np.exp(-2) + np.exp(-3))) / 2

    loss, prob = mt.cross_entropy(to_mt(z, device), to_mt(label, device))
    assert loss == pytest.approx(expect, rel=1e-5)
    grad = mt.cross_entropy_backward(prob, to_mt(label, device)).numpy()
    assert np.all(np.isfinite(grad))
    assert grad[0, 3] == pytest.approx(-0.5, abs=1e-6)  # (p - 1) / N with p ~ 0


@pytest.mark.parametrize(
    "label, match",
    [
        ([0, 10], "not a class index"),  # == C
        ([0, -1], "not a class index"),  # negative
        ([0, 1.5], "not a class index"),  # not an integer
        ([0, 1, 2], "expected shape"),  # length != N
    ],
)
def test_cross_entropy_rejects_bad_label(label, match):
    logits = to_mt(np.zeros((2, 10)), mt.Device.GPU)
    with pytest.raises(ValueError, match=match):
        mt.cross_entropy(logits, to_mt(label, mt.Device.GPU))


def test_cross_entropy_rejects_mixed_devices():
    with pytest.raises(ValueError, match="different devices"):
        mt.cross_entropy(
            to_mt(np.zeros((2, 10)), mt.Device.GPU), to_mt([0, 1], mt.Device.CPU)
        )


@pytest.mark.parametrize("device", DEVICES, ids=["cpu", "gpu"])
@pytest.mark.parametrize(
    "N, Cin, Cout",
    [
        (1, 784, 10),  # single sample, MNIST classifier head
        (33, 70, 13),  # odd sizes expose wrong leading dimensions in GEMM
        (16, 16, 16),  # square W: a transposed layout would go unnoticed otherwise
    ],
)
def test_linear(device, N, Cin, Cout, rng):
    x = rng.standard_normal((N, Cin))
    w = rng.standard_normal((Cout, Cin)) * 0.1
    b = rng.standard_normal(Cout)
    dy = rng.standard_normal((N, Cout))

    tx, tw, tb = to_torch(x, True), to_torch(w, True), to_torch(b, True)
    ref = F.linear(tx, tw, tb)
    ref.backward(to_torch(dy))

    X, W = to_mt(x, device), to_mt(w, device)
    y = mt.linear(X, W, to_mt(b, device))
    gx, gw, gb = mt.linear_backward(X, W, to_mt(dy, device))

    # GEMM accumulates over Cin / N terms, so allow more float32 rounding
    tol = {"atol": 1e-4, "rtol": 1e-4}
    assert_close(y, ref, **tol)
    assert_close(gx, tx.grad, **tol)
    assert_close(gw, tw.grad, **tol)
    assert_close(gb, tb.grad, **tol)


def test_linear_rejects_bad_shape():
    x = to_mt(np.zeros((2, 3)), mt.Device.GPU)
    w = to_mt(np.zeros((5, 4)), mt.Device.GPU)  # Cin = 4 != 3
    with pytest.raises(ValueError, match="cannot be multiplied"):
        mt.linear(x, w, to_mt(np.zeros(5), mt.Device.GPU))


@pytest.mark.parametrize("device", DEVICES, ids=["cpu", "gpu"])
@pytest.mark.parametrize(
    "shape",
    [(10,), (4, 5), (2, 3, 4, 5)],
)
def test_relu(device, shape, rng):
    x = rng.standard_normal(shape)
    dy = rng.standard_normal(shape)

    tx = to_torch(x, True)
    ref = F.relu(tx)
    ref.backward(to_torch(dy))

    X = to_mt(x, device)
    y = mt.relu(X)
    gx = mt.relu_backward(X, to_mt(dy, device))

    assert_close(y, ref)
    assert_close(gx, tx.grad)


@pytest.mark.parametrize("device", DEVICES, ids=["cpu", "gpu"])
@pytest.mark.parametrize(
    "shape",
    [(10,), (4, 5), (2, 3, 4, 5)],
)
def test_sigmoid(device, shape, rng):
    x = rng.standard_normal(shape) * 5  # reach the saturated tails too
    dy = rng.standard_normal(shape)

    tx = to_torch(x, True)
    ref = torch.sigmoid(tx)
    ref.backward(to_torch(dy))

    y = mt.sigmoid(to_mt(x, device))
    gx = mt.sigmoid_backward(y, to_mt(dy, device))  # takes the output y, not x

    assert_close(y, ref)
    assert_close(gx, tx.grad)


@pytest.mark.parametrize("device", DEVICES, ids=["cpu", "gpu"])
@pytest.mark.parametrize(
    "N, Cin, Cout, H, W",
    [
        (2, 1, 4, 28, 28),  # MNIST input layer
        (2, 3, 5, 7, 6),  # odd sizes, H != W
        (3, 4, 2, 1, 1),  # 1x1 image: every neighbour is padding
    ],
)
def test_conv2d(device, N, Cin, Cout, H, W, rng):
    x = rng.standard_normal((N, Cin, H, W))
    w = rng.standard_normal((Cout, Cin, 3, 3)) * 0.3
    b = rng.standard_normal(Cout)

    tx, tw, tb = to_torch(x, True), to_torch(w, True), to_torch(b, True)
    ref = F.conv2d(tx, tw, tb, padding=1)
    dy = rng.standard_normal(tuple(ref.shape))
    ref.backward(to_torch(dy))

    X, Wt = to_mt(x, device), to_mt(w, device)
    y = mt.conv2d(X, Wt, to_mt(b, device))
    gx, gw, gb = mt.conv2d_backward(X, Wt, to_mt(dy, device))

    # each output sums Cin * 9 products; grad_weight / grad_bias sum over N*H*W
    tol = {"atol": 1e-4, "rtol": 1e-4}
    assert_close(y, ref, **tol)
    assert_close(gx, tx.grad, **tol)
    assert_close(gw, tw.grad, **tol)
    assert_close(gb, tb.grad, **tol)


def test_conv2d_rejects_non_3x3_weight():
    x = to_mt(np.zeros((1, 3, 8, 8)), mt.Device.GPU)
    w = to_mt(np.zeros((4, 3, 5, 5)), mt.Device.GPU)
    with pytest.raises(ValueError, match="3 x 3"):
        mt.conv2d(x, w, to_mt(np.zeros(4), mt.Device.GPU))


@pytest.mark.parametrize("device", DEVICES, ids=["cpu", "gpu"])
@pytest.mark.parametrize(
    "shape, k, s, p",
    [
        ((2, 4, 28, 28), 2, 2, 0),  # usual 2x2 pooling, MNIST size
        ((3, 4, 9, 8), 2, 2, 0),  # odd H: last row is dropped
        ((3, 4, 9, 8), 3, 2, 1),  # overlapping windows with padding
        ((3, 4, 9, 8), 3, 1, 1),  # stride 1: each input sits in up to 9 windows
    ],
)
def test_max_pool2d(device, shape, k, s, p, rng):
    # Distinct values, so every window has a unique max; with ties torch and
    # this implementation may pick different argmax and route grads elsewhere.
    x = rng.permutation(int(np.prod(shape))).reshape(shape) * 0.01

    tx = to_torch(x, True)
    ref, ref_idx = F.max_pool2d(tx, k, s, p, return_indices=True)
    dy = rng.standard_normal(tuple(ref.shape))
    ref.backward(to_torch(dy))

    X = to_mt(x, device)
    y, mask = mt.max_pool2d(X, k, s, p)
    gx = mt.max_pool2d_backward(X, mask, to_mt(dy, device), k, s, p)

    assert_close(y, ref)
    # torch's indices use the same convention: offset within the (n, c) plane
    np.testing.assert_array_equal(mask.numpy(), ref_idx.numpy())
    assert_close(gx, tx.grad)


def test_max_pool2d_rejects_large_padding():
    x = to_mt(np.zeros((1, 1, 4, 4)), mt.Device.GPU)
    with pytest.raises(ValueError, match="at most half"):
        mt.max_pool2d(x, 2, 2, 2)


@pytest.mark.parametrize("device", DEVICES, ids=["cpu", "gpu"])
@pytest.mark.parametrize("shape", [(), (7,), (3, 4), (2, 3, 4, 5)])
def test_tensor_roundtrip(device, shape, rng):
    x = rng.standard_normal(shape).astype(np.float32)
    t = mt.Tensor.from_numpy(x, device)

    assert t.shape == list(shape)
    assert t.device == device
    assert t.numel() == x.size
    np.testing.assert_array_equal(t.numpy(), x)


def test_tensor_constructor():
    t = mt.Tensor([2, 3], device=mt.Device.GPU)
    assert t.shape == [2, 3]
    assert t.device == mt.Device.GPU
    assert t.numel() == 6


def test_tensor_cpu_gpu_transfer(rng):
    x = rng.standard_normal((3, 4)).astype(np.float32)
    g = mt.Tensor.from_numpy(x).gpu()
    c = g.cpu()

    assert g.device == mt.Device.GPU
    assert c.device == mt.Device.CPU
    np.testing.assert_array_equal(c.numpy(), x)
    np.testing.assert_array_equal(g.clone().numpy(), x)


@pytest.mark.parametrize("dtype", [np.uint8, np.int64, np.float64])
def test_tensor_from_numpy_casts_to_float32(dtype):
    # MNIST pixels come as uint8 and labels as int; both must convert
    x = np.arange(12, dtype=dtype).reshape(3, 4)
    y = mt.Tensor.from_numpy(x, mt.Device.GPU).numpy()

    assert y.dtype == np.float32
    np.testing.assert_array_equal(y, x.astype(np.float32))


def test_tensor_from_non_contiguous(rng):
    x = rng.standard_normal((4, 6)).astype(np.float32)
    for view in (x.T, x[:, ::2], x[::-1]):
        t = mt.Tensor.from_numpy(view, mt.Device.GPU)
        np.testing.assert_array_equal(t.numpy(), view)


def test_tensor_copies_data():
    # from_numpy and numpy() both copy, so later writes don't leak across
    x = np.zeros((2, 2), dtype=np.float32)
    t = mt.Tensor.from_numpy(x)
    x[0, 0] = 1
    a = t.numpy()
    a[1, 1] = 2

    np.testing.assert_array_equal(t.numpy(), np.zeros((2, 2)))
