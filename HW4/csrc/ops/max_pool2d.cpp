#include "ops/max_pool2d.h"
#include "ops/checks.h"
#include "ops/cpu/kernels.h"
#include "ops/cuda/kernels.h"

namespace mytensor {

namespace {

struct PoolShape {
  int N, C, H, W, out_h, out_w;
};

PoolShape check_pool(const Tensor<float> &x, int k, int stride, int pad,
                     const std::string &where) {
  detail::check_ndim(x, 4, where + ": x");
  if (k <= 0 || stride <= 0 || pad < 0)
    detail::fail(where, "kernel_size and stride must be positive, padding "
                        "non-negative");
  // Same limit as PyTorch; it also guarantees every window overlaps the input,
  // so the argmax is always a real element.
  if (2 * pad > k)
    detail::fail(where, "padding must be at most half of kernel_size");

  PoolShape s{detail::dim(x, 0), detail::dim(x, 1), detail::dim(x, 2),
              detail::dim(x, 3), 0, 0};
  if (s.H + 2 * pad < k || s.W + 2 * pad < k)
    detail::fail(where, "input " + detail::shape_str(x.shape()) +
                            " is smaller than the kernel");
  s.out_h = (s.H + 2 * pad - k) / stride + 1;
  s.out_w = (s.W + 2 * pad - k) / stride + 1;
  return s;
}

std::vector<uint64_t> out_shape(const PoolShape &s) {
  return {static_cast<uint64_t>(s.N), static_cast<uint64_t>(s.C),
          static_cast<uint64_t>(s.out_h), static_cast<uint64_t>(s.out_w)};
}

} // namespace

std::tuple<Tensor<float>, Tensor<float>> max_pool2d(const Tensor<float> &x,
                                                    int kernel_size,
                                                    int stride, int padding) {
  const PoolShape s = check_pool(x, kernel_size, stride, padding, "max_pool2d");

  Tensor<float> y(out_shape(s), x.device());
  Tensor<float> mask(out_shape(s), x.device());

  if (x.device() == Device::CPU) {
    detail::max_pool2d_forward_cpu(x.data(), y.data(), mask.data(), s.N, s.C,
                                   s.H, s.W, s.out_h, s.out_w, kernel_size,
                                   stride, padding);
  } else {
    detail::max_pool2d_forward_cuda(x.data(), y.data(), mask.data(), s.N, s.C,
                                    s.H, s.W, s.out_h, s.out_w, kernel_size,
                                    stride, padding);
  }

  return {y, mask};
}

Tensor<float> max_pool2d_backward(const Tensor<float> &x,
                                  const Tensor<float> &mask,
                                  const Tensor<float> &grad_output,
                                  int kernel_size, int stride, int padding) {
  const PoolShape s =
      check_pool(x, kernel_size, stride, padding, "max_pool2d_backward");
  detail::check_shape(mask, out_shape(s), "max_pool2d_backward: mask");
  detail::check_shape(grad_output, out_shape(s),
                      "max_pool2d_backward: grad_output");
  detail::check_same_device(x, mask, "max_pool2d_backward");
  detail::check_same_device(x, grad_output, "max_pool2d_backward");

  Tensor<float> grad_x(x.shape(), x.device());

  if (x.device() == Device::CPU) {
    detail::max_pool2d_backward_cpu(mask.data(), grad_output.data(),
                                    grad_x.data(), s.N, s.C, s.H, s.W, s.out_h,
                                    s.out_w, kernel_size, stride, padding);
  } else {
    detail::max_pool2d_backward_cuda(mask.data(), grad_output.data(),
                                     grad_x.data(), s.N, s.C, s.H, s.W,
                                     s.out_h, s.out_w, kernel_size, stride,
                                     padding);
  }

  return grad_x;
}

} // namespace mytensor
