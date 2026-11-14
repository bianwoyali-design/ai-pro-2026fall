#include "ops/softmax.h"
#include "ops/checks.h"
#include "ops/cpu/kernels.h"
#include "ops/cuda/kernels.h"

namespace mytensor {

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

} // namespace mytensor
