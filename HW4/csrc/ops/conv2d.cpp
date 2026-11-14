#include "ops/conv2d.h"
#include "ops/checks.h"
#include "ops/cpu/kernels.h"
#include "ops/cuda/kernels.h"

namespace mytensor {

namespace {

constexpr uint64_t KS = 3; // fixed by the HW3 kernels

struct ConvShape {
  int N, Cin, Cout, H, W;
};

ConvShape check_x_weight(const Tensor<float> &x, const Tensor<float> &weight,
                         const std::string &where) {
  detail::check_ndim(x, 4, where + ": x");
  detail::check_ndim(weight, 4, where + ": weight");
  detail::check_same_device(x, weight, where);
  detail::check_shape(weight, {weight.shape()[0], x.shape()[1], KS, KS},
                      where + ": weight (expects Cout x Cin x 3 x 3)");
  return {detail::dim(x, 0), detail::dim(x, 1), detail::dim(weight, 0),
          detail::dim(x, 2), detail::dim(x, 3)};
}

std::vector<uint64_t> out_shape(const Tensor<float> &x,
                                const Tensor<float> &weight) {
  return {x.shape()[0], weight.shape()[0], x.shape()[2], x.shape()[3]};
}

} // namespace

Tensor<float> conv2d(const Tensor<float> &x, const Tensor<float> &weight,
                     const Tensor<float> &bias) {
  const ConvShape s = check_x_weight(x, weight, "conv2d");
  detail::check_shape(bias, {weight.shape()[0]}, "conv2d: bias");
  detail::check_same_device(x, bias, "conv2d");

  Tensor<float> y(out_shape(x, weight), x.device());

  if (x.device() == Device::CPU) {
    detail::conv2d_forward_cpu(x.data(), weight.data(), bias.data(), y.data(),
                               s.N, s.Cin, s.Cout, s.H, s.W);
  } else {
    detail::conv2d_forward_cuda(x.data(), weight.data(), bias.data(), y.data(),
                                s.N, s.Cin, s.Cout, s.H, s.W);
  }

  return y;
}

std::tuple<Tensor<float>, Tensor<float>, Tensor<float>>
conv2d_backward(const Tensor<float> &x, const Tensor<float> &weight,
                const Tensor<float> &grad_output) {
  const ConvShape s = check_x_weight(x, weight, "conv2d_backward");
  detail::check_shape(grad_output, out_shape(x, weight),
                      "conv2d_backward: grad_output");
  detail::check_same_device(x, grad_output, "conv2d_backward");

  Tensor<float> grad_x(x.shape(), x.device());
  Tensor<float> grad_weight(weight.shape(), x.device());
  Tensor<float> grad_bias({weight.shape()[0]}, x.device());

  if (x.device() == Device::CPU) {
    detail::conv2d_backward_cpu(x.data(), weight.data(), grad_output.data(),
                                grad_x.data(), grad_weight.data(),
                                grad_bias.data(), s.N, s.Cin, s.Cout, s.H,
                                s.W);
  } else {
    detail::conv2d_backward_cuda(x.data(), weight.data(), grad_output.data(),
                                 grad_x.data(), grad_weight.data(),
                                 grad_bias.data(), s.N, s.Cin, s.Cout, s.H,
                                 s.W);
  }

  return {grad_x, grad_weight, grad_bias};
}

} // namespace mytensor
