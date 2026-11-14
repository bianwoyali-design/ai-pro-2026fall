#include "ops/linear.h"
#include "ops/checks.h"
#include "ops/cpu/kernels.h"
#include "ops/cuda/kernels.h"

namespace mytensor {

namespace {

// Checks x and weight; returns {N, Cin, Cout}.
std::tuple<int, int, int> check_x_weight(const Tensor<float> &x,
                                         const Tensor<float> &weight,
                                         const std::string &where) {
  detail::check_ndim(x, 2, where + ": x");
  detail::check_ndim(weight, 2, where + ": weight");
  detail::check_same_device(x, weight, where);
  if (x.shape()[1] != weight.shape()[1])
    detail::fail(where, "x " + detail::shape_str(x.shape()) + " and weight " +
                            detail::shape_str(weight.shape()) +
                            " (expects Cout x Cin) cannot be multiplied");
  return {detail::dim(x, 0), detail::dim(x, 1), detail::dim(weight, 0)};
}

} // namespace

Tensor<float> linear(const Tensor<float> &x, const Tensor<float> &weight,
                     const Tensor<float> &bias) {
  const auto [N, Cin, Cout] = check_x_weight(x, weight, "linear");
  detail::check_shape(bias, {weight.shape()[0]}, "linear: bias");
  detail::check_same_device(x, bias, "linear");

  Tensor<float> y({x.shape()[0], weight.shape()[0]}, x.device());

  if (x.device() == Device::CPU) {
    detail::linear_forward_cpu(x.data(), weight.data(), bias.data(), y.data(),
                               N, Cin, Cout);
  } else {
    detail::linear_forward_cuda(x.data(), weight.data(), bias.data(), y.data(),
                                N, Cin, Cout);
  }

  return y;
}

std::tuple<Tensor<float>, Tensor<float>, Tensor<float>>
linear_backward(const Tensor<float> &x, const Tensor<float> &weight,
                const Tensor<float> &grad_output) {
  const auto [N, Cin, Cout] = check_x_weight(x, weight, "linear_backward");
  detail::check_shape(grad_output, {x.shape()[0], weight.shape()[0]},
                      "linear_backward: grad_output");
  detail::check_same_device(x, grad_output, "linear_backward");

  Tensor<float> grad_x(x.shape(), x.device());
  Tensor<float> grad_weight(weight.shape(), x.device());
  Tensor<float> grad_bias({weight.shape()[0]}, x.device());

  if (x.device() == Device::CPU) {
    detail::linear_backward_cpu(x.data(), weight.data(), grad_output.data(),
                                grad_x.data(), grad_weight.data(),
                                grad_bias.data(), N, Cin, Cout);
  } else {
    detail::linear_backward_cuda(x.data(), weight.data(), grad_output.data(),
                                 grad_x.data(), grad_weight.data(),
                                 grad_bias.data(), N, Cin, Cout);
  }

  return {grad_x, grad_weight, grad_bias};
}

} // namespace mytensor
