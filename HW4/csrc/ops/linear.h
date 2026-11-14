#pragma once

#include "tensor/tensor.h"

#include <tuple>

namespace mytensor {

// y = x @ weight^T + bias, same layout as F.linear
// x: (N, Cin), weight: (Cout, Cin), bias: (Cout) -> (N, Cout)
Tensor<float> linear(const Tensor<float> &x, const Tensor<float> &weight,
                     const Tensor<float> &bias);

// Returns (grad_x, grad_weight, grad_bias).
std::tuple<Tensor<float>, Tensor<float>, Tensor<float>>
linear_backward(const Tensor<float> &x, const Tensor<float> &weight,
                const Tensor<float> &grad_output);

} // namespace mytensor
