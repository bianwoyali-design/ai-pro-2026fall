#pragma once

#include "tensor/tensor.h"

#include <tuple>

namespace mytensor {

// 3x3 convolution, stride 1, zero padding 1 (= F.conv2d(..., padding=1)).
// x: (N, Cin, H, W), weight: (Cout, Cin, 3, 3), bias: (Cout)
// -> (N, Cout, H, W)
Tensor<float> conv2d(const Tensor<float> &x, const Tensor<float> &weight,
                     const Tensor<float> &bias);

// Returns (grad_x, grad_weight, grad_bias).
std::tuple<Tensor<float>, Tensor<float>, Tensor<float>>
conv2d_backward(const Tensor<float> &x, const Tensor<float> &weight,
                const Tensor<float> &grad_output);

} // namespace mytensor
