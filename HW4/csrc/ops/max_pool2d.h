#pragma once

#include "tensor/tensor.h"

#include <tuple>

namespace mytensor {

// Square-window max pooling, same output size rule as F.max_pool2d:
//   out = (in + 2 * padding - kernel_size) / stride + 1
// x: (N, C, H, W). Returns (y, mask); mask holds each output's argmax index
// within its (n, c) plane and is needed by the backward.
std::tuple<Tensor<float>, Tensor<float>> max_pool2d(const Tensor<float> &x,
                                                    int kernel_size,
                                                    int stride, int padding);

Tensor<float> max_pool2d_backward(const Tensor<float> &x,
                                  const Tensor<float> &mask,
                                  const Tensor<float> &grad_output,
                                  int kernel_size, int stride, int padding);

} // namespace mytensor
