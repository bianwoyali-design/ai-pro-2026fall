#pragma once

#include "tensor/tensor.h"

namespace mytensor {

// Row-wise softmax. x: (N, C) -> (N, C)
Tensor<float> softmax(const Tensor<float> &x);

} // namespace mytensor
