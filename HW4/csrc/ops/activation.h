#pragma once

#include "tensor/tensor.h"

namespace mytensor {

template <typename T> Tensor<T> relu(const Tensor<T> &x);
template <typename T>
Tensor<T> relu_backward(const Tensor<T> &x, const Tensor<T> &grad_output);

template <typename T> Tensor<T> sigmoid(const Tensor<T> &x);
template <typename T>
Tensor<T> sigmoid_backward(const Tensor<T> &y, const Tensor<T> &grad_output);

} // namespace mytensor