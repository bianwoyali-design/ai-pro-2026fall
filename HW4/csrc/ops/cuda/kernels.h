#pragma once

#include <cstddef>

namespace mytensor::detail {
template <typename T> void relu_cuda(const T *x, T *y, size_t n);
template <typename T>
void relu_backward_cuda(const T *x, const T *grad_output, T *grad_input,
                        size_t n);

template <typename T> void sigmoid_cuda(const T *x, T *y, size_t n);
template <typename T>
void sigmoid_backward_cuda(const T *y, const T *grad_output, T *grad_input,
                           size_t n);

} // namespace mytensor::detail