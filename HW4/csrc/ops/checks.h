#pragma once

#include "tensor/tensor.h"

#include <climits>
#include <cstddef>
#include <stdexcept>
#include <string>

// Argument checks shared by the op dispatchers. Failures throw
// std::invalid_argument, which pybind11 turns into ValueError.
namespace mytensor::detail {

[[noreturn]] inline void fail(const std::string &where,
                              const std::string &what) {
  throw std::invalid_argument(where + ": " + what);
}

inline std::string shape_str(const std::vector<uint64_t> &shape) {
  std::string s = "[";
  for (size_t i = 0; i < shape.size(); ++i)
    s += (i ? ", " : "") + std::to_string(shape[i]);
  return s + "]";
}

// The HW3 kernels index with int, so every dim and the element count must fit.
inline void check_ndim(const Tensor<float> &t, size_t ndim,
                       const std::string &where) {
  const auto shape = t.shape();
  if (shape.size() != ndim)
    fail(where, "expected " + std::to_string(ndim) + "-D tensor, got shape " +
                    shape_str(shape));
  for (uint64_t d : shape)
    if (d == 0)
      fail(where, "empty tensor, shape " + shape_str(shape));
  if (t.numel() > static_cast<size_t>(INT_MAX))
    fail(where, "too many elements for int indexing");
}

inline int dim(const Tensor<float> &t, size_t axis) {
  return static_cast<int>(t.shape()[axis]);
}

inline void check_shape(const Tensor<float> &t,
                        const std::vector<uint64_t> &expected,
                        const std::string &where) {
  if (t.shape() != expected)
    fail(where, "expected shape " + shape_str(expected) + ", got " +
                    shape_str(t.shape()));
}

inline void check_same_device(const Tensor<float> &a, const Tensor<float> &b,
                              const std::string &where) {
  if (a.device() != b.device())
    fail(where, "tensors are on different devices");
}

} // namespace mytensor::detail
