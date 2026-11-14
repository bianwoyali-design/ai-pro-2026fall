#include "ops/cross_entropy.h"
#include "ops/checks.h"
#include "ops/cpu/kernels.h"
#include "ops/cuda/kernels.h"

#include <cmath>

namespace mytensor {

namespace {

void check_inputs(const Tensor<float> &scores, const Tensor<float> &label,
                  const std::string &where) {
  detail::check_ndim(scores, 2, where + ": logits/prob");
  detail::check_shape(label, {scores.shape()[0]}, where + ": label");
  detail::check_same_device(scores, label, where);

  // The kernels index P[n * C + label[n]], so a bad label is an out-of-bounds
  // read. Validate on the host; for GPU input this costs one small copy.
  const int C = detail::dim(scores, 1);
  const Tensor<float> h = label.cpu();
  const float *l = h.data();
  for (size_t i = 0; i < h.numel(); ++i) {
    if (l[i] != std::floor(l[i]) || l[i] < 0 || l[i] >= C)
      detail::fail(where, "label[" + std::to_string(i) + "] = " +
                              std::to_string(l[i]) +
                              " is not a class index in [0, " +
                              std::to_string(C) + ")");
  }
}

} // namespace

std::tuple<float, Tensor<float>> cross_entropy(const Tensor<float> &logits,
                                               const Tensor<float> &label) {
  check_inputs(logits, label, "cross_entropy");
  const int N = detail::dim(logits, 0), C = detail::dim(logits, 1);

  Tensor<float> prob(logits.shape(), logits.device());
  float loss;

  if (logits.device() == Device::CPU) {
    loss = detail::cross_entropy_cpu(logits.data(), label.data(), prob.data(),
                                     N, C);
  } else {
    loss = detail::cross_entropy_cuda(logits.data(), label.data(), prob.data(),
                                      N, C);
  }

  return {loss, prob};
}

Tensor<float> cross_entropy_backward(const Tensor<float> &prob,
                                     const Tensor<float> &label) {
  check_inputs(prob, label, "cross_entropy_backward");
  const int N = detail::dim(prob, 0), C = detail::dim(prob, 1);

  Tensor<float> grad_logits(prob.shape(), prob.device());

  if (prob.device() == Device::CPU) {
    detail::cross_entropy_backward_cpu(prob.data(), label.data(),
                                       grad_logits.data(), N, C);
  } else {
    detail::cross_entropy_backward_cuda(prob.data(), label.data(),
                                        grad_logits.data(), N, C);
  }

  return grad_logits;
}

} // namespace mytensor
