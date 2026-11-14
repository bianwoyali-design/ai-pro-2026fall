#pragma once

#include "tensor/tensor.h"

#include <tuple>

namespace mytensor {

// Softmax + cross entropy with mean reduction (same as F.cross_entropy).
// logits: (N, C); label: (N,) class indices stored as float.
// Returns (loss, prob) where prob = softmax(logits) is kept for the backward.
std::tuple<float, Tensor<float>> cross_entropy(const Tensor<float> &logits,
                                               const Tensor<float> &label);

// d(loss)/d(logits) = (prob - onehot(label)) / N
Tensor<float> cross_entropy_backward(const Tensor<float> &prob,
                                     const Tensor<float> &label);

} // namespace mytensor
