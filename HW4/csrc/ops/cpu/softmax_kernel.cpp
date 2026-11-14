#include "ops/cpu/kernels.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <vector>

namespace mytensor::detail {

namespace {

void softmax_forward_cpu(const float *X, float *Y, int N, int C) {
  for (int row = 0; row < N; ++row) {
    const float *x = X + (size_t)row * C;
    float *y = Y + (size_t)row * C;

    float m = *std::max_element(x, x + C);

    float s = 0.f;
    for (int i = 0; i < C; ++i) {
      float e = std::exp(x[i] - m);
      y[i] = e;
      s += e;
    }

    float inv = 1.f / s;
    for (int i = 0; i < C; ++i)
      y[i] *= inv;
  }
}

} // namespace

void softmax_cpu(const float *X, float *Y, int N, int C) {
  softmax_forward_cpu(X, Y, N, C);
}

} // namespace mytensor::detail
