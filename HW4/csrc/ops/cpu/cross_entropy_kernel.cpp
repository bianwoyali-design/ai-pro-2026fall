#include "ops/cpu/kernels.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <vector>

namespace mytensor::detail {

namespace {

// CPU reference: 与 GPU 定义一致, 由 P 计算, 并对 p 取下限 1e-12
float celoss_forward_cpu(const float *P, const float *label, int N, int C) {
  double L = 0;
  for (int n = 0; n < N; ++n)
    L -= std::log(std::max((double)P[(size_t)n * C + static_cast<int>(label[n])], 1e-12));
  return (float)(L / N);
}

void softmax_ce_backward_cpu(const float *P, const float *label, float *dZ,
                             int N, int C) {
  for (int n = 0; n < N; ++n)
    for (int i = 0; i < C; ++i) {
      size_t k = (size_t)n * C + i;
      dZ[k] = (P[k] - (i == static_cast<int>(label[n]) ? 1.f : 0.f)) / N;
    }
}

} // namespace

float cross_entropy_cpu(const float *Z, const float *label, float *P, int N,
                        int C) {
  softmax_cpu(Z, P, N, C);
  return celoss_forward_cpu(P, label, N, C);
}

void cross_entropy_backward_cpu(const float *P, const float *label, float *dZ,
                                int N, int C) {
  softmax_ce_backward_cpu(P, label, dZ, N, C);
}

} // namespace mytensor::detail
