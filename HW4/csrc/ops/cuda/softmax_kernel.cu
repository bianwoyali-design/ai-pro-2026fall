#include "cuda_utils.h"
#include "ops/cuda/common.cuh"
#include "ops/cuda/kernels.h"

#include <cfloat>

namespace mytensor::detail {

namespace {

__global__ void softmax_forward(const float *X, float *Y, int N, int C) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (warp_id >= N)
    return;

  const float *x = X + (size_t)warp_id * C;
  float *y = Y + (size_t)warp_id * C;

  float m = -FLT_MAX;
  for (int i = lane; i < C; i += 32)
    m = fmaxf(m, x[i]);
  m = warp_max(m);

  float s = 0.f;
  for (int i = lane; i < C; i += 32) {
    float e = __expf(x[i] - m);
    y[i] = e;
    s += e;
  }
  s = warp_sum(s);

  float inv = 1.f / s;
  for (int i = lane; i < C; i += 32)
    y[i] *= inv;
}

} // namespace

void softmax_cuda(const float *X, float *Y, int N, int C) {
  // 每行一个 warp
  softmax_forward<<<GRID(N * 32), BLOCK>>>(X, Y, N, C);
  CUDA_CHECK(cudaGetLastError());
}

} // namespace mytensor::detail
