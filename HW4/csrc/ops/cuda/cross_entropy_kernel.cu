#include "cuda_utils.h"
#include "ops/cuda/common.cuh"
#include "ops/cuda/kernels.h"

#include <cfloat>

namespace mytensor::detail {

namespace {

__global__ void celoss_forward(const float *P, const float *label, float *loss,
                               int N, int C) {
  float v = 0.f;
  CUDA_KERNEL_LOOP(n, N) {
    v -= __logf(fmaxf(P[(size_t)n * C + static_cast<int>(label[n])], 1e-12f));
  }
  v = warp_sum(v);
  if ((threadIdx.x & 31) == 0)
    atomicAdd(loss, v / N);
}

__global__ void softmax_ce_backward(const float *P, const float *label, float *dZ,
                                    int N, int C) {
  CUDA_KERNEL_LOOP(i, N * C) {
    int n = i / C, c = i % C;
    dZ[i] = (P[i] - (c == static_cast<int>(label[n]) ? 1.f : 0.f)) / N;
  }
}

} // namespace

float cross_entropy_cuda(const float *Z, const float *label, float *P, int N,
                         int C) {
  softmax_cuda(Z, P, N, C);
  float *loss = dalloc(1);
  CUDA_CHECK(cudaMemset(loss, 0, sizeof(float)));
  celoss_forward<<<GRID(N), BLOCK>>>(P, label, loss, N, C);
  CUDA_CHECK(cudaGetLastError());
  float h_loss;
  CUDA_CHECK(
      cudaMemcpy(&h_loss, loss, sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(loss));
  return h_loss;
}

void cross_entropy_backward_cuda(const float *P, const float *label,
                                 float *dZ, int N, int C) {
  softmax_ce_backward<<<GRID(N * C), BLOCK>>>(P, label, dZ, N, C);
  CUDA_CHECK(cudaGetLastError());
}

} // namespace mytensor::detail
