#include "cuda_utils.h"
#include "ops/cuda/common.cuh"

namespace mytensor::detail {

namespace {

__global__ void fill_kernel(float *x, int n, float v) {
  CUDA_KERNEL_LOOP(i, n) x[i] = v;
}

} // namespace

const float *get_ones(int n) {
  static float *d_ones = nullptr;
  static int cap = 0;
  if (n > cap) {
    if (d_ones)
      CUDA_CHECK(cudaFree(d_ones));
    d_ones = dalloc(n);
    cap = n;
    fill_kernel<<<GRID(n), BLOCK>>>(d_ones, n, 1.f);
    CUDA_CHECK(cudaGetLastError());
  }
  return d_ones;
}

} // namespace mytensor::detail
