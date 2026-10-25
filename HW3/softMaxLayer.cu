// 用法:
// nvcc -O2 softMaxLayer.cu -lcurand -o softmax
// ./softmax [N C]
#include "common.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>

// CPU reference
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

// GPU implementation
__inline__ __device__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  return v;
}

__inline__ __device__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}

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

void test_softmax(int N, int C) {
  printf("=== SoftMax layer (N=%d, C=%d) ===\n", N, C);

  float *X = dalloc(N * C), *Y = dalloc(N * C);

  init_uniform(X, N * C, -10.f, 10.f, 1);
  CUDA_CHECK(cudaDeviceSynchronize());

  // GPU
  softmax_forward<<<GRID(N * 32), BLOCK>>>(X, Y, N, C);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  // CPU reference
  auto hX = d2h(X, N * C);
  std::vector<float> rY((size_t)N * C);
  softmax_forward_cpu(hX.data(), rY.data(), N, C);

  const double tol = 1e-5;
  auto hY = d2h(Y, (size_t)N * C);
  double e_y = max_abs_diff(hY, rY);
  printf("[vs CPU] max|diff|: Y=%.3e  -> %s\n", e_y,
         (e_y < tol) ? "PASS" : "FAIL");

  double worst_sum = 0;
  for (int r = 0; r < N; ++r) {
    double s = 0;
    for (int i = 0; i < C; ++i)
      s += hY[(size_t)r * C + i];
    worst_sum = std::max(worst_sum, std::fabs(s - 1.0));
  }
  printf("[row sum] max|sum-1| = %.3e -> %s\n", worst_sum,
         worst_sum < 1e-5 ? "PASS" : "FAIL");

  cudaFree(X);
  cudaFree(Y);
}

int main(int argc, char *argv[]) {
  int N = 1024, C = 10;
  if (argc == 3) {
    N = atoi(argv[1]);
    C = atoi(argv[2]);
  } else if (argc != 1) {
    fprintf(stderr, "usage: %s [N C]\n", argv[0]);
    return 1;
  }
  if (N <= 0 || C <= 0) {
    fprintf(stderr, "N, C must be positive\n");
    return 1;
  }

  test_softmax(N, C);
  return 0;
}