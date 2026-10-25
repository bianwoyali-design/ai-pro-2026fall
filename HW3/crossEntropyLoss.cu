// 用法:
// nvcc -O2 crossEntropyLoss.cu -lcurand -o celoss
// ./celoss [N C]
#include "common.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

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

// 与 softMaxLayer.cu 相同, 用于由 Z 得到 P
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

__global__ void celoss_forward(const float *P, const int *label, float *loss,
                               int N, int C) {
  float v = 0.f;
  CUDA_KERNEL_LOOP(n, N) {
    v -= __logf(fmaxf(P[(size_t)n * C + label[n]], 1e-12f));
  }
  v = warp_sum(v);
  if ((threadIdx.x & 31) == 0)
    atomicAdd(loss, v / N);
}

__global__ void softmax_ce_backward(const float *P, const int *label, float *dZ,
                                    int N, int C) {
  CUDA_KERNEL_LOOP(i, N * C) {
    int n = i / C, c = i % C;
    dZ[i] = (P[i] - (c == label[n] ? 1.f : 0.f)) / N;
  }
}

// CPU reference: 与 GPU 定义一致, 由 P 计算, 并对 p 取下限 1e-12
float celoss_forward_cpu(const float *P, const int *label, int N, int C) {
  double L = 0;
  for (int n = 0; n < N; ++n)
    L -= std::log(std::max((double)P[(size_t)n * C + label[n]], 1e-12));
  return (float)(L / N);
}

void softmax_ce_backward_cpu(const float *P, const int *label, float *dZ,
                             int N, int C) {
  for (int n = 0; n < N; ++n)
    for (int i = 0; i < C; ++i) {
      size_t k = (size_t)n * C + i;
      dZ[k] = (P[k] - (i == label[n] ? 1.f : 0.f)) / N;
    }
}

// ---- 测试
// GPU 前向: Z -> softmax -> P -> loss, 返回 host 上的 loss
static float celoss_gpu(const float *Z, float *P, const int *label,
                        float *loss, int N, int C) {
  softmax_forward<<<GRID(N * 32), BLOCK>>>(Z, P, N, C);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemset(loss, 0, sizeof(float)));
  celoss_forward<<<GRID(N), BLOCK>>>(P, label, loss, N, C);
  CUDA_CHECK(cudaGetLastError());
  return d2h(loss, 1)[0];
}

// 对 device 上 Z[idx] 做中心差分, 重跑 GPU 前向, 返回数值梯度
static double numeric_grad(float *Z, int idx, float eps, float *P,
                           const int *label, float *loss, int N, int C) {
  float orig;
  CUDA_CHECK(cudaMemcpy(&orig, Z + idx, sizeof(float), cudaMemcpyDeviceToHost));
  float plus = orig + eps, minus = orig - eps;
  CUDA_CHECK(cudaMemcpy(Z + idx, &plus, sizeof(float), cudaMemcpyHostToDevice));
  double Lp = celoss_gpu(Z, P, label, loss, N, C);
  CUDA_CHECK(
      cudaMemcpy(Z + idx, &minus, sizeof(float), cudaMemcpyHostToDevice));
  double Lm = celoss_gpu(Z, P, label, loss, N, C);
  CUDA_CHECK(cudaMemcpy(Z + idx, &orig, sizeof(float), cudaMemcpyHostToDevice));
  return (Lp - Lm) / ((double)plus - minus);
}

// 在 [0, C-1] 中随机生成 label, 拷到 device, 返回 host 副本
static std::vector<int> random_labels(int *d_label, int N, int C,
                                      unsigned seed) {
  std::vector<int> h(N);
  srand(seed);
  for (int n = 0; n < N; ++n)
    h[n] = rand() % C;
  CUDA_CHECK(
      cudaMemcpy(d_label, h.data(), N * sizeof(int), cudaMemcpyHostToDevice));
  return h;
}

void test_celoss(int N, int C) {
  printf("=== Cross Entropy Loss with SoftMax (N=%d, C=%d) ===\n", N, C);
  size_t NC = (size_t)N * C;

  float *Z = dalloc(NC), *P = dalloc(NC), *dZ = dalloc(NC), *loss = dalloc(1);
  int *label;
  CUDA_CHECK(cudaMalloc(&label, N * sizeof(int)));

  init_uniform(Z, NC, -10.f, 10.f, 1);
  auto hl = random_labels(label, N, C, 2);

  // GPU
  float h_loss = celoss_gpu(Z, P, label, loss, N, C);
  softmax_ce_backward<<<GRID(N * C), BLOCK>>>(P, label, dZ, N, C);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  // CPU 参考 (输入为 GPU 算出的 P, softmax 本身已在 softMaxLayer.cu 中测试)
  auto hP = d2h(P, NC), hdZ = d2h(dZ, NC);
  std::vector<float> rdZ(NC);
  float r_loss = celoss_forward_cpu(hP.data(), hl.data(), N, C);
  softmax_ce_backward_cpu(hP.data(), hl.data(), rdZ.data(), N, C);

  // loss 用相对误差 (atomicAdd 累加顺序不固定);
  // dZ 量级约为 1/N, 误差乘以 N 后报告
  const double tol = 1e-5;
  double e_loss = std::fabs(h_loss - r_loss) / std::fabs(r_loss);
  double e_dz = max_abs_diff(hdZ, rdZ) * N;
  printf("[vs CPU] loss=%.6f (CPU %.6f) rel err=%.3e  max|diff dZ|*N=%.3e "
         " -> %s\n",
         h_loss, r_loss, e_loss, e_dz,
         (e_loss < tol && e_dz < tol) ? "PASS" : "FAIL");

  // 每行梯度之和应为 0 (sum p = 1, sum onehot = 1)
  double worst_sum = 0;
  for (int n = 0; n < N; ++n) {
    double s = 0;
    for (int i = 0; i < C; ++i)
      s += hdZ[(size_t)n * C + i];
    worst_sum = std::max(worst_sum, std::fabs(s * N));
  }
  printf("[row sum] max|sum(dZ)|*N = %.3e -> %s\n", worst_sum,
         worst_sum < tol ? "PASS" : "FAIL");

  // 数值梯度检验: 在 device 上扰动 Z, 重跑 GPU 前向 (softmax + loss).
  // loss 带 1/N, 梯度约为 1/N, N 大时差分结果会被 float 误差淹没.
  // 各行相互独立, 因此取前 Ng 行作为子 batch, 其解析梯度为
  // (p - onehot) / Ng = dZ * N / Ng.
  // 前向中 __logf 的误差为相对误差, p 很小时 |log p| 较大, 绝对误差可达
  // 1e-5 量级, 差分后会使小梯度元素的逐元素相对误差失真, 因此按范数比较:
  //   max|num - ana| / max|ana|
  const int Ng = std::min(N, 4);
  const float eps = 1e-2f;
  double max_diff = 0, max_ana = 0;
  for (int idx = 0; idx < Ng * C; ++idx) {
    double num = numeric_grad(Z, idx, eps, P, label, loss, Ng, C);
    double ana = (double)hdZ[idx] * N / Ng;
    max_diff = std::max(max_diff, std::fabs(num - ana));
    max_ana = std::max(max_ana, std::fabs(ana));
  }
  double rel = max_diff / max_ana;
  printf("[grad check] first %d rows (%d entries), max|num-ana|/max|ana| = "
         "%.3e -> %s\n",
         Ng, Ng * C, rel, rel < 1e-2 ? "PASS" : "FAIL");

  cudaFree(Z);
  cudaFree(P);
  cudaFree(dZ);
  cudaFree(loss);
  cudaFree(label);
}

// 数值稳定性: label 位置的概率下溢为 0 时, loss 应被截断为 -log(1e-12)
// 而不是 inf, 梯度也应保持有限.
//   第 0 行: z = {0, 0, 0, -100}, label = 3 -> p_3 ~ 1e-44, 截断为 1e-12
//   第 1 行: z = {1, 2, 3, 4},     label = 3 -> -log p_3 = log(1+e^-1+e^-2+e^-3)
void test_celoss_clamp() {
  printf("=== clamp test (p underflow) ===\n");
  const int N = 2, C = 4;
  std::vector<float> hZ = {0, 0, 0, -100, 1, 2, 3, 4};
  std::vector<int> hl = {3, 3};

  float *Z = dalloc(N * C), *P = dalloc(N * C), *dZ = dalloc(N * C),
        *loss = dalloc(1);
  int *label;
  CUDA_CHECK(cudaMalloc(&label, N * sizeof(int)));
  h2d(Z, hZ);
  CUDA_CHECK(
      cudaMemcpy(label, hl.data(), N * sizeof(int), cudaMemcpyHostToDevice));

  float h_loss = celoss_gpu(Z, P, label, loss, N, C);
  softmax_ce_backward<<<GRID(N * C), BLOCK>>>(P, label, dZ, N, C);
  CUDA_CHECK(cudaGetLastError());
  auto hdZ = d2h(dZ, N * C);

  double expect = (-std::log(1e-12) +
                   std::log(1 + std::exp(-1.) + std::exp(-2.) + std::exp(-3.))) /
                  N;
  double e_loss = std::fabs(h_loss - expect) / expect;
  bool finite = std::isfinite(h_loss);
  for (float g : hdZ)
    finite = finite && std::isfinite(g);
  // 第 0 行 label 位置: (p - 1) / N, p ~ 0
  double e_g = std::fabs(hdZ[3] - (-1.0 / N));
  printf("[clamp] loss=%.6f (expect %.6f) rel err=%.3e  dZ[0,3]=%.6f  "
         "finite=%s -> %s\n",
         h_loss, expect, e_loss, hdZ[3], finite ? "yes" : "no",
         (finite && e_loss < 1e-5 && e_g < 1e-6) ? "PASS" : "FAIL");

  cudaFree(Z);
  cudaFree(P);
  cudaFree(dZ);
  cudaFree(loss);
  cudaFree(label);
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

  test_celoss(N, C);
  test_celoss_clamp();
  return 0;
}
