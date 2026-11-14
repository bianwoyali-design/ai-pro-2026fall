#include "cuda_utils.h"
#include "ops/cuda/common.cuh"
#include "ops/cuda/kernels.h"

#include <cfloat>

namespace mytensor::detail {

namespace {

constexpr int KS = 3;       // kernel size

constexpr int PAD = KS / 2; // zero padding, stride=1 时保持 H, W 不变

__global__ void im2col_kernel(const float *X, float *col, int Cin, int H,
                              int W) {
  const int HW = H * W;
  CUDA_KERNEL_LOOP(idx, Cin * KS * KS * HW) {
    int row = idx / HW, p = idx % HW;
    int c = row / (KS * KS), kh = row / KS % KS, kw = row % KS;
    int ih = p / W + kh - PAD, iw = p % W + kw - PAD;
    col[idx] = (ih >= 0 && ih < H && iw >= 0 && iw < W)
                   ? X[c * HW + ih * W + iw]
                   : 0.f;
  }
}

__global__ void col2im_kernel(const float *col, float *X, int Cin, int H,
                              int W) {
  const int HW = H * W;
  CUDA_KERNEL_LOOP(idx, Cin * HW) {
    int c = idx / HW, ih = idx / W % H, iw = idx % W;
    float s = 0.f;
    for (int kh = 0; kh < KS; ++kh)
      for (int kw = 0; kw < KS; ++kw) {
        int h = ih - kh + PAD, w = iw - kw + PAD;
        if (h < 0 || h >= H || w < 0 || w >= W)
          continue;
        s += col[(c * KS * KS + kh * KS + kw) * HW + h * W + w];
      }
    X[idx] = s;
  }
}

void conv_forward(const float *X, const float *Wt, const float *b, float *Y,
                  int N, int Cin, int Cout, int H, int W) {
  int HW = H * W, K = Cin * KS * KS;
  float *col = dalloc(K * HW);
  for (int n = 0; n < N; ++n) {
    // X_hat = im2col(X_n), (Cin, H, W) -> (K, HW)
    im2col_kernel<<<GRID(K * HW), BLOCK>>>(X + n * Cin * HW, col, Cin, H, W);
    CUDA_CHECK(cudaGetLastError());
    float *Yn = Y + n * Cout * HW;
    // Y_n = b * 1^T, (Cout, 1) x (1, HW) -> (Cout, HW)
    gemm_rowmajor(false, false, Cout, HW, 1, b, get_ones(HW), Yn);
    // Y_n += W * X_hat, (Cout, K) x (K, HW) -> (Cout, HW)
    gemm_rowmajor(false, false, Cout, HW, K, Wt, col, Yn, 1.f, 1.f);
  }
  CUDA_CHECK(cudaFree(col));
}

void conv_backward(const float *X, const float *Wt, const float *dY, float *dX,
                   float *dW, float *db, int N, int Cin, int Cout, int H,
                   int W) {
  int HW = H * W, K = Cin * KS * KS;
  float *col = dalloc(K * HW);
  for (int n = 0; n < N; ++n) {
    float beta = !n ? 0.f : 1.f; // n=0 时覆盖 dW, db, 之后累加
    // X_hat = im2col(X_n), (Cin, H, W) -> (K, HW)
    im2col_kernel<<<GRID(K * HW), BLOCK>>>(X + n * Cin * HW, col, Cin, H, W);
    CUDA_CHECK(cudaGetLastError());
    // dW += dY_n * X_hat^T, (Cout, HW) x (HW, K) -> (Cout, K), 在 N 上累加
    gemm_rowmajor(false, true, Cout, K, HW, dY + n * Cout * HW, col, dW, 1.f,
                  beta);
    float *dXn = dX + n * Cin * HW;
    // dX_hat = W^T * dY_n, (K, Cout) x (Cout, HW) -> (K, HW), 复用 col 存放
    gemm_rowmajor(true, false, K, HW, Cout, Wt, dY + n * Cout * HW, col);
    // dX_n = col2im(dX_hat), (K, HW) -> (Cin, H, W)
    col2im_kernel<<<GRID(Cin * HW), BLOCK>>>(col, dXn, Cin, H, W);
    CUDA_CHECK(cudaGetLastError());
    // db += dY_n * 1, (Cout, HW) x (HW, 1) -> (Cout, 1), 在 N 上累加
    gemm_rowmajor(false, false, Cout, 1, HW, dY + n * Cout * HW, get_ones(HW),
                  db, 1.f, beta);
  }
  CUDA_CHECK(cudaFree(col));
}

} // namespace

void conv2d_forward_cuda(const float *X, const float *Wt, const float *b,
                         float *Y, int N, int Cin, int Cout, int H, int W) {
  conv_forward(X, Wt, b, Y, N, Cin, Cout, H, W);
}

void conv2d_backward_cuda(const float *X, const float *Wt, const float *dY,
                          float *dX, float *dW, float *db, int N, int Cin,
                          int Cout, int H, int W) {
  conv_backward(X, Wt, dY, dX, dW, db, N, Cin, Cout, H, W);
}

} // namespace mytensor::detail
