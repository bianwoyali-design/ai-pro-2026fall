// 用法:
// nvcc -O2 maxPoolingLayer.cu -lcurand -o maxpool
// ./maxpool [N C H W]
#include "common.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>

// CPU reference
// Y[n][c][h][w] = max(in[n][c][hstart~hend][wstart~wend])
void max_pool_forward_cpu(const float *in_data, int nthreads, int num,
                          int channels, int in_h, int in_w, int out_h,
                          int out_w, int kernel_h, int kernel_w, int stride_h,
                          int stride_w, int pad_h, int pad_w, float *out_data,
                          float *out_mask) {
  for (int n = 0; n < num; ++n)
    for (int c = 0; c < channels; ++c) {
      const float *in = in_data + (n * channels + c) * in_h * in_w;
      float *out = out_data + (n * channels + c) * out_h * out_w;
      float *mask = out_mask + (n * channels + c) * out_h * out_w;

      for (int ph = 0; ph < out_h; ++ph)
        for (int pw = 0; pw < out_w; ++pw) {
          int hstart = ph * stride_h - pad_h;
          int wstart = pw * stride_w - pad_w;
          int hend = std::min(hstart + kernel_h, in_h);
          int wend = std::min(wstart + kernel_w, in_w);
          hstart = std::max(hstart, 0);
          wstart = std::max(wstart, 0);

          float m = -FLT_MAX;
          int arg = -1;
          for (int h = hstart; h < hend; ++h)
            for (int w = wstart; w < wend; ++w) {
              int idx = h * in_w + w;
              if (in[idx] > m) {
                m = in[idx];
                arg = idx;
              }
            }
          int out_idx = ph * out_w + pw;
          out[out_idx] = m;
          mask[out_idx] = (float)arg;
        }
    }
}

void max_pool_backward_cpu(const float *out_mask, const float *dY, int num,
                           int channels, int in_h, int in_w, int out_h,
                           int out_w, int kernel_h, int kernel_w, int stride_h,
                           int stride_w, int pad_h, int pad_w, float *dX) {
  int in_size = num * channels * in_h * in_w;
  for (int i = 0; i < in_size; ++i)
    dX[i] = 0.f;

  for (int n = 0; n < num; ++n)
    for (int c = 0; c < channels; ++c) {
      const float *mask = out_mask + (n * channels + c) * out_h * out_w;
      const float *dy = dY + (n * channels + c) * out_h * out_w;
      float *dx = dX + (n * channels + c) * in_h * in_w;

      for (int ph = 0; ph < out_h; ++ph)
        for (int pw = 0; pw < out_w; ++pw) {
          int out_idx = ph * out_w + pw;
          int arg = static_cast<int>(mask[out_idx]);
          if (arg >= 0) {
            dx[arg] += dy[out_idx];
          }
        }
    }
}

// GPU implementation
__global__ void max_pool_forward(const float *in_data, int nthreads, int num,
                                 int channels, int in_h, int in_w, int out_h,
                                 int out_w, int kernel_h, int kernel_w,
                                 int stride_h, int stride_w, int pad_h,
                                 int pad_w, float *out_data, float *out_mask) {
  CUDA_KERNEL_LOOP(index, nthreads) {
    int n = index / out_w / out_h / channels;
    int c = (index / out_w / out_h) % channels;
    int ph = (index / out_w) % out_h;
    int pw = index % out_w;

    int hstart = ph * stride_h - pad_h, wstart = pw * stride_w - pad_w;
    int hend = min(hstart + kernel_h, in_h),
        wend = min(wstart + kernel_w, in_w);
    hstart = max(hstart, 0);
    wstart = max(wstart, 0);

    const float *in = in_data + (n * channels + c) * in_h * in_w;
    float m = -FLT_MAX;
    int arg = -1;
    for (int h = hstart; h < hend; ++h)
      for (int w = wstart; w < wend; ++w) {
        int idx = h * in_w + w;
        if (in[idx] > m) {
          m = in[idx];
          arg = idx;
        }
      }
    out_data[index] = m;
    out_mask[index] = (float)arg;
  }
}

__global__ void max_pool_backward(const float *out_mask, const float *dY,
                                  int nthreads, int num, int channels, int in_h,
                                  int in_w, int out_h, int out_w, int kernel_h,
                                  int kernel_w, int stride_h, int stride_w,
                                  int pad_h, int pad_w, float *dX) {
  CUDA_KERNEL_LOOP(index, nthreads) {
    int n = index / in_w / in_h / channels;
    int c = (index / in_w / in_h) % channels;
    int h = (index / in_w) % in_h;
    int w = index % in_w;

    int phstart =
            (h + pad_h < kernel_h ? 0 : (h + pad_h - kernel_h) / stride_h),
        pwstart =
            (w + pad_w < kernel_w ? 0 : (w + pad_w - kernel_w) / stride_w);
    int phend = min((h + pad_h) / stride_h + 1, out_h),
        pwend = min((w + pad_w) / stride_w + 1, out_w);

    int off = (n * channels + c) * out_h * out_w;
    int self = h * in_w + w;
    float g = 0.f;
    for (int ph = phstart; ph < phend; ++ph)
      for (int pw = pwstart; pw < pwend; ++pw)
        if ((int)out_mask[off + ph * out_w + pw] == self)
          g += dY[off + ph * out_w + pw];
    dX[index] = g;
  }
}

// ---- 测试
// 标量 loss: L = sum(Y .* R), 于是 dL/dY = R
static double mp_loss(const float *X, float *Y, float *out_mask,
                      const std::vector<float> &R, int N, int C, int H, int W) {
  int nthreads = N * C * (H / 2) * (W / 2);
  max_pool_forward<<<GRID(nthreads), BLOCK>>>(
      X, nthreads, N, C, H, W, H / 2, W / 2, 2, 2, 2, 2, 0, 0, Y, out_mask);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> y = d2h(Y, (size_t)nthreads);
  double L = 0;
  for (int i = 0; i < y.size(); ++i)
    L += (double)y[i] * R[i];
  return L;
}

// 对 device 上输入 X[idx] 做中心差分, 返回数值梯度 dL/dX[idx]
// (max pool 没有权重, 只对输入求梯度; eps 要小于窗口内最大值与次大值的差,
//  否则扰动会改变 argmax, 数值梯度会失真)
static double numeric_grad(float *X, int idx, double eps, float *Y,
                           float *out_mask, const std::vector<float> &R, int N,
                           int C, int H, int W) {
  float orig;
  CUDA_CHECK(cudaMemcpy(&orig, X + idx, sizeof(float), cudaMemcpyDeviceToHost));
  float plus = orig + (float)eps, minus = orig - (float)eps;
  CUDA_CHECK(cudaMemcpy(X + idx, &plus, sizeof(float), cudaMemcpyHostToDevice));
  double Lp = mp_loss(X, Y, out_mask, R, N, C, H, W);
  CUDA_CHECK(
      cudaMemcpy(X + idx, &minus, sizeof(float), cudaMemcpyHostToDevice));
  double Lm = mp_loss(X, Y, out_mask, R, N, C, H, W);
  CUDA_CHECK(cudaMemcpy(X + idx, &orig, sizeof(float), cudaMemcpyHostToDevice));
  return (Lp - Lm) / (2 * eps);
}

void test_maxpool(int N, int C, int H, int W) {
  const int out_h = H / 2, out_w = W / 2;
  const int in_size = N * C * H * W;
  const int out_size = N * C * out_h * out_w;
  printf("=== MaxPool layer (N=%d, C=%d, H=%d, W=%d) ===\n", N, C, H, W);

  float *X = dalloc(in_size);
  float *Y = dalloc(out_size), *dY = dalloc(out_size),
        *out_mask = dalloc(out_size);
  float *dX = dalloc(in_size);

  // X: 打乱的等间距数据, 保证窗口内任意两数相差 >= 0.01 > eps
  std::vector<float> hX_init(in_size);
  {
    std::vector<int> perm(in_size);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(1);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int i = 0; i < in_size; ++i)
      hX_init[i] = (perm[i] - in_size / 2) * 0.01f;
  }
  CUDA_CHECK(cudaMemcpy(X, hX_init.data(), in_size * sizeof(float),
                        cudaMemcpyHostToDevice));
  init_uniform(dY, out_size, -1.f, 1.f, 2);
  CUDA_CHECK(cudaDeviceSynchronize());

  // GPU
  max_pool_forward<<<GRID(out_size), BLOCK>>>(
      X, out_size, N, C, H, W, out_h, out_w, 2, 2, 2, 2, 0, 0, Y, out_mask);
  max_pool_backward<<<GRID(in_size), BLOCK>>>(
      out_mask, dY, in_size, N, C, H, W, out_h, out_w, 2, 2, 2, 2, 0, 0, dX);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  // CPU 参考
  auto hX = d2h(X, (size_t)in_size);
  auto hdY = d2h(dY, (size_t)out_size);
  std::vector<float> rY(out_size), rmask(out_size), rdX(in_size);
  max_pool_forward_cpu(hX.data(), out_size, N, C, H, W, out_h, out_w, 2, 2, 2,
                       2, 0, 0, rY.data(), rmask.data());
  max_pool_backward_cpu(rmask.data(), hdY.data(), N, C, H, W, out_h, out_w, 2,
                        2, 2, 2, 0, 0, rdX.data());

  const double tol = 1e-5;
  auto hY = d2h(Y, (size_t)out_size);
  auto hmask = d2h(out_mask, (size_t)out_size);
  auto hdX = d2h(dX, (size_t)in_size);
  double e_y = max_abs_diff(hY, rY);
  double e_m = max_abs_diff(hmask, rmask);
  double e_dx = max_abs_diff(hdX, rdX);
  printf("[vs CPU] max|diff|: Y=%.3e  mask=%.3e  dX=%.3e  -> %s\n", e_y, e_m,
         e_dx, (e_y < tol && e_m < tol && e_dx < tol) ? "PASS" : "FAIL");

  // 数值梯度检验: 以 R = dY 作为 dL/dY, 抽查若干输入元素
  // 注意: 必须在上面的对比之后做, numeric_grad 会覆盖 Y / out_mask
  const double eps = 1e-3;
  double worst = 0;
  const int samples = in_size < 32 ? in_size : 32;
  for (int t = 0; t < samples; ++t) {
    int idx =
        (samples == in_size) ? t : (int)((long long)(t + 1) * 7919 % in_size);
    double num = numeric_grad(X, idx, eps, Y, out_mask, hdY, N, C, H, W);
    double ana = hdX[idx];
    double err = fabs(num - ana) / fmax(1.0, fabs(ana));
    worst = fmax(worst, err);
    printf("  grad-check dX[%4d]: numeric=% .5f analytic=% .5f err=%.2e\n", idx,
           num, ana, err);
  }
  printf("[grad check] worst err = %.3e -> %s\n", worst,
         worst < 1e-2 ? "PASS" : "FAIL");

  cudaFree(X);
  cudaFree(Y);
  cudaFree(dY);
  cudaFree(out_mask);
  cudaFree(dX);
}

int main(int argc, char *argv[]) {
  // 要求 H, W 为偶数 (kernel=2, stride=2, pad=0)
  int N = 53, C = 10, H = 8, W = 8;
  if (argc == 5) {
    N = atoi(argv[1]);
    C = atoi(argv[2]);
    H = atoi(argv[3]);
    W = atoi(argv[4]);
  } else if (argc != 1) {
    fprintf(stderr, "usage: %s [N C H W]\n", argv[0]);
    return 1;
  }
  if (N <= 0 || C <= 0 || H <= 0 || W <= 0) {
    fprintf(stderr, "N, C, H, W must be positive\n");
    return 1;
  }
  if (H % 2 || W % 2) {
    fprintf(stderr, "H & W must be even\n");
    return 1;
  }

  test_maxpool(N, C, H, W);
  return 0;
}