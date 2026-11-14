#include "ops/cpu/kernels.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <vector>

namespace mytensor::detail {

namespace {

constexpr int KS = 3;       // kernel size

constexpr int PAD = KS / 2; // zero padding, stride=1 时保持 H, W 不变

// CPU reference: 按定义直接卷积, 不经过 im2col, 与 GPU 实现相互独立
// Y[n][o][h][w] = b[o] + sum_{c,kh,kw} X[n][c][h+kh-PAD][w+kw-PAD] *
// W[o][c][kh][kw]
void conv_forward_cpu(const float *X, const float *Wt, const float *b, float *Y,
                      int N, int Cin, int Cout, int H, int W) {
  for (int n = 0; n < N; ++n)
    for (int o = 0; o < Cout; ++o)
      for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w) {
          double s = b[o];
          for (int c = 0; c < Cin; ++c)
            for (int kh = 0; kh < KS; ++kh)
              for (int kw = 0; kw < KS; ++kw) {
                int ih = h + kh - PAD, iw = w + kw - PAD;
                if (ih < 0 || ih >= H || iw < 0 || iw >= W)
                  continue;
                s += (double)X[((n * Cin + c) * H + ih) * W + iw] *
                     Wt[((o * Cin + c) * KS + kh) * KS + kw];
              }
          Y[((n * Cout + o) * H + h) * W + w] = (float)s;
        }
}

// 与前向相同的循环: 前向每做一次 Y += X * W, 反向就对应
// dW += dY * X, dX += dY * W, db += dY
void conv_backward_cpu(const float *X, const float *Wt, const float *dY,
                       float *dX, float *dW, float *db, int N, int Cin,
                       int Cout, int H, int W) {
  std::vector<double> gx((size_t)N * Cin * H * W, 0.0);
  std::vector<double> gw((size_t)Cout * Cin * KS * KS, 0.0);
  std::vector<double> gb(Cout, 0.0);
  for (int n = 0; n < N; ++n)
    for (int o = 0; o < Cout; ++o)
      for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w) {
          double g = dY[((n * Cout + o) * H + h) * W + w];
          gb[o] += g;
          for (int c = 0; c < Cin; ++c)
            for (int kh = 0; kh < KS; ++kh)
              for (int kw = 0; kw < KS; ++kw) {
                int ih = h + kh - PAD, iw = w + kw - PAD;
                if (ih < 0 || ih >= H || iw < 0 || iw >= W)
                  continue;
                int xi = ((n * Cin + c) * H + ih) * W + iw;
                int wi = ((o * Cin + c) * KS + kh) * KS + kw;
                gw[wi] += g * X[xi];
                gx[xi] += g * Wt[wi];
              }
        }
  for (size_t i = 0; i < gx.size(); ++i)
    dX[i] = (float)gx[i];
  for (size_t i = 0; i < gw.size(); ++i)
    dW[i] = (float)gw[i];
  for (int o = 0; o < Cout; ++o)
    db[o] = (float)gb[o];
}

} // namespace

void conv2d_forward_cpu(const float *X, const float *Wt, const float *b,
                        float *Y, int N, int Cin, int Cout, int H, int W) {
  conv_forward_cpu(X, Wt, b, Y, N, Cin, Cout, H, W);
}

void conv2d_backward_cpu(const float *X, const float *Wt, const float *dY,
                         float *dX, float *dW, float *db, int N, int Cin,
                         int Cout, int H, int W) {
  conv_backward_cpu(X, Wt, dY, dX, dW, db, N, Cin, Cout, H, W);
}

} // namespace mytensor::detail
