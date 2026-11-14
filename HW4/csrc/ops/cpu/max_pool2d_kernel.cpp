#include "ops/cpu/kernels.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <vector>

namespace mytensor::detail {

namespace {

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

} // namespace

void max_pool2d_forward_cpu(const float *X, float *Y, float *mask, int N,
                            int C, int H, int W, int out_h, int out_w, int k,
                            int stride, int pad) {
  max_pool_forward_cpu(X, N * C * out_h * out_w, N, C, H, W, out_h, out_w, k,
                       k, stride, stride, pad, pad, Y, mask);
}

void max_pool2d_backward_cpu(const float *mask, const float *dY, float *dX,
                             int N, int C, int H, int W, int out_h, int out_w,
                             int k, int stride, int pad) {
  max_pool_backward_cpu(mask, dY, N, C, H, W, out_h, out_w, k, k, stride,
                        stride, pad, pad, dX);
}

} // namespace mytensor::detail
