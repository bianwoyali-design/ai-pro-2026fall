#include "cuda_utils.h"
#include "ops/cuda/common.cuh"
#include "ops/cuda/kernels.h"

#include <cfloat>

namespace mytensor::detail {

namespace {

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

} // namespace

void max_pool2d_forward_cuda(const float *X, float *Y, float *mask, int N,
                             int C, int H, int W, int out_h, int out_w, int k,
                             int stride, int pad) {
  const int n = N * C * out_h * out_w;
  max_pool_forward<<<GRID(n), BLOCK>>>(X, n, N, C, H, W, out_h, out_w, k, k,
                                       stride, stride, pad, pad, Y, mask);
  CUDA_CHECK(cudaGetLastError());
}

void max_pool2d_backward_cuda(const float *mask, const float *dY, float *dX,
                              int N, int C, int H, int W, int out_h, int out_w,
                              int k, int stride, int pad) {
  const int n = N * C * H * W;
  max_pool_backward<<<GRID(n), BLOCK>>>(mask, dY, n, N, C, H, W, out_h, out_w,
                                        k, k, stride, stride, pad, pad, dX);
  CUDA_CHECK(cudaGetLastError());
}

} // namespace mytensor::detail
