#pragma once

#include <cstddef>

namespace mytensor::detail {

template <typename T> void relu_cuda(const T *x, T *y, size_t n);
template <typename T>
void relu_backward_cuda(const T *x, const T *grad_output, T *grad_input,
                        size_t n);

template <typename T> void sigmoid_cuda(const T *x, T *y, size_t n);
template <typename T>
void sigmoid_backward_cuda(const T *y, const T *grad_output, T *grad_input,
                           size_t n);

void softmax_cuda(const float *X, float *Y, int N, int C);

// Z: logits (N, C); label: (N,) 类别下标 (以 float 存); P: 输出 softmax(Z).
// 返回 mean loss.
float cross_entropy_cuda(const float *Z, const float *label, float *P, int N,
                         int C);
void cross_entropy_backward_cuda(const float *P, const float *label, float *dZ,
                                 int N, int C);

// X: (N, Cin), W: (Cout, Cin) as in F.linear, b: (Cout), Y: (N, Cout)
void linear_forward_cuda(const float *X, const float *W, const float *b,
                         float *Y, int N, int Cin, int Cout);
void linear_backward_cuda(const float *X, const float *W, const float *dY,
                          float *dX, float *dW, float *db, int N, int Cin,
                          int Cout);

// X: (N, C, H, W), Y/mask: (N, C, out_h, out_w); 正方形窗口.
// mask 记录每个输出在其 (n, c) 平面内的 argmax 下标 (以 float 存).
void max_pool2d_forward_cuda(const float *X, float *Y, float *mask, int N,
                             int C, int H, int W, int out_h, int out_w, int k,
                             int stride, int pad);
void max_pool2d_backward_cuda(const float *mask, const float *dY, float *dX,
                              int N, int C, int H, int W, int out_h, int out_w,
                              int k, int stride, int pad);

// 3x3 卷积, stride 1, zero padding 1 (输出与输入同为 H x W).
// X: (N, Cin, H, W), Wt: (Cout, Cin, 3, 3), b: (Cout), Y: (N, Cout, H, W)
void conv2d_forward_cuda(const float *X, const float *Wt, const float *b,
                         float *Y, int N, int Cin, int Cout, int H, int W);
void conv2d_backward_cuda(const float *X, const float *Wt, const float *dY,
                          float *dX, float *dW, float *db, int N, int Cin,
                          int Cout, int H, int W);
} // namespace mytensor::detail
