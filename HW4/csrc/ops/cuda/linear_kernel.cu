#include "cuda_utils.h"
#include "ops/cuda/common.cuh"
#include "ops/cuda/kernels.h"

#include <cfloat>

namespace mytensor::detail {

namespace {

// W 为 (Cout, Cin), 与 F.linear 相同
void fc_forward(const float *X, const float *W, const float *b, float *Y, int N,
                int Cin, int Cout) {
  // Y = 1 * b^T, (N, 1) x (1, Cout) -> (N, Cout)
  gemm_rowmajor(false, false, N, Cout, 1, get_ones(N), b, Y);
  // Y += X * W^T, (N, Cin) x (Cin, Cout) -> (N, Cout)
  gemm_rowmajor(false, true, N, Cout, Cin, X, W, Y, 1.f, 1.f);
}

void fc_backward(const float *X, const float *W, const float *dY, float *dX,
                 float *dW, float *db, int N, int Cin, int Cout) {
  // dW = dY^T * X, (Cout, N) x (N, Cin) -> (Cout, Cin)
  gemm_rowmajor(true, false, Cout, Cin, N, dY, X, dW);
  // dX = dY * W, (N, Cout) x (Cout, Cin) -> (N, Cin)
  gemm_rowmajor(false, false, N, Cin, Cout, dY, W, dX);
  // db = 1^T * dY, (1, N) x (N, Cout) -> (1, Cout)
  gemm_rowmajor(false, false, 1, Cout, N, get_ones(N), dY, db);
}

} // namespace

void linear_forward_cuda(const float *X, const float *W, const float *b,
                         float *Y, int N, int Cin, int Cout) {
  fc_forward(X, W, b, Y, N, Cin, Cout);
}

void linear_backward_cuda(const float *X, const float *W, const float *dY,
                          float *dX, float *dW, float *db, int N, int Cin,
                          int Cout) {
  fc_backward(X, W, dY, dX, dW, db, N, Cin, Cout);
}

} // namespace mytensor::detail
