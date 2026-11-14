#include "ops/cpu/kernels.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <vector>

namespace mytensor::detail {

namespace {

// W 为 (Cout, Cin), 与 F.linear 相同: Y = X * W^T + b
void fc_forward_cpu(const float *X, const float *W, const float *b, float *Y,
                    int N, int Cin, int Cout) {
  for (int n = 0; n < N; ++n)
    for (int j = 0; j < Cout; ++j) {
      double s = b[j];
      for (int i = 0; i < Cin; ++i)
        s += X[n * Cin + i] * W[j * Cin + i];
      Y[n * Cout + j] = (float)s;
    }
}

void fc_backward_cpu(const float *X, const float *W, const float *dY, float *dX,
                     float *dW, float *db, int N, int Cin, int Cout) {
  // dW = op(dY^T) * op(X), (Cout, Cin)
  for (int j = 0; j < Cout; ++j)
    for (int i = 0; i < Cin; ++i) {
      double s = 0;
      for (int n = 0; n < N; ++n)
        s += dY[n * Cout + j] * X[n * Cin + i];
      dW[j * Cin + i] = (float)s;
    }

  // dX = op(dY) * op(W), (N, Cin)
  for (int n = 0; n < N; ++n)
    for (int i = 0; i < Cin; ++i) {
      double s = 0;
      for (int j = 0; j < Cout; ++j)
        s += dY[n * Cout + j] * W[j * Cin + i];
      dX[n * Cin + i] = (float)s;
    }

  // db = op(dY^T) * 1, (Cout, 1)
  for (int j = 0; j < Cout; ++j) {
    double s = 0;
    for (int n = 0; n < N; ++n)
      s += dY[n * Cout + j];
    db[j] = (float)s;
  }
}

} // namespace

void linear_forward_cpu(const float *X, const float *W, const float *b,
                        float *Y, int N, int Cin, int Cout) {
  fc_forward_cpu(X, W, b, Y, N, Cin, Cout);
}

void linear_backward_cpu(const float *X, const float *W, const float *dY,
                         float *dX, float *dW, float *db, int N, int Cin,
                         int Cout) {
  fc_backward_cpu(X, W, dY, dX, dW, db, N, Cin, Cout);
}

} // namespace mytensor::detail
