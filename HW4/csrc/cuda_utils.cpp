#include "cuda_utils.h"

namespace mytensor::detail {

cublasHandle_t get_cublas() {
  // Thread-safe one-time init (C++11 magic statics). Never destroyed: calling
  // cublasDestroy from a static destructor can run after the CUDA runtime has
  // already shut down at process exit.
  static cublasHandle_t handle = [] {
    cublasHandle_t h;
    CUBLAS_CHECK(cublasCreate(&h));
    return h;
  }();
  return handle;
}

void gemm_rowmajor(bool transA, bool transB, int m, int n, int k,
                   const float *A, const float *B, float *C, float alpha,
                   float beta) {
  int lda = transA ? m : k;
  int ldb = transB ? k : n;
  CUBLAS_CHECK(cublasSgemm(get_cublas(), transB ? CUBLAS_OP_T : CUBLAS_OP_N,
                           transA ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, &alpha,
                           B, ldb, A, lda, &beta, C, n));
}

} // namespace mytensor::detail
