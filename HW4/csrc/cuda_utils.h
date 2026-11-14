#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace mytensor::detail {

inline void cuda_check(cudaError_t error, const char *call, const char *file,
                       int line) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                             ": CUDA error at " + call + ": " +
                             cudaGetErrorString(error));
  }
}

inline void cuda_check_noexcept(cudaError_t error, const char *call,
                                const char *file, int line) noexcept {
  if (error != cudaSuccess) {
    std::fprintf(stderr, "%s:%d CUDA error at %s: %s\n", file, line, call,
                 cudaGetErrorString(error));
  }
}

inline void cublas_check(cublasStatus_t status, const char *call,
                         const char *file, int line) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                             ": cuBLAS error at " + call + ": " +
                             cublasGetStatusString(status));
  }
}

// Process-wide cuBLAS handle, created lazily on first use.
cublasHandle_t get_cublas();

// 行主序 GEMM 封装
//
// 计算行主序:  C(m x n) = alpha * op(A) * op(B) + beta * C
//
//   op(A) 为 m x k, op(B) 为 k x n
//
//   transA=false: A 在内存中是 m x k;  transA=true: A 在内存中是 k x m
//
//   transB=false: B 在内存中是 k x n;  transB=true: B 在内存中是 n x k
//
// 原理: cuBLAS 列主序下, 行主序矩阵 M 相当于 M^T。
//
//   C = op(A) op(B)  <=>  C^T = op(B)^T op(A)^T
//
// 所以把 B、A 的顺序对调, 并把 m、n 对调即可。
void gemm_rowmajor(bool transA, bool transB, int m, int n, int k,
                   const float *A, const float *B, float *C, float alpha = 1.f,
                   float beta = 0.f);

} // namespace mytensor::detail

#define CUDA_CHECK(call)                                                       \
  ::mytensor::detail::cuda_check((call), #call, __FILE__, __LINE__)

#define CUDA_CHECK_KERNEL()                                                    \
  do {                                                                         \
    CUDA_CHECK(cudaGetLastError());                                            \
    CUDA_CHECK(cudaDeviceSynchronize());                                       \
  } while (0)

#define CUDA_CHECK_NOEXCEPT(call)                                              \
  ::mytensor::detail::cuda_check_noexcept((call), #call, __FILE__, __LINE__)

#define CUBLAS_CHECK(call)                                                     \
  ::mytensor::detail::cublas_check((call), #call, __FILE__, __LINE__)

namespace mytensor::detail {

inline float *dalloc(size_t n) {
  float *p;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(float)));
  return p;
}

} // namespace mytensor::detail
