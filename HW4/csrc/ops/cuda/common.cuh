#pragma once

#define CUDA_KERNEL_LOOP(i, n)                                                 \
  for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < (n);                 \
       i += blockDim.x * gridDim.x)

namespace mytensor::detail {

constexpr int BLOCK = 256;
inline int GRID(int n) { return (n - 1 + BLOCK) / BLOCK; }

// Device buffer of at least n ones, shared process-wide; defined in common.cu.
const float *get_ones(int n);

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}

} // namespace mytensor::detail
