#pragma once
#include <cuda_fp16.h>
typedef __half nv_bfloat16; typedef __half __nv_bfloat16;
typedef __half2 nv_bfloat162; typedef __half2 __nv_bfloat162;
__host__ __device__ __forceinline__ __half __float2bfloat16(float x) { return __float2half(x); }
__host__ __device__ __forceinline__ float __bfloat162float(__half x) { return __half2float(x); }
__host__ __device__ __forceinline__ __half2 __float22bfloat162_rn(float2 x) { return __float22half2_rn(x); }
__host__ __device__ __forceinline__ float2 __bfloat1622float2(__half2 x) { return __half22float2(x); }
