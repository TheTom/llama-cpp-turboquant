#pragma once
#include "common.cuh"

#define CUDA_DEQUANTIZE_BLOCK_SIZE 256

template<typename T>
using to_t_cuda_t = void (*)(const void * x, T * y, int64_t k, cudaStream_t stream);

typedef to_t_cuda_t<float> to_fp32_cuda_t;
typedef to_t_cuda_t<half> to_fp16_cuda_t;
typedef to_t_cuda_t<nv_bfloat16> to_bf16_cuda_t;

to_fp16_cuda_t ggml_get_to_fp16_cuda(ggml_type type);

to_bf16_cuda_t ggml_get_to_bf16_cuda(ggml_type type);

to_fp32_cuda_t ggml_get_to_fp32_cuda(ggml_type type);

// TODO more general support for non-contiguous inputs

template<typename T>
using to_t_nc_cuda_t = void (*)(const void * x, T * y,
    int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
    int64_t s01, int64_t s02, int64_t s03, cudaStream_t stream);

typedef to_t_nc_cuda_t<float> to_fp32_nc_cuda_t;
typedef to_t_nc_cuda_t<half> to_fp16_nc_cuda_t;
typedef to_t_nc_cuda_t<nv_bfloat16> to_bf16_nc_cuda_t;

to_fp32_nc_cuda_t ggml_get_to_fp32_nc_cuda(ggml_type type);
to_fp16_nc_cuda_t ggml_get_to_fp16_nc_cuda(ggml_type type);
to_bf16_nc_cuda_t ggml_get_to_bf16_nc_cuda(ggml_type type);

template<typename dst_t, typename src_t>
struct ggml_cuda_cast_impl {
    __host__ __device__ static dst_t cast(src_t x) {
        return dst_t(float(x));
    }
};

template<typename T>
struct ggml_cuda_cast_impl<T, T> {
    __host__ __device__ static T cast(T x) {
        return x;
    }
};

template<>
struct ggml_cuda_cast_impl<half, float> {
    __host__ __device__ static half cast(float x) {
        return __float2half(x);
    }
};

template<>
struct ggml_cuda_cast_impl<float, half> {
    __host__ __device__ static float cast(half x) {
        return __half2float(x);
    }
};

template<>
struct ggml_cuda_cast_impl<half2, float2> {
    __host__ __device__ static half2 cast(float2 x) {
        return __float22half2_rn(x);
    }
};

template<>
struct ggml_cuda_cast_impl<float2, half2> {
    __host__ __device__ static float2 cast(half2 x) {
        return __half22float2(x);
    }
};

#if CUDART_VERSION >= 11000
template<>
struct ggml_cuda_cast_impl<nv_bfloat16, float> {
    __host__ __device__ static nv_bfloat16 cast(float x) {
        return __float2bfloat16(x);
    }
};

template<>
struct ggml_cuda_cast_impl<float, nv_bfloat16> {
    __host__ __device__ static float cast(nv_bfloat16 x) {
        return __bfloat162float(x);
    }
};

template<>
struct ggml_cuda_cast_impl<float2, nv_bfloat162> {
    __host__ __device__ static float2 cast(nv_bfloat162 x) {
#if __CUDA_ARCH__ >= 800
        return __bfloat1622float2(x);
#else
        return make_float2(__bfloat162float(x.x), __bfloat162float(x.y));
#endif
    }
};

template<>
struct ggml_cuda_cast_impl<nv_bfloat162, float2> {
    __host__ __device__ static nv_bfloat162 cast(float2 x) {
        return __float22bfloat162_rn(x);
    }
};
#endif

template<typename dst_t, typename src_t>
__host__ __device__ inline dst_t ggml_cuda_cast(src_t x) {
    return ggml_cuda_cast_impl<dst_t, src_t>::cast(x);
}
