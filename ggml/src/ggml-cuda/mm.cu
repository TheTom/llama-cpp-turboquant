#include "common-arch.cuh"
#include "common-context.cuh"
#include "mm.cuh"
#include "convrot.cuh"
#include "convert.cuh"
#include "fp8.cuh"
#include "fusion.cuh"
#include "fwht.cuh"
#include "getrows.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "mmvq-tq.cuh"
#include "mmv-cr.cuh"
#include "moe-devsort.cuh"
#include "mm-small-k.cuh"
#include "mm-small-m.cuh"

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

// the output type of the cuBLAS GEMM for a compute type: F32 or the compute type (the BF16 GEMM writes a BF16 dst directly)
static ggml_type ggml_cuda_cublas_preferred_type(const ggml_type compute_type, const ggml_type type_dst, const int cc) {
    switch (compute_type) {
        case GGML_TYPE_F16:
            return cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc) ? GGML_TYPE_F32 : GGML_TYPE_F16;
        case GGML_TYPE_BF16:
            return type_dst == GGML_TYPE_BF16 || GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_CDNA(cc) ?
                GGML_TYPE_BF16 : GGML_TYPE_F32;
        default:
            return GGML_TYPE_F32;
    }
}

// returns true if the GEMM applied the weight scale of dst
template<ggml_type compute_type>
static bool ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    // the GEMM writes F32 or the compute type, see ggml_cuda_cublas_preferred_type
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == compute_type);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / ggml_type_size(dst->type);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    char * dst_ptr = (char *) dst->data;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    if (dst->type == GGML_TYPE_F32) {
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    }

    bool scale_alpha = false;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    // a per-tensor weight scale is passed as alpha in device memory if the GEMM takes F32 scalars
    // NVIDIA only: the HIP and MUSA headers do not map the pointer mode, and it is not tested there
    // HGGC does not support device scalars
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    ggml_cuda_pool_alloc<float> beta_dev(ctx.pool());
    if (scale != nullptr && ggml_nelements(scale) == 1 && cu_compute_type == CUBLAS_COMPUTE_32F) {
        GGML_ASSERT(scale->type == GGML_TYPE_F32);
        beta_dev.alloc(1);
        CUDA_CHECK(cudaMemsetAsync(beta_dev.get(), 0, sizeof(float), main_stream));
        alpha = scale->data;
        beta  = beta_dev.get();
        CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_DEVICE));
        scale_alpha = true;
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && ne03 == 1 && ne02 > 1 && is_src0_cont_2 && is_src1_cont_2) {
        // src0 is broadcast across dim 3 only and src0, src1 are contiguous across dim 2
        // use one cublasGemmStridedBatchedEx per dim 3 index
        const int64_t stride_c = nbd2 / ggml_type_size(dst->type);
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            CUBLAS_CHECK(
            cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr,           cu_data_type_a, s01, s02,       // strideA
                           src1_ptr + i13*s13, cu_data_type_b, s11, s12,       // strideB
                    beta,   dst_ptr + i13*nbd3, cu_data_type,   ldc, stride_c, // strideC
                    ne12,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    } else {
        const size_t nb02_eff = s02 * sizeof(cuda_t);
        const size_t nb03_eff = s03 * sizeof(cuda_t);
        const size_t nb12_eff = s12 * sizeof(cuda_t);
        const size_t nb13_eff = s13 * sizeof(cuda_t);

        // cublasGemmBatchedEx receives device pointer arrays and cannot inspect per-batch alignment on the host;
        // on architectures with 16-byte-aligned kernels (e.g. Blackwell TMA), unaligned batch pointers silently corrupt results.
        const bool batched_ptrs_aligned =
            ((uintptr_t) src0_ptr % 16 == 0) && (ne02 == 1 || nb02_eff % 16 == 0) && (ne03 == 1 || nb03_eff % 16 == 0) &&
            ((uintptr_t) src1_ptr % 16 == 0) && (ne12 == 1 || nb12_eff % 16 == 0) && (ne13 == 1 || nb13_eff % 16 == 0) &&
            ((uintptr_t)  dst_ptr % 16 == 0) && (ne12 == 1 || nbd2     % 16 == 0) && (ne13 == 1 || nbd3     % 16 == 0);

        if (batched_ptrs_aligned) {
            // use cublasGemmBatchedEx
            const int64_t ne23 = ne12*ne13;

            ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
            ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

            const int threads_x = 16;
            const int threads_y = 16;
            const dim3 block_dims(threads_x, threads_y);

            const dim3 grid_dims(
                (ne13 + threads_x - 1) / threads_x,
                (ne12 + threads_y - 1) / threads_y
            );
            k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                    src0_ptr, src1_ptr, dst_ptr,
                    ptrs_src.get(), ptrs_dst.get(),
                    ne12, ne13,
                    ne23,
                    nb02_eff, nb03_eff,
                    nb12_eff, nb13_eff,
                    nbd2, nbd3,
                    r2, r3);

            CUDA_CHECK(cudaGetLastError());

            CUBLAS_CHECK(
            cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                           (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                    beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                    ne23,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            for (int64_t i13 = 0; i13 < ne13; ++i13) {
                const int64_t i03 = i13 / r3;
                for (int64_t i12 = 0; i12 < ne12; ++i12) {
                    const int64_t i02 = i12 / r2;
                    const char * a_i = (const char *) src0_ptr + i02*nb02_eff + i03*nb03_eff;
                    const char * b_i = (const char *) src1_ptr + i12*nb12_eff + i13*nb13_eff;
                          char * c_i = (      char *)  dst_ptr + i12*nbd2     + i13*nbd3;
                    if (compute_type == GGML_TYPE_F32) {
                        CUBLAS_CHECK(
                            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                    ne01, ne11, ne10,
                                    (const float *) alpha, (const float *) a_i, s01,
                                                           (const float *) b_i, s11,
                                    (const float *) beta,  (float       *) c_i, ldc));
                    } else {
                        CUBLAS_CHECK(
                            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                                    ne01, ne11, ne10,
                                    alpha, a_i, cu_data_type_a, s01,
                                           b_i, cu_data_type_b, s11,
                                    beta,  c_i, cu_data_type,   ldc,
                                    cu_compute_type,
                                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    }
                }
            }
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    if (scale_alpha) {
        CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_HOST));
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
    return scale_alpha;
}

// For a matmul route that writes another type than dst: run the route on a temporary tensor of that type, then convert the result into dst.
template <typename mul_mat_t>
static void ggml_cuda_mul_mat_via_type(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_type type, const mul_mat_t & mul_mat) {
    GGML_ASSERT(type != dst->type && ggml_is_contiguous(dst));

    ggml_cuda_pool_alloc<char> dst_alloc(ctx.pool(), ggml_row_size(type, ggml_nelements(dst)));
    ggml_tensor dst_tmp = *dst;
    dst_tmp.type  = type;
    dst_tmp.data  = dst_alloc.get();
    dst_tmp.nb[0] = ggml_type_size(type);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        dst_tmp.nb[i] = dst_tmp.nb[i - 1]*dst_tmp.ne[i - 1];
    }

    mul_mat(&dst_tmp);
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_get_to_fp32_cuda(type)(dst_tmp.data, (float *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        case GGML_TYPE_BF16:
            ggml_get_to_bf16_cuda(type)(dst_tmp.data, (nv_bfloat16 *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// returns true if the GEMM applied the weight scale of dst
static bool ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || ggml_needs_scale(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[ctx.device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    bool env_bf16 = false;
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
            env_bf16 = true;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    // Some quant types have no BF16 dequantizer. Keep the usual F16 path when
    // possible, or use F32 when BF16/F32 precision was explicitly requested.
    if (compute_type == GGML_TYPE_BF16 && src0->type != GGML_TYPE_BF16 &&
            (ggml_is_contiguously_allocated(src0) ? ggml_get_to_bf16_cuda(src0->type) == nullptr
                                                   : ggml_get_to_bf16_nc_cuda(src0->type) == nullptr)) {
        const bool fp16_available = ggml_is_contiguously_allocated(src0)
            ? ggml_get_to_fp16_cuda(src0->type) != nullptr
            : ggml_get_to_fp16_nc_cuda(src0->type) != nullptr;
        compute_type = fast_fp16_hardware_available(cc) && prec != GGML_PREC_BF16 && prec != GGML_PREC_F32 &&
                       !env_bf16 && fp16_available ? GGML_TYPE_F16 : GGML_TYPE_F32;
    }

    // if the GEMM writes another type than dst, it writes a temporary tensor that is then converted into dst;
    // the temporary tensor takes this function again so that the F32 GEMM below is chunked for it as well
    const ggml_type type_cublas = ggml_cuda_cublas_preferred_type(compute_type, dst->type, cc);
    if (type_cublas != dst->type) {
        bool scale_applied = false;
        ggml_cuda_mul_mat_via_type(ctx, dst, type_cublas, [&](ggml_tensor * dst_cublas) {
            scale_applied = ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst_cublas);
        });
        return scale_applied;
    }

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            bool scale_applied = false;
            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                const bool scale_applied_chunk = ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
                GGML_ASSERT(i01 == 0 || scale_applied_chunk == scale_applied);
                scale_applied = scale_applied_chunk;
            }
            return scale_applied;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
        case GGML_TYPE_BF16:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
        case GGML_TYPE_F16:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
        default:
            GGML_ABORT("fatal error");
    }
}

// GGML_TQ_MMQ: 0 = off, unset or any other value = native TQ MMQ prefill for every TQ type with a
// config. Read once: it is a libc call per mul_mat node otherwise.
static bool ggml_cuda_tq_mmq_env() {
    static const bool env = [] {
        const char * e = getenv("GGML_TQ_MMQ");
        return e == nullptr || strcmp(e, "0") != 0;
    }();
    return env;
}

static bool ggml_cuda_tq_mmq_supported(const ggml_tensor * src0, const int cc) {
    if (!ggml_cuda_tq_mmq_env()) {
        return false;
    }

    const int id = ggml_cuda_get_device();
    return ggml_cuda_mmq_has_config(src0->type, src0->ne[1], cc, ggml_cuda_info().devices[id].smpbo);
}

// If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
// But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
static bool ggml_cuda_bad_padding_clear(const ggml_tensor * src0) {
    return ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
}

// True when this process drives multiple GPUs of differing compute archs (e.g. an
// RDNA4 gfx1201 + gfx1200 tensor-split). rocBLAS/Tensile caches a GEMM solution's code
// object process-globally without the arch in the key, so the same problem run on both
// archs reuses one arch's module on the other device -> "no kernel image is available"
// (program ISA gfx1200 not compatible with device ISA gfx1201). Used to steer float
// GEMMs onto ggml's own per-arch mmf kernel instead of cuBLAS.
static bool ggml_cuda_mixed_gpu_archs() {
#if defined(GGML_USE_HIP)
    static const bool mixed = [] {
        // a non-zero value sends float GEMMs back to rocBLAS, to test a ROCm that has
        // ROCm/rocm-libraries#4781
        const char * no_workaround = getenv("GGML_CUDA_NO_MIXED_ARCH_WORKAROUND");
        if (no_workaround != nullptr && std::atoi(no_workaround) != 0) {
            return false;
        }
        const ggml_cuda_device_info & info = ggml_cuda_info();
        for (int id = 1; id < info.device_count; ++id) {
            if (info.devices[id].cc != info.devices[0].cc) {
                return true;
            }
        }
        return false;
    }();
    return mixed;
#else
    // cuBLAS has no cross-arch code-object cache, so mixed NVIDIA archs keep the cuBLAS path.
    return false;
#endif // defined(GGML_USE_HIP)
}

// mmf can substitute for cuBLAS on the mixed-arch path, but its non-MUL_MAT_ID kernel
// only handles up to 16 dst columns per launch. Slice src1/dst along the column (ne[1])
// dimension and run mmf per <=16-column block. Requires a 2D problem (ne[2]==ne[3]==1)
// and contiguous column stride, which the caller checks via ggml_cuda_can_chunk_mmf.
static void ggml_cuda_mul_mat_f_chunked(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t ncols = src1->ne[1];
    for (int64_t c0 = 0; c0 < ncols; c0 += 16) {
        const int64_t cn = MIN((int64_t) 16, ncols - c0);
        ggml_tensor s1 = *src1;
        s1.ne[1] = cn;
        s1.data  = (char *) src1->data + c0*src1->nb[1];
        ggml_tensor d = *dst;
        d.ne[1] = cn;
        d.data  = (char *) dst->data + c0*dst->nb[1];
        ggml_cuda_mul_mat_f(ctx, src0, &s1, nullptr, &d);
    }
}

// mmf casts src1 to the src0 type, so it cannot keep the F32 precision requested for a F16/BF16 src0
static bool ggml_cuda_mul_mat_needs_f32_src1(const ggml_tensor * src0, const ggml_tensor * dst) {
    return dst->op_params[0] == GGML_PREC_F32 && src0->type != GGML_TYPE_F32;
}

// The mixed-arch chunked-mmf workaround applies only to a 2D float GEMM whose src0 meets
// mmf's structural preconditions (checked with a representative 16-column batch).
static bool ggml_cuda_can_chunk_mmf(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!ggml_cuda_mixed_gpu_archs()) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ggml_is_quantized(src0->type)) {
        return false;
    }
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (ggml_is_transposed(src0) || ggml_is_transposed(src1) || !ggml_is_contiguous(src1)) {
        return false;
    }
    if (ggml_cuda_mul_mat_needs_f32_src1(src0, dst)) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    return ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, /*src1_ncols=*/16, /*mul_mat_id=*/false);
}

// mmvf fallback of the mixed-arch chunked-mmf workaround for a float src0 that mmf cannot
// take (e.g. an F32 MoE router on RDNA4, which has no F32 MMA, so ggml_cuda_should_use_mmf
// declines it and the cuBLAS path aborts with the rocBLAS/Tensile cross-arch mismatch).
// Slice along ne[1] and run mmvf per <=MMVF_MAX_BATCH_SIZE block.
static void ggml_cuda_mul_mat_vec_f_chunked(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // One launch instead of ncols/MMVF_MAX_BATCH_SIZE: view the full column blocks of src1/dst
    // as channels of MMVF_MAX_BATCH_SIZE columns each and let mmvf broadcast the single src0
    // channel over them (channel_x = channel_dst / channel_ratio).
    const int64_t ncols   = src1->ne[1];
    const int64_t nfull   = ncols / MMVF_MAX_BATCH_SIZE;
    const int64_t c_tail  = nfull * MMVF_MAX_BATCH_SIZE;
    if (nfull > 0) {
        ggml_tensor s1 = *src1;
        s1.ne[1] = MMVF_MAX_BATCH_SIZE;
        s1.ne[2] = nfull;
        s1.nb[2] = MMVF_MAX_BATCH_SIZE*src1->nb[1];
        s1.nb[3] = nfull*s1.nb[2];
        ggml_tensor d = *dst;
        d.ne[1] = MMVF_MAX_BATCH_SIZE;
        d.ne[2] = nfull;
        d.nb[2] = MMVF_MAX_BATCH_SIZE*dst->nb[1];
        d.nb[3] = nfull*d.nb[2];
        ggml_cuda_mul_mat_vec_f(ctx, src0, &s1, nullptr, &d);
    }
    if (c_tail < ncols) {
        ggml_tensor s1 = *src1;
        s1.ne[1] = ncols - c_tail;
        s1.data  = (char *) src1->data + c_tail*src1->nb[1];
        ggml_tensor d = *dst;
        d.ne[1] = ncols - c_tail;
        d.data  = (char *) dst->data + c_tail*dst->nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src0, &s1, nullptr, &d);
    }
}

static bool ggml_cuda_can_chunk_mmvf(ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!ggml_cuda_mixed_gpu_archs()) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ggml_is_quantized(src0->type)) {
        return false;
    }
    if (src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    if (ggml_is_transposed(src0) || ggml_is_transposed(src1) || !ggml_is_contiguous(src1)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    // mmvf is the only F32-precision kernel here for a F16/BF16 src0: ne11 = 1 checks the layout only and skips the speed limit for wide weights
    const int64_t ne11 = ggml_cuda_mul_mat_needs_f32_src1(src0, dst) ? 1 : MMVF_MAX_BATCH_SIZE;
    return ggml_cuda_should_use_mmvf(src0, src1, dst->type, cc, ggml_cuda_info().devices[ctx.device].warp_size, ne11, /*mul_mat_id =*/ false);
}

// MMF reads an F32 src1 as float2 and F16/BF16 weights in pairs
static bool ggml_cuda_mmf_can_read(const ggml_tensor * src0, const ggml_tensor * src1) {
    return src1->type == GGML_TYPE_F32 && ggml_cuda_is_aligned(src0, 4) && ggml_cuda_is_aligned(src1, 2*sizeof(float));
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue, cuBLASLt fp8 fold or cuBLAS alpha),
// so the caller can skip the separate ggml_cuda_op_mul_mat_scale pass
static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0_, const ggml_tensor * src1_, ggml_tensor * dst) {
    // Q8_CR weights are stored rotated: rotate the activations with the same
    // matrix and run the standard Q8_0 kernels (the rotations cancel)
    ggml_cuda_pool_alloc<float> src1_rot_buf;
    ggml_tensor src1_rot;
    ggml_tensor src0_q8_0;
    ggml_tensor src0_q5_0;
    ggml_tensor src0_q6_K_cr;

    const ggml_tensor * src0 = src0_;
    const ggml_tensor * src1 = src1_;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const bool is_cr = src0->type == GGML_TYPE_Q8_CR ||
                       src0->type == GGML_TYPE_Q5_CR ||
                       src0->type == GGML_TYPE_Q6_CR;
    if (is_cr) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        const bool direct_inverse = (cc <= GGML_CUDA_CC_PASCAL && src1->ne[1] == 1) ||
                                    src0->ne[1] <= 4;
        if (direct_inverse && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
                ggml_is_contiguously_allocated(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
            if (ggml_cuda_mul_mat_vec_cr(src0->type, src0->data, (const float *) src1->data,
                    (float *) dst->data, src0->ne[1], src1->ne[1], src0->ne[0], cc, ctx.stream())) {
                return false;
            }
        }

        const bool bad_padding_clear =
            ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
        if (cc > GGML_CUDA_CC_PASCAL && !bad_padding_clear &&
                src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                src1->ne[0] % QK8_CR == 0 && ggml_is_contiguously_allocated(src0) &&
                ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
            const ggml_tensor * src0_fast = nullptr;
            if (src0->type == GGML_TYPE_Q8_CR) {
                src0_q8_0 = *src0;
                src0_q8_0.type = GGML_TYPE_Q8_0;
                src0_q8_0.nb[0] = sizeof(block_q8_0);
                src0_fast = &src0_q8_0;
            } else if (src0->type == GGML_TYPE_Q5_CR) {
                src0_q5_0 = *src0;
                src0_q5_0.type = GGML_TYPE_Q5_0;
                src0_q5_0.nb[0] = sizeof(block_q5_0);
                src0_fast = &src0_q5_0;
            } else {
                src0_q6_K_cr = *src0;
                src0_q6_K_cr.type = GGML_TYPE_Q6_K;
                src0_fast = &src0_q6_K_cr;
            }

            if (ggml_cuda_should_use_mmvq(src0_fast->type, cc, src1->ne[1])) {
                ggml_cuda_mul_mat_vec_q(ctx, src0_fast, src1, nullptr, dst, nullptr, true);
                return false;
            }
            if (ggml_cuda_should_use_mmq(src0_fast->type, cc, src1->ne[1], /*n_experts =*/ 0)) {
                ggml_cuda_mul_mat_q(ctx, src0_fast, src1, nullptr, dst, nullptr, true);
                return false;
            }
        }
    }
#endif

    if (src0->type == GGML_TYPE_Q8_CR) {
        if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(src1) || src1->ne[0] % QK8_CR != 0) {
            GGML_ABORT("%s: Q8_CR requires f32 contiguous activations with rows divisible by QK8_CR", __func__);
        }

        src1_rot_buf.alloc(ctx.pool(), ggml_nelements(src1));

        src1_rot   = *src1;
        src1_rot.data = src1_rot_buf.get();
        ggml_cuda_convrot_rotate(ctx, src1, (float *) src1_rot.data);

        src0_q8_0 = *src0;
        src0_q8_0.type = GGML_TYPE_Q8_0;
        src0_q8_0.nb[0] = sizeof(block_q8_0);

        src0 = &src0_q8_0;
        src1 = &src1_rot;
    } else if (src0->type == GGML_TYPE_Q5_CR) {
        if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(src1) || src1->ne[0] % QK8_CR != 0) {
            GGML_ABORT("%s: Q5_CR requires f32 contiguous activations with rows divisible by QK8_CR", __func__);
        }

        src1_rot_buf.alloc(ctx.pool(), ggml_nelements(src1));

        src1_rot   = *src1;
        src1_rot.data = src1_rot_buf.get();
        ggml_cuda_convrot_rotate(ctx, src1, (float *) src1_rot.data);

        src0_q5_0 = *src0;
        src0_q5_0.type = GGML_TYPE_Q5_0;
        src0_q5_0.nb[0] = sizeof(block_q5_0);

        src0 = &src0_q5_0;
        src1 = &src1_rot;
    } else if (src0->type == GGML_TYPE_Q6_CR) {
        if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(src1) || src1->ne[0] % QK8_CR != 0) {
            GGML_ABORT("%s: Q6_CR requires f32 contiguous activations with rows divisible by QK8_CR", __func__);
        }

        src1_rot_buf.alloc(ctx.pool(), ggml_nelements(src1));

        src1_rot   = *src1;
        src1_rot.data = src1_rot_buf.get();
        ggml_cuda_convrot_rotate(ctx, src1, (float *) src1_rot.data);

        src0_q6_K_cr = *src0;
        src0_q6_K_cr.type = GGML_TYPE_Q6_K;

        src0 = &src0_q6_K_cr;
        src1 = &src1_rot;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return false;
    }

    // mmvq and mmq can fold the weight scale (src[2]) into their epilogue for NVFP4 per-tensor scales, few-row mmq for F8_E4M3
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3) && ggml_nelements(ggml_get_src_scale(dst, 0)) == 1;
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    const bool bad_padding_clear = ggml_cuda_bad_padding_clear(src0);
    const bool is_tq_weight = src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S ||
                              src0->type == GGML_TYPE_TQ3_4S;
    // MMVQ, MMQ and MMVF (BF16 and FP8 weights) also read a BF16 src1, MMF only an F32 src1
    if (bad_padding_clear || (is_tq_weight && (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32)) ||
            (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
            (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
    }

    // tiny inner dimension (e.g. NemoChonk's 3-stream hyper-connection mixing): BLAS GEMV/GEMM handle K <= 8 badly
    if (ggml_cuda_should_use_mm_small_k(src0, src1, dst)) {
        ggml_cuda_mul_mat_small_k(ctx, src0, src1, dst);
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // few src1 columns and skinny weights: the kernels assume 32-lane warps
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        if (ggml_cuda_should_use_gemv16(src0, src1, dst)) {
            ggml_cuda_mul_mat_gemv16(ctx, src0, src1, dst);
            return false;
        }
        if (ggml_cuda_should_use_mm_small_m(src0, src1, dst, ggml_cuda_info().devices[ctx.device].nsm)) {
            ggml_cuda_mul_mat_small_m(ctx, src0, src1, dst);
            return false;
        }
    }

    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVF (F8_E4M3), MMVQ and MMQ
    const bool use_mmq_few = !is_tq_weight && ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc);

    if (!use_mmq_few && !is_tq_weight && ggml_cuda_should_use_mmvf(src0, src1, dst->type, cc, warp_size, ne11, /*mul_mat_id =*/ false, ne12*ne13)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, src0, dst->type, cc, warp_size, /*ne11 =*/ 1, /*mul_mat_id =*/ false)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return false;
    }
    if (!is_tq_weight && ggml_cuda_mmf_can_read(src0, src1) && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        if (dst->type != GGML_TYPE_F32) {
            // MMF writes only F32
            ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst_f32);
            });
            return false;
        }
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    if (!use_mmq_few && !is_tq_weight && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, fold ? &fusion : nullptr);
        return fold;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (!is_tq_weight && ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
        const ggml_tensor * w_scale      = ggml_get_src_scale(dst, 0);
        const ggml_tensor * weight_scale = w_scale && ggml_nelements(w_scale) == 1 ? w_scale : nullptr;
        if (ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst, weight_scale)) {
            return weight_scale != nullptr;
        }
    }
    // TQ weight types: fused dp4a path (decode) or runtime q8_0 conversion + cuBLAS (prefill).
    // Note: upstream removed the fork's `!split` guard, so TQ weights on multi-GPU split layouts
    // are routed to the fused kernel like any other batch (the split layout is not specially handled).
    //
    // The fused TQ kernels index src1/dst as flat contiguous buffers (no nb[] stride handling in
    // mmvq-tq.cu), so permuted/viewed activations (e.g. DeepSeek-V4 MLA projections) must take the
    // stride-aware cuBLAS fallback below, which dequantizes TQ via ggml_get_to_fp16_cuda.
    // They also treat src1 as one [K, N] matrix. For contiguous src1 and dst against a 2D weight
    // that is exact with N = ne11*ne12*ne13, so the column count below folds the batch dims in: a
    // hybrid model's GDN output projection takes [K, n_seq_tokens, n_seqs], and with several
    // sequences in a ubatch only the first sequence's columns used to be computed. A batched
    // (3D/4D) weight is not one matrix, so it takes the cuBLAS fallback.
    const bool    tq_fast_path_ok = ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
                                    src0->ne[2] == 1 && src0->ne[3] == 1;
    const int64_t tq_ncols        = ggml_nrows(src1);

    // GGML_TYPE_TQ3_1S: the fused warp-scalar kernel (mul_mat_tq3_1s_multi /
    // tq_prerotate_activation in mmvq-tq.cu) is disabled here pending a fix.
    // Root-caused via eval-callback node-diffing on DeepSeek-V4-Flash (real
    // TQ3_1S attn/ffn weights, CUDA vs CPU-oracle): output for some MUL_MAT
    // nodes (e.g. blk.N.attn_q_a, a 4096->1024 low-rank bottleneck) diverges
    // ~2%/layer, compounding over 61 layers into incoherent generation on
    // CUDA (coherent on CPU/Metal). The math of the fused kernel (per-block
    // WHT rotation + centroid dot product) was verified bit-for-bit
    // equivalent to the (known-correct) dequantize_tq3_1s inverse-WHT used
    // by the cuBLAS fallback, and switching the pre-rotated activation
    // buffer from half to float (removing one candidate precision loss)
    // made no measurable difference — so this is very likely a reduction-
    // order/cancellation sensitivity in the kernel's per-lane accumulation
    // for real (non-synthetic) weight/activation distributions rather than
    // a simple indexing bug: test-backend-ops MUL_MAT cases at the exact
    // failing shape (tq3_1s, m=1024, n=8, k=4096) pass with random data.
    // Disabling *only* TQ3_1S here (confirmed via a direct A/B on the CUDA0
    // repro: forcing all TQ mul_mats through cuBLAS restores coherent
    // output) routes it to the verified-correct dequant+cuBLAS path below.
    // TQ4_1S (dp4a and the AMD scalar variant) is untouched — no model on
    // hand uses it and there's no evidence it shares this bug, so the fast
    // path stays enabled for that type to avoid regressing existing users.
#if defined(GGML_USE_HIP)
    // HIP A/B (gfx1100): the TQ3_1S fused-kernel disable was root-caused and
    // confirmed only on CUDA0 (DeepSeek-V4). Reduction-order cancellation is
    // hardware-specific, so test the fused path on RDNA3 rather than inheriting
    // the CUDA disable and forcing the slow dequant+hipBLAS path.
    // Toggleable for the perplexity A/B: fused-on by default on gfx1100,
    // TQ3_FUSE_OFF=1 forces the verified dequant+hipBLAS path.
    static const bool tq3_fuse_off = (getenv("TQ3_FUSE_OFF") != nullptr);
    const bool tq3_1s_fused_disabled = (src0->type == GGML_TYPE_TQ3_1S || src0->type == GGML_TYPE_TQ3_4S) && tq3_fuse_off;
#else
    const bool tq3_1s_fused_disabled = (src0->type == GGML_TYPE_TQ3_1S || src0->type == GGML_TYPE_TQ3_4S);
#endif

    if (is_tq_weight && tq_fast_path_ok && !tq3_1s_fused_disabled && tq_ncols <= MMVQ_MAX_BATCH_SIZE) {
        // Fused TQ weight mul_mat with pre-rotated activations via warp shuffle WHT
        // Handles ne[1]=1 (decode) and ne[1]≤8 (multi-token / speculative decoding)
        ggml_cuda_mul_mat_tq(ctx, src0, src1, dst);
        return false;
    }
    if (is_tq_weight && tq_fast_path_ok
            && (amd_mfma_available(cc) || amd_wmma_available(cc) || GGML_CUDA_CC_IS_RDNA2(cc))
            && ggml_cuda_tq_mmq_supported(src0, cc)) {
        // Phase 2: native int8 MMQ prefill via activation pre-rotation.
        // GGML_TQ_MMQ=0 falls back to the cuBLAS path below.
        if (src0->type == GGML_TYPE_TQ3_1S || src0->type == GGML_TYPE_TQ3_4S) {
            ggml_cuda_mul_mat_tq3_1s_mmq(ctx, src0, src1, dst);
        } else {
            ggml_cuda_mul_mat_tq4_1s_mmq(ctx, src0, src1, dst);
        }
        return false;
    }
    if (is_tq_weight && tq_fast_path_ok && src0->type == GGML_TYPE_TQ4_1S) {
        // Large prefill: runtime TQ4_1S -> q8_0 scratch conversion + cuBLAS
        ggml_cuda_mul_mat_tq4_1s_cublas(ctx, src0, src1, dst);
        return false;
    }

    if (ggml_cuda_can_chunk_mmf(ctx, src0, src1, dst)) {
        ggml_cuda_mul_mat_f_chunked(ctx, src0, src1, dst);
        return false;
    }
    if (ggml_cuda_can_chunk_mmvf(ctx, src0, src1, dst)) {
        ggml_cuda_mul_mat_vec_f_chunked(ctx, src0, src1, dst);
        return false;
    }

    return ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return true;
    }

    // The device-routed TQ matvec is capture-safe for a small contiguous F32 batch.
    // Other TQ layouts use the sorted-expert fallback, which synchronizes the stream.
    if (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S || src0->type == GGML_TYPE_TQ3_4S) {
        return src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
               dst->ne[2] > MMVQ_MAX_BATCH_SIZE || !ggml_is_contiguous(src1) ||
               dst->src[2]->nb[0] != ggml_element_size(dst->src[2]);
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= ggml_cuda_mmvq_get_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (ggml_cuda_should_use_mmvf(src0, src1, dst->type, cc, warp_size, dst->ne[2], /*mul_mat_id =*/ true)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], dst, cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (ggml_cuda_mmf_can_read(src0, src1) && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

// The device sorter writes positions only for valid experts. Map skipped slots to
// the zero row, matching the host fallback and the upstream -1 expert semantics.
static __global__ void k_moe_mark_skipped_slots(
        const char * ids, int64_t n_slots, int64_t n_used, int64_t n_experts,
        size_t nb0, size_t nb1, int32_t ne_sorted, int32_t * from_sorted) {
    const int64_t slot = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n_slots) {
        return;
    }
    const int64_t token = slot / n_used;
    const int64_t used  = slot % n_used;
    const int32_t expert = *(const int32_t *) (ids + token*nb1 + used*nb0);
    if (expert < 0 || expert >= n_experts) {
        from_sorted[slot] = ne_sorted;
    }
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue fold)
static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // mmvq and mmq can fold the per-expert weight scale (src[3]) into their epilogue for NVFP4, few-row mmq for F8_E4M3
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3) && ggml_nelements(ggml_get_src_scale(dst, 0)) == src0->ne[2] &&
        ggml_is_contiguous(ggml_get_src_scale(dst, 0));
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    const bool is_tq_weight_id = src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S ||
                                 src0->type == GGML_TYPE_TQ3_4S;
    if ((src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16)) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = !is_tq_weight_id && ggml_cuda_should_use_mmq_few(src0, src1, ids, dst, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (is_tq_weight_id && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(src1) && ids->nb[0] == ggml_element_size(ids)) {
                ggml_cuda_mul_mat_id_tq(ctx, src0, src1, ids, dst);
                return false;
            }
            if (ggml_is_quantized(src0->type) && !is_tq_weight_id) {
                const int mmvq_mmid_max = ggml_cuda_mmvq_get_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
                    return fold;
                }
            } else if (!is_tq_weight_id && ggml_cuda_should_use_mmvf(src0, src1, dst->type, cc, warp_size, ne2, /*mul_mat_id =*/ true)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return false;
            }
        }

        if (use_mmq_few) {
            const bool fold = scale_fold && src0->type == GGML_TYPE_F8_E4M3;
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
            return fold;
        }

        if (is_tq_weight_id && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                (amd_mfma_available(cc) || amd_wmma_available(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) &&
                ggml_is_contiguous(src1) && ids->nb[0] == ggml_element_size(ids) &&
                !ggml_cuda_bad_padding_clear(src0) && ggml_cuda_tq_mmq_supported(src0, cc)) {
            if (src0->type == GGML_TYPE_TQ3_1S || src0->type == GGML_TYPE_TQ3_4S) {
                ggml_cuda_mul_mat_id_tq3_1s_mmq(ctx, src0, src1, ids, dst);
            } else {
                ggml_cuda_mul_mat_id_tq4_1s_mmq(ctx, src0, src1, ids, dst);
            }
            return false;
        }

        if (!is_tq_weight_id && ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst, scale_fold ? &fusion : nullptr);
            return scale_fold;
        }

        if (!is_tq_weight_id && ggml_cuda_mmf_can_read(src0, src1) && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            if (dst->type != GGML_TYPE_F32) {
                // MMF writes only F32
                ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                    ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst_f32);
                });
                return false;
            }
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return false;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);
    std::vector<int32_t> tokens_per_expert(ne02, 0);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    // one more row than slots, the zero row of the skipped slots (id -1)
    ggml_cuda_pool_alloc<char> dst_sorted(ctx.pool(), (ne2*n_expert_used + 1)*ne0*ts_dst_sorted);

    int64_t ne_sorted = 0;
    // Device routing copies only the per-expert counts to the host. Keep the
    // original host route available for layouts outside the device sorter's range.
    static const bool moe_host_route = getenv("GGML_MOE_HOST_ROUTE") != nullptr;
    if (!moe_host_route && ne02 <= GGML_CUDA_MOE_DEVSORT_MAX_EXPERTS && ne_get_rows <= INT32_MAX) {
        ggml_cuda_pool_alloc<int32_t> tpe_dev(ctx.pool(), ne02);
        ggml_cuda_pool_alloc<int32_t> scratch_dev(ctx.pool(),
            ggml_cuda_moe_sorted_ids_scratch_size((int) ne12, (int) n_expert_used, (int) ne02));
        ggml_cuda_moe_build_sorted_ids(
            ids->data, (int) ne12, (int) n_expert_used, (int) ne02, (int) ne11,
            ids->nb[0], ids->nb[1],
            ids_buf_dev.ptr, ids_buf_dev.ptr + ne_get_rows,
            tpe_dev.ptr, scratch_dev.ptr, stream);
        CUDA_CHECK(cudaMemcpyAsync(tokens_per_expert.data(), tpe_dev.ptr,
            ne02*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int32_t count : tokens_per_expert) {
            ne_sorted += count;
        }
        if (ne_sorted < ne_get_rows) {
            const int block_size = 256;
            k_moe_mark_skipped_slots<<<(ne_get_rows + block_size - 1)/block_size, block_size, 0, stream>>>(
                (const char *) ids->data, ne_get_rows, n_expert_used, ne02,
                ids->nb[0], ids->nb[1], (int32_t) ne_sorted, ids_buf_dev.ptr + ne_get_rows);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr + ne_sorted*ne0*ts_dst_sorted,
                0, ne0*ts_dst_sorted, stream));
        }
    } else {
        std::vector<int32_t> ids_to_sorted_host;
        ids_to_sorted_host.reserve(2*ne_get_rows);
        std::vector<int32_t> ids_from_sorted_host(ne_get_rows, -1);

        std::vector<char> ids_host(ggml_nbytes(ids));
        CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        for (int64_t i02 = 0; i02 < ne02; ++i02) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                    const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                    assert(expert_to_use >= -1 && expert_to_use < ne02);
                    if (expert_to_use == i02) {
                        ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                        ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                        tokens_per_expert[i02]++;
                    }
                }
            }
        }
        ne_sorted = ids_to_sorted_host.size();
        GGML_ASSERT(ne_sorted <= ne_get_rows);
        ids_to_sorted_host.resize(ne_get_rows);
        for (int32_t & id : ids_from_sorted_host) {
            if (id < 0) {
                id = ne_sorted;
            }
        }
        if (ne_sorted < ne_get_rows) {
            CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr + ne_sorted*ne0*ts_dst_sorted,
                0, ne0*ts_dst_sorted, stream));
        }
        ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());
        CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(),
            2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    // only the slots that are not skipped have a sorted row
    if (ne_sorted > 0) {
        get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
            ne10, nb11, nb12, nb13,
            ne_sorted, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
            ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
    return false;
}

// epilogue for a scaled MUL_MAT/MUL_MAT_ID (weight scale in src[2] dense / src[3] id)
#define CUDA_MUL_MAT_SCALE_BLOCK_SIZE 256
template <ggml_type type_dst>
static __global__ void mul_mat_scale_dense(ggml_cuda_float_type_t<type_dst> * dst, const float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t sne0, int64_t sne1, int64_t sne2, int64_t sne3,
        size_t snb0, size_t snb1, size_t snb2, size_t snb3) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2*ne3) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = (i / (ne0*ne1)) % ne2;
    const int64_t i3 = i / (ne0*ne1*ne2);
    const size_t si = (i0 % sne0)*snb0 + (i1 % sne1)*snb1 + (i2 % sne2)*snb2 + (i3 % sne3)*snb3;
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + si));
}

// strides are in bytes; channel_stride is zero for per-expert scalar scales
template <ggml_type type_dst>
static __global__ void mul_mat_scale_id(ggml_cuda_float_type_t<type_dst> * dst, const float * scale, const int32_t * ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ids_s0, int64_t ids_s1,
        size_t channel_stride, size_t expert_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = i / (ne0*ne1);
    const int64_t expert = ids[i1*ids_s0 + i2*ids_s1];
    if (expert < 0) {
        return;
    }
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + i0*channel_stride + expert*expert_stride));
}

template <ggml_type type_dst>
static void ggml_cuda_op_mul_mat_scale_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != NULL && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    dst_t       * dst_d   = (dst_t       *) dst->data;
    const float * scale_d = (const float *) scale->data;
    cudaStream_t  stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // per-expert scale is indexed through ids (scalar [n_expert] or 2D per-channel [n_out, n_expert]);
    // per-tensor / dense scale is a plain broadcast, for MUL_MAT_ID it also goes through ids to leave the skipped slots (id -1) at zero
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    if (is_id) {
        const ggml_tensor * ids = dst->src[2];
        const int64_t total  = ne0*ne1*ne2;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_id<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, (const int32_t *) ids->data, ne0, ne1, ne2,
            ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t),
            per_channel_expert ? scale->nb[0] : 0, per_channel_expert ? scale->nb[1] : per_expert ? scale->nb[0] : 0);
    } else {
        const int64_t total  = ne0*ne1*ne2*ne3;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_dense<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, ne0, ne1, ne2, ne3,
            scale->ne[0], scale->ne[1], scale->ne[2], scale->ne[3],
            scale->nb[0], scale->nb[1], scale->nb[2], scale->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_op_mul_mat_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_F32>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_BF16>(ctx, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_cuda_op_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool scale_folded = dst->op == GGML_OP_MUL_MAT_ID ?
        ggml_cuda_mul_mat_id(ctx, dst) : ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
    if (ggml_get_src_scale(dst, 0) != nullptr && !scale_folded) {
        ggml_cuda_op_mul_mat_scale(ctx, dst);
    }
}
