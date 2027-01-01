#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "dequantize.cuh"
#include "turbo-quant.cuh"

#include <cstdint>

#define CUDA_Q8_0_NE_ALIGN 2048

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static __global__ void dequantize_block(const void * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t ne00, const int64_t ne01,
        const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = 2 * (int64_t(blockDim.x)*blockIdx.x + threadIdx.x);

    if (i00 >= ne00) {
        return;
    }

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t)i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const int64_t ibx0 = i03*s03 + i02*s02 + i01*s01;

            const int64_t ib = ibx0 + i00/qk; // block index
            const int64_t iqs = (i00%qk)/qr; // quant index
            const int64_t iybs = i00 - i00%qk; // y block start index
            const int64_t y_offset = qr == 1 ? 1 : qk/2;

            // dequantize
            float2 v;
            dequantize_kernel(vx, ib, iqs, v);

            const int64_t iy0 = (i0203*ne01 + i01)*ne00 + iybs + iqs;
            y[iy0 + 0]        = ggml_cuda_cast<dst_t>(v.x);
            y[iy0 + y_offset] = ggml_cuda_cast<dst_t>(v.y);
        }
    }
}

// has_rows: rows of k elements, block (x, y) converts part y of row rows[x] (row 0 for x == n_rows, nothing for negative entries)
template <bool need_check, bool has_rows>
static __global__ void dequantize_block_q8_0_f16(const void * __restrict__ vx, half * __restrict__ y, const int64_t k,
        const int32_t * __restrict__ rows, const int64_t n_rows) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
    constexpr int nint = CUDA_Q8_0_NE_ALIGN/sizeof(int) + WARP_SIZE;

    const int64_t i01   = has_rows && blockIdx.x < n_rows ? rows[blockIdx.x] : 0;
    const int64_t ipart = has_rows ? blockIdx.y : blockIdx.x;

    if (i01 < 0) {
        return; // padding
    }

    const int64_t   i0 = CUDA_Q8_0_NE_ALIGN*ipart;
    const int * x0 = ((const int *) vx) + i01*(k/QK8_0)*sizeof(block_q8_0)/sizeof(int) + ipart * nint;
    half2 * y2 = (half2 *) (y + i01*k + i0);

    __shared__ int vals[nint];

#pragma unroll
    for (int ix0 = 0; ix0 < nint; ix0 += WARP_SIZE) {
        if (need_check && i0*sizeof(block_q8_0)/QK8_0 + sizeof(int)*(ix0 + threadIdx.x) >= k*sizeof(block_q8_0)/QK8_0) {
            break;
        }

        const int ix = ix0 + threadIdx.x;
        vals[ix] = x0[ix];
    }

    __syncthreads();

#pragma unroll
    for (int iy = 0; iy < CUDA_Q8_0_NE_ALIGN; iy += 2*WARP_SIZE) {
        if (need_check && i0 + iy + 2*threadIdx.x >= k) {
            return;
        }

        const half * b0 = ((const half  *) vals) + (sizeof(block_q8_0)/sizeof(half)) * ((iy + 2*threadIdx.x)/QK8_0);
        const half    d = *b0;
        struct alignas(2) i8x2 { int8_t x, y; };
        i8x2 qs;
        ggml_cuda_memcpy_1<2>(&qs, (const int8_t *) (b0 + 1) + 2*(threadIdx.x % (QK8_0/2)));

        y2[iy/2 + threadIdx.x] = __hmul2(make_half2(qs.x, qs.y), __half2half2(d));
    }
#else
    GGML_UNUSED_VARS(vx, y, k, rows, n_rows);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ >= GGML_CUDA_CC_PASCAL
}

template<typename dst_t>
static __global__ void dequantize_block_q4_0(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {

    const int64_t i = blockIdx.x;

    // assume 32 threads
    const int64_t tid = threadIdx.x;
    const int64_t il  = tid/8;
    const int64_t ir  = tid%8;
    const int64_t ib = 8*i + ir;
    if (ib >= nb32) {
        return;
    }

    dst_t * y = yy + 256*i + 32*ir + 4*il;

    const block_q4_0 * x = (const block_q4_0 *)vx + ib;
    const float d = __half2float(x->d);
    const float dm = -8*d;

    const uint8_t * q = x->qs + 4*il;

    for (int l = 0; l < 4; ++l) {
        y[l+ 0] = ggml_cuda_cast<dst_t>(d * (q[l] & 0xF) + dm);
        y[l+16] = ggml_cuda_cast<dst_t>(d * (q[l] >>  4) + dm);
    }
}

template<typename dst_t>
static __global__ void dequantize_block_q4_1(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {

    const int64_t i = blockIdx.x;

    // assume 32 threads
    const int64_t tid = threadIdx.x;
    const int64_t il  = tid/8;
    const int64_t ir  = tid%8;
    const int64_t ib = 8*i + ir;
    if (ib >= nb32) {
        return;
    }

    dst_t * y = yy + 256*i + 32*ir + 4*il;

    const block_q4_1 * x = (const block_q4_1 *)vx + ib;
    const float2 d = __half22float2(x->dm);

    const uint8_t * q = x->qs + 4*il;

    for (int l = 0; l < 4; ++l) {
        y[l+ 0] = ggml_cuda_cast<dst_t>(d.x * (q[l] & 0xF) + d.y);
        y[l+16] = ggml_cuda_cast<dst_t>(d.x * (q[l] >>  4) + d.y);
    }
}

//================================== k-quants

template<typename dst_t>
static __global__ void dequantize_block_q2_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q2_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q3_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q3_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q4_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q4_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q5_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q5_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q6_K(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_q6_K(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_q6_cr(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    __shared__ float buf[2][QK8_CR];
    dequantize_q6_K(vx, i, buf[0], threadIdx.x);
    __syncthreads();

    float * rd = buf[0];
    float * wr = buf[1];

    for (int len = 4; len <= QK8_CR; len *= 4) {
        const int half = len/4;
        for (int j = threadIdx.x; j < QK8_CR; j += blockDim.x) {
            const int base = j & ~(len - 1);
            const int row  = (j/half) & 3;
            const int col  = j & (half - 1);

            const float a = rd[base + col];
            const float b = rd[base + half + col];
            const float c = rd[base + 2*half + col];
            const float d = rd[base + 3*half + col];

            wr[j] = row == 0 ?  a + b + c - d :
                    row == 1 ?  a + b - c + d :
                    row == 2 ?  a - b + c + d :
                                -a + b + c + d;
        }
        __syncthreads();
        float * tmp = rd;
        rd = wr;
        wr = tmp;
    }

    constexpr float scale = 1.0f/16.0f;
    for (int j = threadIdx.x; j < QK8_CR; j += blockDim.x) {
        yy[i*QK8_CR + j] = ggml_cuda_cast<dst_t>(rd[j]*scale);
    }
}

template<int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static __global__ void dequantize_block_cr(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;
    const int i00 = 2*threadIdx.x;
    const int ib = i*(QK8_CR/qk) + i00/qk;
    const int iqs = (i00%qk)/qr;
    const int iybs = i00 - i00%qk;
    const int y_offset = qr == 1 ? 1 : qk/2;

    __shared__ float buf[2][QK8_CR];
    float2 v;
    dequantize_kernel(vx, ib, iqs, v);
    buf[0][iybs + iqs] = v.x;
    buf[0][iybs + iqs + y_offset] = v.y;
    __syncthreads();

    float * rd = buf[0];
    float * wr = buf[1];

    for (int len = 4; len <= QK8_CR; len *= 4) {
        const int half = len/4;
        for (int j = threadIdx.x; j < QK8_CR; j += blockDim.x) {
            const int base = j & ~(len - 1);
            const int row  = (j/half) & 3;
            const int col  = j & (half - 1);

            const float a = rd[base + col];
            const float b = rd[base + half + col];
            const float c = rd[base + 2*half + col];
            const float d = rd[base + 3*half + col];

            wr[j] = row == 0 ?  a + b + c - d :
                    row == 1 ?  a + b - c + d :
                    row == 2 ?  a - b + c + d :
                                -a + b + c + d;
        }
        __syncthreads();
        float * tmp = rd;
        rd = wr;
        wr = tmp;
    }

    constexpr float scale = 1.0f/16.0f;
    for (int j = threadIdx.x; j < QK8_CR; j += blockDim.x) {
        yy[i*QK8_CR + j] = ggml_cuda_cast<dst_t>(rd[j]*scale);
    }
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_xxs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_xxs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_xs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_xs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq2_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq2_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq3_xxs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq3_xxs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq3_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq3_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq1_s(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq1_s(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq1_m(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq1_m(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq4_nl(const void * __restrict__ vx, dst_t * __restrict__ yy, int nb32) {
    const int64_t i = blockIdx.x;

    const int64_t ib = 8*i + threadIdx.x%8;
    if (ib >= nb32) {
        return;
    }

    dequantize_iq4_nl(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_iq4_xs(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_iq4_xs(vx, i, yy + i*QK_K, threadIdx.x);
}

template<typename dst_t>
static __global__ void dequantize_block_mxfp4(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;

    dequantize_mxfp4(vx, i, yy + i*QK_K, threadIdx.x);
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const dim3 num_blocks((ne00 + 2*CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / (2*CUDA_DEQUANTIZE_BLOCK_SIZE), (int)std::min(ne01, (int64_t)65535), (int)std::min(ne0203, (int64_t)65535));
    dequantize_block<qk, qr, dequantize_kernel><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>
        (vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel, typename dst_t>
static void dequantize_block_cont_cuda(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k, cudaStream_t stream) {
    dequantize_block_cuda<qk, qr, dequantize_kernel, dst_t>(vx, y, k, 1, 1, 1, k/qk, k/qk, k/qk, stream);
}

// turbo3/4/5/6 -> f16, a half-warp per 128-value block, 8 values per lane. The generic path above
// reads the centroid table from __constant__ memory with per-thread indices, which serializes;
// here each lane holds a table entry in a register and lookups are warp shuffles.
// turbo5 has 32 centroids (one per lane), turbo6 has 64 (two per lane: c for codes 0-31, c_hi for 32-63).
template <ggml_type type>
static __global__ void k_dequantize_turbo_f16(const void * __restrict__ vx, half * __restrict__ y,
        const uint32_t nblk, const uint3 nbr, const uint3 ne01, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int lane = threadIdx.x;
    const int l    = lane % 16;
    const float c  = type == GGML_TYPE_TURBO3_0 ? TURBO_CENTROIDS_3BIT[lane % 8] :
                     type == GGML_TYPE_TURBO4_0 ? TURBO_CENTROIDS_4BIT[lane % 16] :
                     type == GGML_TYPE_TURBO5_0 ? TURBO5_CENTROIDS[lane % 32] : TURBO6_CENTROIDS[lane % 32];
    [[maybe_unused]] const float c_hi = type == GGML_TYPE_TURBO6_0 ? TURBO6_CENTROIDS[32 + lane % 32] : 0.0f;

    // The loop bound is warp-uniform so every lane reaches the shuffles.
    for (uint32_t w = blockIdx.x*blockDim.y + threadIdx.y; 2*w < nblk; w += gridDim.x*blockDim.y) {
        const uint32_t ib    = 2*w + lane/16;
        const bool     valid = ib < nblk;
        const uint32_t ibc   = valid ? ib : 2*w;

        const uint2 row = fast_div_modulo(ibc, nbr);   // x = row, y = block in row
        const uint2 r1  = fast_div_modulo(row.x, ne01); // x = i02*ne03 part, y = i01
        const uint2 r2  = fast_div_modulo(r1.x, ne02);  // x = i03, y = i02
        const int64_t src = r2.x*s03 + r2.y*s02 + r1.y*s01 + row.y;

        uint32_t qs;       // turbo4/5/6: low 4 bits of element m at bits 4m; turbo3: low 2 bits of element m at bits 2m
        [[maybe_unused]] uint32_t hi = 0; // turbo3: high bit of element m at bit m; turbo5: sign bit m; turbo6: high 2 bits at bits 2m
        float norm;
        if constexpr (type == GGML_TYPE_TURBO3_0) {
            const block_turbo3_0 * b = (const block_turbo3_0 *) vx + src;
            qs   = *(const uint16_t *) (b->qs + 2*l);
            hi   = b->signs[l];
            norm = __half2float(b->norm);
        } else if constexpr (type == GGML_TYPE_TURBO4_0) {
            static_assert(sizeof(block_turbo4_0) == 66, "4-bit turbo4 layout expected");
            const block_turbo4_0 * b = (const block_turbo4_0 *) vx + src;
            qs   = uint32_t(*(const uint16_t *) (b->qs + 4*l)) | (uint32_t(*(const uint16_t *) (b->qs + 4*l + 2)) << 16);
            norm = __half2float(b->norm);
        } else if constexpr (type == GGML_TYPE_TURBO5_0) {
            const block_turbo5_0 * b = (const block_turbo5_0 *) vx + src;
            qs   = uint32_t(*(const uint16_t *) (b->qs + 4*l)) | (uint32_t(*(const uint16_t *) (b->qs + 4*l + 2)) << 16);
            hi   = b->qh[l];
            norm = __half2float(b->norm);
        } else {
            static_assert(type == GGML_TYPE_TURBO6_0, "unsupported turbo type");
            const block_turbo6_0 * b = (const block_turbo6_0 *) vx + src;
            qs   = uint32_t(*(const uint16_t *) (b->qs + 4*l)) | (uint32_t(*(const uint16_t *) (b->qs + 4*l + 2)) << 16);
            hi   = *(const uint16_t *) (b->qh + 2*l);
            norm = __half2float(b->norm);
        }

        half2 out[4];
#pragma unroll
        for (int m = 0; m < 8; m += 2) {
            float v[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                if constexpr (type == GGML_TYPE_TURBO6_0) {
                    // codes 0-31 come from c, 32-63 from c_hi; both shuffles run on every lane
                    const int code = ((qs >> (4*(m + k))) & 0xF) | (((hi >> (2*(m + k))) & 0x3) << 4);
                    const float lo_v = ggml_cuda_shfl(c,    code & 31, 32);
                    const float hi_v = ggml_cuda_shfl(c_hi, code & 31, 32);
                    v[k] = (code < 32 ? lo_v : hi_v) * norm;
                } else {
                    const int idx = type == GGML_TYPE_TURBO3_0 ?
                        ((qs >> (2*(m + k))) & 0x3) | (((hi >> (m + k)) & 1) << 2) :
                        type == GGML_TYPE_TURBO5_0 ?
                        turbo5_sm_to_code((qs >> (4*(m + k))) & 0xF, (hi >> (m + k)) & 1) :
                        (qs >> (4*(m + k))) & 0xF;
                    v[k] = ggml_cuda_shfl(c, idx, 32) * norm;
                }
            }
            out[m/2] = __floats2half2_rn(v[0], v[1]);
        }
        if (valid) {
            *(uint4 *) (y + int64_t(ib)*128 + 8*l) = *(const uint4 *) out;
        }
    }
}

template <ggml_type type>
static void dequantize_turbo_f16_nc_cuda(const void * vx, half * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    GGML_ASSERT(ne00 % 128 == 0);
    const int64_t nbr  = ne00 / 128;
    const int64_t nblk = nbr*ne01*ne02*ne03;
    GGML_ASSERT(nblk < (int64_t(1) << 31));
    const dim3 block_dims(32, 8, 1); // 32 lanes = two blocks, also on 64-wide wavefronts
    const int64_t nwarps  = (nblk + 1) / 2;
    const int64_t nblocks = std::min<int64_t>((nwarps + 7) / 8, 1 << 20);
    k_dequantize_turbo_f16<type><<<nblocks, block_dims, 0, stream>>>(vx, y, uint32_t(nblk),
        init_fastdiv_values(nbr), init_fastdiv_values(ne01), init_fastdiv_values(ne02), s01, s02, s03);
}

template <ggml_type type>
static void dequantize_turbo_f16_cuda(const void * vx, half * y, const int64_t k, cudaStream_t stream) {
    dequantize_turbo_f16_nc_cuda<type>(vx, y, k, 1, 1, 1, k/128, k/128, k/128, stream);
}

// Fast warp-cooperative TQ4_1S dequant: one warp per 32-element block.
// WHT via __shfl_xor_sync — 16× less compute than the per-element generic template.
template <typename dst_t>
static __global__ void k_dequantize_tq4_1s_warp(
        const block_tq4_1s * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t n_elements) {
    const int64_t block_idx = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (block_idx * 32 + lane >= n_elements) return;

    const block_tq4_1s * blk = &vx[block_idx];
    const float d = (lane < 16) ? __half2float(blk->d0) : __half2float(blk->d1);
    const uint8_t idx = (blk->qs[lane / 2] >> ((lane & 1) * 4)) & 0xF;
    float val = TQ4_CENTROIDS_WEIGHT[idx] * d;

    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        float o = ggml_cuda_shfl_xor(val, h);
        val = (lane & h) ? (o - val) : (val + o);
    }
    val *= 0.17677669529663688f * TQ_WEIGHT_SIGNS[lane];

    y[block_idx * 32 + lane] = (dst_t)val;
}

template <typename dst_t>
static void dequantize_tq4_1s_warp_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    GGML_ASSERT(k % 32 == 0);
    const int64_t n_blocks = k / 32;
    const int wpb = 4;
    const dim3 block(32, wpb);
    const dim3 grid((n_blocks + wpb - 1) / wpb);
    k_dequantize_tq4_1s_warp<<<grid, block, 0, stream>>>((const block_tq4_1s *)vx, y, k);
}

// Non-contiguous version for general tensor layouts
template <typename dst_t>
static void dequantize_tq4_1s_warp_nc_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    // For non-contiguous, fall back to generic per-element (rare path)
    dequantize_block_cuda<QK_TQ4_1S, QR_TQ4_1S, dequantize_tq4_1s, dst_t>(vx, y, ne00, ne01, ne02, ne03, s01, s02, s03, stream);
}

// Warp-cooperative TQ3_4S dequant: one 32-lane group per 32-value sub-block, inverse WHT
// through shuffles, as for TQ4_1S above.
template <typename dst_t>
static __global__ void k_dequantize_tq3_4s_warp(
        const block_tq3_4s * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t n_elements) {
    const int64_t sub_idx = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;   // 32-value sub-block
    const int lane = threadIdx.x;
    if (sub_idx * 32 + lane >= n_elements) return;

    const block_tq3_4s * sb = &vx[sub_idx / 4];
    const int sub = (int) (sub_idx % 4);
    const float2 d = tq3_4s_sub_scales(sb, sub);
    const uint8_t * qp = sb->qs + 12*sub + 3*(lane / 8);
    const uint32_t packed = (uint32_t) qp[0] | ((uint32_t) qp[1] << 8) | ((uint32_t) qp[2] << 16);
    float val = TQ3_CENTROIDS_WEIGHT[(packed >> (3 * (lane % 8))) & 7] * (lane < 16 ? d.x : d.y);

    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
        float o = ggml_cuda_shfl_xor(val, h);
        val = (lane & h) ? (o - val) : (val + o);
    }
    val *= 0.17677669529663688f * TQ_WEIGHT_SIGNS[lane];

    y[sub_idx * 32 + lane] = (dst_t)val;
}

template <typename dst_t>
static void dequantize_tq3_4s_warp_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    GGML_ASSERT(k % QK_TQ3_4S == 0);
    const int64_t n_sub = k / 32;
    const int wpb = 4;
    const dim3 block(32, wpb);
    const dim3 grid((n_sub + wpb - 1) / wpb);
    k_dequantize_tq3_4s_warp<<<grid, block, 0, stream>>>((const block_tq3_4s *)vx, y, k);
}

static void dequantize_block_q8_0_f16_cuda(const void * __restrict__ vx, half * __restrict__ y, const int64_t k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    if (k % CUDA_Q8_0_NE_ALIGN == 0) {
        const bool need_check = false;
        dequantize_block_q8_0_f16<need_check, false><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, k, nullptr, 0);
    } else {
        const bool need_check = true;
        dequantize_block_q8_0_f16<need_check, false><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, k, nullptr, 0);
    }
}

// for ne01 contiguous rows of ne00 elements, converts only the rows in rows[0..n_rows) and row 0
static void dequantize_block_q8_0_f16_rows_cuda(const void * vx, half * y, const int64_t ne00, const int64_t ne01,
        const int32_t * rows, const int64_t n_rows, cudaStream_t stream) {
    const int64_t nparts     = (ne00 + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    const int64_t nparts_all = (ne00*ne01 + CUDA_Q8_0_NE_ALIGN - 1) / CUDA_Q8_0_NE_ALIGN;
    // convert all of the data if that needs fewer blocks (not elements), so this never launches more blocks than the full conversion
    // the kernel reads int so a row has to start at a multiple of sizeof(int)
    if ((n_rows + 1)*nparts >= nparts_all || nparts > 65535 || (ne00/QK8_0*sizeof(block_q8_0)) % sizeof(int) != 0) {
        dequantize_block_q8_0_f16_cuda(vx, y, ne00*ne01, stream);
        return;
    }
    const dim3 num_blocks(n_rows + 1, nparts, 1);
    if (ne00 % CUDA_Q8_0_NE_ALIGN == 0) {
        const bool need_check = false;
        dequantize_block_q8_0_f16<need_check, true><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, ne00, rows, n_rows);
    } else {
        const bool need_check = true;
        dequantize_block_q8_0_f16<need_check, true><<<num_blocks, WARP_SIZE, 0, stream>>>(vx, y, ne00, rows, n_rows);
    }
}

template<typename dst_t>
static void dequantize_row_q2_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q2_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q3_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q3_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q4_0_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / 32;
    const int nb = (k + 255) / 256;
    dequantize_block_q4_0<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_q4_1_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / 32;
    const int nb = (k + 255) / 256;
    dequantize_block_q4_1<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_q4_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q4_K<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q5_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q5_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q6_K_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_q6_K<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q6_cr_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK8_CR;
    dequantize_block_q6_cr<<<nb, 64, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q5_cr_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK8_CR;
    dequantize_block_cr<QK5_0, QR5_0, dequantize_q5_0><<<nb, 128, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_q8_cr_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK8_CR;
    dequantize_block_cr<QK8_0, QR8_0, dequantize_q8_0><<<nb, 128, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_xxs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_xxs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_xs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_xs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq2_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq2_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq3_xxs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq3_xxs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq3_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq3_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq1_s_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq1_s<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq4_nl_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb32 = k / QK4_NL;
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_iq4_nl<<<nb, 32, 0, stream>>>(vx, y, nb32);
}

template<typename dst_t>
static void dequantize_row_iq1_m_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = k / QK_K;
    dequantize_block_iq1_m<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_iq4_xs_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_iq4_xs<<<nb, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_mxfp4_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    dequantize_block_mxfp4<<<nb, 32, 0, stream>>>(vx, y);
}

template <typename dst_t>
static __global__ void dequantize_block_nvfp4(
        const void * __restrict__ vx,
        dst_t * __restrict__ yy,
        const int64_t ne) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.y + threadIdx.y;
    const int     tid = threadIdx.x;

    const int64_t base = i * QK_NVFP4;
    if (base >= ne) {
        return;
    }

    const block_nvfp4 * x = (const block_nvfp4 *) vx;
    const block_nvfp4 & xb = x[i];

    const int sub = tid / (QK_NVFP4_SUB / 2);
    const int j = tid % (QK_NVFP4_SUB / 2);

    const float d = ggml_cuda_ue4m3_to_fp32(xb.d[sub]);
    const uint8_t q = xb.qs[sub * (QK_NVFP4_SUB / 2) + j];

    const int64_t y0 = base + sub * QK_NVFP4_SUB + j;
    const int64_t y1 = y0 + QK_NVFP4_SUB / 2;

    yy[y0] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q & 0x0F]);
    yy[y1] = ggml_cuda_cast<dst_t>(d * kvalues_mxfp4[q >> 4]);
}

template <typename dst_t>
static void dequantize_row_nvfp4_cuda(
        const void * vx,
        dst_t * y,
        const int64_t k,
        cudaStream_t stream) {
    GGML_ASSERT(k % QK_NVFP4 == 0);
    const int nb = k / QK_NVFP4;
    dequantize_block_nvfp4<<<(nb + 7)/8, dim3(32, 8), 0, stream>>>(vx, y, k);
}
template <typename src_t, typename dst_t>
static __global__ void convert_unary(
        const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t ne00, const int64_t ne01,
        const int64_t ne0203, const uint3 ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    const int64_t i00 = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i00 >= ne00) {
        return;
    }

    const src_t * x = (const src_t *) vx;

    for (int64_t i01 = blockIdx.y; i01 < ne01; i01 += gridDim.y) {
        for (int64_t i0203 = blockIdx.z; i0203 < ne0203; i0203 += gridDim.z) {
            const uint2 dm = fast_div_modulo((uint32_t)i0203, ne02);
            const int64_t i02 = dm.y;
            const int64_t i03 = dm.x;

            const int64_t ix = i03*s03 + i02*s02 + i01*s01 + i00;
            const int64_t iy = (i0203*ne01 + i01)*ne00 + i00;
            y[iy] = ggml_cuda_cast<dst_t>(x[ix]);
        }
    }
}

template <typename T> struct alignas(sizeof(T)*4) cvt_vec4 { T v[4]; };

// four elements per thread, so a warp moves 512B (RDNA) / 1k (CDNA) per load
template <typename src_t, typename dst_t>
static __global__ void convert_unary_cont_vec4(
        const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k4) {
    const int64_t i = (int64_t)blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k4) {
        return;
    }

    const cvt_vec4<src_t> xv = ((const cvt_vec4<src_t> *) vx)[i];

    cvt_vec4<dst_t> yv;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yv.v[j] = ggml_cuda_cast<dst_t>(xv.v[j]);
    }

    ((cvt_vec4<dst_t> *) y)[i] = yv;
}

template <typename src_t, typename dst_t>
static void convert_unary_cuda(const void * vx, dst_t * y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t s01, const int64_t s02, const int64_t s03, cudaStream_t stream) {
    const int64_t ne0203 = ne02*ne03;
    const uint3 ne02_fdv = init_fastdiv_values(ne02);
    const dim3 num_blocks((ne00 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE, (int)std::min(ne01, (int64_t)65535), (int)std::min(ne0203, (int64_t)65535));
    convert_unary<src_t><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>
        (vx, y, ne00, ne01, ne0203, ne02_fdv, s01, s02, s03);
}

template <typename src_t, typename dst_t>
static void convert_unary_cont_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    if (k % 4 == 0 &&
        (uintptr_t) vx % alignof(cvt_vec4<src_t>) == 0 &&
        (uintptr_t) y  % alignof(cvt_vec4<dst_t>) == 0) {
        const int64_t k4 = k/4;
        const int64_t num_blocks = (k4 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE;
        convert_unary_cont_vec4<src_t, dst_t><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>(vx, y, k4);
        return;
    }

    convert_unary_cuda<src_t>(vx, y, k, 1, 1, 1, k, k, k, stream);
}

to_bf16_cuda_t ggml_get_to_bf16_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_Q5_CR:
            return dequantize_row_q5_cr_cuda;
        case GGML_TYPE_Q6_CR:
            return dequantize_row_q6_cr_cuda;
        case GGML_TYPE_Q8_CR:
            return dequantize_row_q8_cr_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cont_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F32:
            return convert_unary_cont_cuda<float>;
        case GGML_TYPE_F16:
            return convert_unary_cont_cuda<half>;
        default:
            return nullptr;
    }
}

to_fp16_cuda_t ggml_get_to_fp16_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            if (fp16_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
                return dequantize_block_q8_0_f16_cuda;
            }
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_Q5_CR:
            return dequantize_row_q5_cr_cuda;
        case GGML_TYPE_Q6_CR:
            return dequantize_row_q6_cr_cuda;
        case GGML_TYPE_Q8_CR:
            return dequantize_row_q8_cr_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cont_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_TURBO3_0:
            return dequantize_turbo_f16_cuda<GGML_TYPE_TURBO3_0>;
        case GGML_TYPE_TURBO2_0:
            return dequantize_block_cont_cuda<QK_TURBO2, QR_TURBO2, dequantize_turbo2_0>;
        case GGML_TYPE_TURBO4_0:
            return dequantize_turbo_f16_cuda<GGML_TYPE_TURBO4_0>;
        case GGML_TYPE_TURBO6_0:
            return dequantize_turbo_f16_cuda<GGML_TYPE_TURBO6_0>;
        case GGML_TYPE_TURBO5_0:
            return dequantize_turbo_f16_cuda<GGML_TYPE_TURBO5_0>;
        case GGML_TYPE_TQ4_1S:
            return dequantize_tq4_1s_warp_cuda<half>;  // fast warp-cooperative WHT
        case GGML_TYPE_TQ3_1S:
            return dequantize_block_cont_cuda<QK_TQ3_0, QR_TQ3_1S, dequantize_tq3_1s>;
        case GGML_TYPE_TQ3_4S:
            return dequantize_tq3_4s_warp_cuda;
        case GGML_TYPE_F32:
            return convert_unary_cont_cuda<float>;
        case GGML_TYPE_BF16:
            return convert_unary_cont_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp32_cuda_t ggml_get_to_fp32_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_cont_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cont_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cont_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_row_q4_0_cuda;
        case GGML_TYPE_Q4_1:
            return dequantize_row_q4_1_cuda;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cont_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cont_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cont_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_Q2_K:
            return dequantize_row_q2_K_cuda;
        case GGML_TYPE_Q3_K:
            return dequantize_row_q3_K_cuda;
        case GGML_TYPE_Q4_K:
            return dequantize_row_q4_K_cuda;
        case GGML_TYPE_Q5_K:
            return dequantize_row_q5_K_cuda;
        case GGML_TYPE_Q6_K:
            return dequantize_row_q6_K_cuda;
        case GGML_TYPE_Q5_CR:
            return dequantize_row_q5_cr_cuda;
        case GGML_TYPE_Q6_CR:
            return dequantize_row_q6_cr_cuda;
        case GGML_TYPE_Q8_CR:
            return dequantize_row_q8_cr_cuda;
        case GGML_TYPE_IQ2_XXS:
            return dequantize_row_iq2_xxs_cuda;
        case GGML_TYPE_IQ2_XS:
            return dequantize_row_iq2_xs_cuda;
        case GGML_TYPE_IQ2_S:
            return dequantize_row_iq2_s_cuda;
        case GGML_TYPE_IQ3_XXS:
            return dequantize_row_iq3_xxs_cuda;
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_cuda;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_cuda;
        case GGML_TYPE_IQ4_NL:
            return dequantize_row_iq4_nl_cuda;
        case GGML_TYPE_IQ4_XS:
            return dequantize_row_iq4_xs_cuda;
        case GGML_TYPE_IQ3_S:
            return dequantize_row_iq3_s_cuda;
        case GGML_TYPE_MXFP4:
            return dequantize_row_mxfp4_cuda;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_cuda;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cont_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_TURBO3_0:
            return dequantize_block_cont_cuda<QK_TURBO3, QR_TURBO3, dequantize_turbo3_0>;
        case GGML_TYPE_TURBO2_0:
            return dequantize_block_cont_cuda<QK_TURBO2, QR_TURBO2, dequantize_turbo2_0>;
        case GGML_TYPE_TURBO4_0:
            return dequantize_block_cont_cuda<QK_TURBO4, QR_TURBO4, dequantize_turbo4_0>;
        case GGML_TYPE_TURBO6_0:
            return dequantize_block_cont_cuda<QK_TURBO6, QR_TURBO6, dequantize_turbo6_0>;
        case GGML_TYPE_TURBO5_0:
            return dequantize_block_cont_cuda<QK_TURBO5, QR_TURBO5, dequantize_turbo5_0>;
        case GGML_TYPE_TQ4_1S:
            return dequantize_tq4_1s_warp_cuda<float>;  // fast warp-cooperative WHT
        case GGML_TYPE_TQ3_1S:
            return dequantize_block_cont_cuda<QK_TQ3_0, QR_TQ3_1S, dequantize_tq3_1s>;
        case GGML_TYPE_TQ3_4S:
            return dequantize_tq3_4s_warp_cuda;
        case GGML_TYPE_F16:
            return convert_unary_cont_cuda<half>;
        case GGML_TYPE_BF16:
            return convert_unary_cont_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp16_rows_cuda_t ggml_get_to_fp16_rows_cuda(ggml_type type) {
    if (type == GGML_TYPE_Q8_0 && fp16_available(ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return dequantize_block_q8_0_f16_rows_cuda;
    }
    return nullptr;
}

to_fp16_nc_cuda_t ggml_get_to_fp16_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_cuda<float>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_TURBO3_0:
            return dequantize_turbo_f16_nc_cuda<GGML_TYPE_TURBO3_0>;
        case GGML_TYPE_TURBO2_0:
            return dequantize_block_cuda<QK_TURBO2, QR_TURBO2, dequantize_turbo2_0>;
        case GGML_TYPE_TURBO4_0:
            return dequantize_turbo_f16_nc_cuda<GGML_TYPE_TURBO4_0>;
        case GGML_TYPE_TURBO6_0:
            return dequantize_turbo_f16_nc_cuda<GGML_TYPE_TURBO6_0>;
        case GGML_TYPE_TURBO5_0:
            return dequantize_turbo_f16_nc_cuda<GGML_TYPE_TURBO5_0>;
        case GGML_TYPE_TQ4_1S:
            return dequantize_block_cuda<QK_TQ4_1S, QR_TQ4_1S, dequantize_tq4_1s>;
        case GGML_TYPE_TQ3_1S:
            return dequantize_block_cuda<QK_TQ3_0, QR_TQ3_1S, dequantize_tq3_1s>;
        case GGML_TYPE_TQ3_4S:
            return dequantize_block_cuda<QK_TQ3_4S, 1, dequantize_tq3_4s>;
        case GGML_TYPE_BF16:
            return convert_unary_cuda<nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_bf16_nc_cuda_t ggml_get_to_bf16_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_cuda<float, nv_bfloat16>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_F16:
            return convert_unary_cuda<half, nv_bfloat16>;
        default:
            return nullptr;
    }
}

to_fp32_nc_cuda_t ggml_get_to_fp32_nc_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F16:
            return convert_unary_cuda<half, float>;
        case GGML_TYPE_Q1_0:
            return dequantize_block_cuda<QK1_0, QR1_0, dequantize_q1_0>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_cuda<QK2_0, QR2_0, dequantize_q2_0>;
        case GGML_TYPE_TQ1_0:
            return dequantize_block_cuda<QK_K, QR_TQ1_0, dequantize_tq1_0>;
        case GGML_TYPE_TQ2_0:
            return dequantize_block_cuda<QK_K, QR_TQ2_0, dequantize_tq2_0>;
        case GGML_TYPE_Q4_0:
            return dequantize_block_cuda<QK4_0, QR4_0, dequantize_q4_0>;
        case GGML_TYPE_Q4_1:
            return dequantize_block_cuda<QK4_1, QR4_1, dequantize_q4_1>;
        case GGML_TYPE_Q5_0:
            return dequantize_block_cuda<QK5_0, QR5_0, dequantize_q5_0>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_cuda<QK5_1, QR5_1, dequantize_q5_1>;
        case GGML_TYPE_Q8_0:
            return dequantize_block_cuda<QK8_0, QR8_0, dequantize_q8_0>;
        case GGML_TYPE_F8_E4M3:
            return convert_unary_cuda<ggml_fp8_e4m3_t>;
        case GGML_TYPE_TURBO3_0:
            return dequantize_block_cuda<QK_TURBO3, QR_TURBO3, dequantize_turbo3_0>;
        case GGML_TYPE_TURBO2_0:
            return dequantize_block_cuda<QK_TURBO2, QR_TURBO2, dequantize_turbo2_0>;
        case GGML_TYPE_TURBO4_0:
            return dequantize_block_cuda<QK_TURBO4, QR_TURBO4, dequantize_turbo4_0>;
        case GGML_TYPE_TURBO6_0:
            return dequantize_block_cuda<QK_TURBO6, QR_TURBO6, dequantize_turbo6_0>;
        case GGML_TYPE_TURBO5_0:
            return dequantize_block_cuda<QK_TURBO5, QR_TURBO5, dequantize_turbo5_0>;
        case GGML_TYPE_TQ4_1S:
            return dequantize_block_cuda<QK_TQ4_1S, QR_TQ4_1S, dequantize_tq4_1s>;
        case GGML_TYPE_TQ3_1S:
            return dequantize_block_cuda<QK_TQ3_0, QR_TQ3_1S, dequantize_tq3_1s>;
        case GGML_TYPE_TQ3_4S:
            return dequantize_block_cuda<QK_TQ3_4S, 1, dequantize_tq3_4s>;
        case GGML_TYPE_BF16:
            return convert_unary_cuda<nv_bfloat16, float>;
        default:
            return nullptr;
    }
}
