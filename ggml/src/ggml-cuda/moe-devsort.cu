#include "moe-devsort.cuh"

// Threads per block of the per-slot kernels. The within-block rank is a loop over the
// block's slots in shared memory, so this also bounds that loop. 128 was the fastest of
// 64/128/256 overall on gfx90a, gfx1030 and gfx1100.
#define MOE_DEVSORT_TPB 128
// Block shape of k_moe_block_scan: SCAN_EX experts side by side (coalesced reads of a
// row of per-block counts), SCAN_CH chunks of the per-block counts of each expert.
#define MOE_DEVSORT_SCAN_EX 32
#define MOE_DEVSORT_SCAN_CH 32
#define MOE_DEVSORT_SCAN_NT (MOE_DEVSORT_SCAN_EX * MOE_DEVSORT_SCAN_CH)

static_assert(MOE_DEVSORT_TPB % 4 == 0, "k_moe_block_rank reads the block's experts 4 at a time");

static int moe_devsort_n_blocks(int n_slots) {
    return (n_slots + MOE_DEVSORT_TPB - 1) / MOE_DEVSORT_TPB;
}

size_t ggml_cuda_moe_sorted_ids_scratch_size(int ne12, int n_expert_used, int ne02) {
    // offsets [ne02] + per-block counts [n_blocks*ne02] + a block counter
    return (size_t) ne02 * (1 + moe_devsort_n_blocks(ne12 * n_expert_used)) + 1;
}

static __device__ __forceinline__ int moe_slot_expert(const char * __restrict__ ids, int slot, int n_used, int n_experts,
                                                      size_t nb0, size_t nb1) {
    const int i12 = slot / n_used;
    const int iex = slot % n_used;
    const int e = *(const int32_t *)(ids + (size_t)i12 * nb1 + (size_t)iex * nb0);
    // A malformed expert index is dropped: a device-side out-of-bounds write is far worse
    // than the host path's (release-stripped) assert. Well-formed ids never trip this.
    return (e >= 0 && e < n_experts) ? e : -1;
}

// One thread per (token, used) slot. Ranks each slot among the earlier slots of its
// block that go to the same expert, and stores the rank in from_sorted (the scatter
// adds the offsets later). Every block writes its count for every expert (0 for the
// ones it does not use), so the counts need no zeroing first. Ranking by slot index,
// instead of taking positions from an atomic counter, fixes the order of the rows
// within an expert: it is the order of the host loop, so the per-expert GEMM sees the
// same columns on every run.
static __global__ void __launch_bounds__(MOE_DEVSORT_TPB)
k_moe_block_rank(const char * __restrict__ ids, int n_slots, int n_used, int n_experts,
                 size_t nb0, size_t nb1,
                 int32_t * __restrict__ blk_count, int32_t * __restrict__ from_sorted,
                 int32_t * __restrict__ n_done) {
    __shared__ int4 s_e4[MOE_DEVSORT_TPB / 4];
    extern __shared__ int32_t s_cnt[]; // [n_experts]
    int * s_e = (int *) s_e4;

    const int tid  = threadIdx.x;
    const int slot = blockIdx.x * MOE_DEVSORT_TPB + tid;
    const int e    = slot < n_slots ? moe_slot_expert(ids, slot, n_used, n_experts, nb0, nb1) : -1;
    s_e[tid] = e;
    for (int i = tid; i < n_experts; i += MOE_DEVSORT_TPB) {
        s_cnt[i] = 0;
    }
    if (blockIdx.x == 0 && tid == 0) {
        *n_done = 0; // for k_moe_block_scan, which runs after this kernel
    }
    __syncthreads();

    if (e >= 0) {
        int before = 0;
        int total  = 0;
#pragma unroll 8
        for (int t4 = 0; t4 < MOE_DEVSORT_TPB / 4; t4++) {
            const int4 v = s_e4[t4];
            const int  t = 4 * t4;
            before += (v.x == e && t + 0 < tid) + (v.y == e && t + 1 < tid)
                    + (v.z == e && t + 2 < tid) + (v.w == e && t + 3 < tid);
            total  += (v.x == e) + (v.y == e) + (v.z == e) + (v.w == e);
        }
        from_sorted[slot] = before;
        if (before == 0) {
            s_cnt[e] = total;
        }
    }
    __syncthreads();

    for (int i = tid; i < n_experts; i += MOE_DEVSORT_TPB) {
        blk_count[(size_t) blockIdx.x * n_experts + i] = s_cnt[i];
    }
}

// Exclusive prefix sum of in[0, n) into out, by one block of MOE_DEVSORT_SCAN_NT threads.
static __device__ void moe_block_excl_scan(const volatile int32_t * in, int32_t * __restrict__ out, int n) {
    __shared__ int32_t s[MOE_DEVSORT_SCAN_NT];
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int32_t carry = 0;
    for (int base = 0; base < n; base += MOE_DEVSORT_SCAN_NT) {
        const int32_t v = base + tid < n ? in[base + tid] : 0;
        s[tid] = v;
        __syncthreads();
        for (int off = 1; off < MOE_DEVSORT_SCAN_NT; off <<= 1) {
            const int32_t t = tid >= off ? s[tid - off] : 0;
            __syncthreads();
            s[tid] += t;
            __syncthreads();
        }
        if (base + tid < n) {
            out[base + tid] = carry + s[tid] - v;
        }
        carry += s[MOE_DEVSORT_SCAN_NT - 1];
        __syncthreads();
    }
}

// Block (SCAN_EX, SCAN_CH), one column of threads per expert. Turns each expert's
// per-block counts into exclusive offsets of the blocks within the expert, and writes
// the expert's total. The last block to finish then scans the totals into the experts'
// offsets. tpe is volatile: the totals are written by every block and read by the last
// one, and the fence orders the stores but does not by itself make them visible to the
// other blocks.
static __global__ void __launch_bounds__(MOE_DEVSORT_SCAN_NT)
k_moe_block_scan(int32_t * __restrict__ blk_count, int n_blocks, int n_experts,
                 volatile int32_t * __restrict__ tpe, int32_t * __restrict__ offsets, int32_t * __restrict__ n_done) {
    __shared__ int32_t s_sum[MOE_DEVSORT_SCAN_CH][MOE_DEVSORT_SCAN_EX + 1];
    __shared__ bool    s_last;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int e  = blockIdx.x * MOE_DEVSORT_SCAN_EX + tx;
    const int per = (n_blocks + MOE_DEVSORT_SCAN_CH - 1) / MOE_DEVSORT_SCAN_CH;
    const int b0  = min(ty * per, n_blocks);
    const int b1  = min(b0 + per, n_blocks);

    int32_t sum = 0;
    if (e < n_experts) {
        for (int b = b0; b < b1; b++) {
            sum += blk_count[(size_t) b * n_experts + e];
        }
    }
    s_sum[ty][tx] = sum;
    __syncthreads();

    if (e < n_experts) {
        int32_t acc = 0;
        for (int c = 0; c < ty; c++) {
            acc += s_sum[c][tx];
        }
        for (int b = b0; b < b1; b++) {
            const size_t  i = (size_t) b * n_experts + e;
            const int32_t c = blk_count[i];
            blk_count[i] = acc;
            acc += c;
        }
        if (ty == MOE_DEVSORT_SCAN_CH - 1) {
            tpe[e] = acc;
        }
    }

    // last block done: the totals of all experts are written
    __threadfence();
    __syncthreads();
    if (tx == 0 && ty == 0) {
        s_last = atomicAdd(n_done, 1) == (int) gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last) {
        return;
    }
    __threadfence();
    moe_block_excl_scan(tpe, offsets, n_experts);
}

// One thread per (token, used) slot, same grid as k_moe_block_rank: place each slot at
// its expert's offset + its block's offset within the expert + its rank in the block.
static __global__ void k_moe_scatter(const char * __restrict__ ids, int n_slots, int n_used, int ne11, int n_experts,
                                     size_t nb0, size_t nb1,
                                     const int32_t * __restrict__ offsets, const int32_t * __restrict__ blk_off,
                                     int32_t * __restrict__ to_sorted, int32_t * __restrict__ from_sorted) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n_slots) return;
    const int e = moe_slot_expert(ids, slot, n_used, n_experts, nb0, nb1);
    if (e < 0) return;
    const int i12 = slot / n_used;
    const int iex = slot % n_used;
    const int pos = offsets[e] + blk_off[(size_t) blockIdx.x * n_experts + e] + from_sorted[slot];
    to_sorted[pos]    = i12 * ne11 + (iex % ne11);  // matches host: i12*ne11 + iex%ne11
    from_sorted[slot] = pos;
}

void ggml_cuda_moe_build_sorted_ids(
        const void * ids, int ne12, int n_expert_used, int ne02, int ne11,
        size_t ids_nb0, size_t ids_nb1,
        int32_t * ids_to_sorted, int32_t * ids_from_sorted,
        int32_t * tokens_per_expert_dev,
        int32_t * scratch,
        cudaStream_t stream) {
    const int n_slots  = ne12 * n_expert_used;
    const int n_blocks = moe_devsort_n_blocks(n_slots);

    int32_t * offsets   = scratch;
    int32_t * blk_count = scratch + ne02;
    int32_t * n_done    = blk_count + (size_t) n_blocks * ne02;

    // k_moe_block_rank keeps one count per expert in shared memory
    GGML_ASSERT(ne02 <= GGML_CUDA_MOE_DEVSORT_MAX_EXPERTS);

    k_moe_block_rank<<<n_blocks, MOE_DEVSORT_TPB, ne02 * sizeof(int32_t), stream>>>(
        (const char *)ids, n_slots, n_expert_used, ne02, ids_nb0, ids_nb1, blk_count, ids_from_sorted, n_done);

    const dim3 scan_grid((ne02 + MOE_DEVSORT_SCAN_EX - 1) / MOE_DEVSORT_SCAN_EX);
    const dim3 scan_block(MOE_DEVSORT_SCAN_EX, MOE_DEVSORT_SCAN_CH);
    k_moe_block_scan<<<scan_grid, scan_block, 0, stream>>>(
        blk_count, n_blocks, ne02, tokens_per_expert_dev, offsets, n_done);

    k_moe_scatter<<<n_blocks, MOE_DEVSORT_TPB, 0, stream>>>(
        (const char *)ids, n_slots, n_expert_used, ne11, ne02, ids_nb0, ids_nb1,
        offsets, blk_count, ids_to_sorted, ids_from_sorted);

    CUDA_CHECK(cudaGetLastError());
}

// One thread per (token, used) slot: a skipped slot (id -1) has no expert to sort into,
// so it takes the zero row that follows the sorted rows.
static __global__ void k_moe_mark_skipped(const char * __restrict__ ids, int n_slots, int n_used,
                                          size_t nb0, size_t nb1, int32_t ne_sorted,
                                          int32_t * __restrict__ from_sorted) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n_slots) return;
    const int i12 = slot / n_used;
    const int iex = slot % n_used;
    const int e = *(const int32_t *)(ids + (size_t)i12 * nb1 + (size_t)iex * nb0);
    if (e < 0) {
        from_sorted[slot] = ne_sorted;
    }
}

void ggml_cuda_moe_mark_skipped_ids(
        const void * ids, int ne12, int n_expert_used,
        size_t ids_nb0, size_t ids_nb1,
        int32_t * ids_from_sorted, int ne_sorted,
        cudaStream_t stream) {
    const int n_slots = ne12 * n_expert_used;
    const int TPB = 256;
    const dim3 g_slots((n_slots + TPB - 1) / TPB);

    k_moe_mark_skipped<<<g_slots, TPB, 0, stream>>>(
        (const char *)ids, n_slots, n_expert_used, ids_nb0, ids_nb1, ne_sorted, ids_from_sorted);

    CUDA_CHECK(cudaGetLastError());
}
