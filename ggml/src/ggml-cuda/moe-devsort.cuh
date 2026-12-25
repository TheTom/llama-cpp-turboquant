#pragma once

#include "common.cuh"

// Device-side expert counting-sort for the large-batch MoE (MUL_MAT_ID) path.
// Replaces the host loop that copies ids to the host, sorts token-slots by expert
// on the CPU (GPU idle), and uploads the result. Produces, entirely on-device:
//   ids_to_sorted   [ne_get_rows]  gather index into src1 for each sorted slot
//   ids_from_sorted [ne_get_rows]  sorted position for each original (token,used) slot
//   tokens_per_expert_dev [ne02]   count per expert (caller D2Hs this for GEMM sizing)
// scratch is caller-provided device scratch of ggml_cuda_moe_sorted_ids_scratch_size()
// int32 elements.
//
// The rows of each expert keep the order of the host loop (by token, then by used slot),
// so the result is the same on every run and identical to GGML_MOE_HOST_ROUTE=1.
//
// ids layout matches the host reader: expert = *(int32_t*)(ids + i12*ids_nb1 + iex*ids_nb0).
//
// Up to GGML_CUDA_MOE_DEVSORT_MAX_EXPERTS experts (one count per expert in shared memory);
// the caller takes the host loop above that.
#define GGML_CUDA_MOE_DEVSORT_MAX_EXPERTS 8192

void ggml_cuda_moe_build_sorted_ids(
    const void * ids, int ne12, int n_expert_used, int ne02, int ne11,
    size_t ids_nb0, size_t ids_nb1,
    int32_t * ids_to_sorted, int32_t * ids_from_sorted,
    int32_t * tokens_per_expert_dev,
    int32_t * scratch,
    cudaStream_t stream);

// Number of int32 elements of scratch that ggml_cuda_moe_build_sorted_ids needs.
size_t ggml_cuda_moe_sorted_ids_scratch_size(int ne12, int n_expert_used, int ne02);

// Point the skipped slots (id -1) at the zero row that follows the sorted rows.
// ggml_cuda_moe_build_sorted_ids leaves them untouched, since a skipped slot has no
// expert to sort into. ne_sorted is the number of sorted rows, the zero row index.
void ggml_cuda_moe_mark_skipped_ids(
    const void * ids, int ne12, int n_expert_used,
    size_t ids_nb0, size_t ids_nb1,
    int32_t * ids_from_sorted, int ne_sorted,
    cudaStream_t stream);
