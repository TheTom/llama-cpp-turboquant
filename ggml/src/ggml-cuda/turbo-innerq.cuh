#pragma once

#include "common.cuh"

// TurboQuant InnerQ per-channel equalization - cross-TU shared state
// The host-side state lives in turbo-innerq.cu; device-side state is per-TU
// in turbo-quant.cuh (only set-rows.cu needs device access).

#define INNERQ_MAX_CHANNELS 128

// Called from set-rows.cu after InnerQ finalization to publish scale_inv
void turbo_innerq_publish(const float * scale_inv, int group_size);

// Called from ggml-cuda.cu before a CUDA graph is captured or replayed: the calibration
// check of set_rows cannot touch the device while its stream is capturing.
// stream: the compute stream of the context, its pending work is waited for
void ggml_cuda_turbo_innerq_poll(cudaStream_t stream);

// Calibrated scale_inv (INNERQ_MAX_CHANNELS floats), nullptr until calibration is final
const float * turbo_innerq_get_scale_inv(void);
