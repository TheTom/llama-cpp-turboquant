#pragma once

// TurboQuant InnerQ per-channel equalization - cross-TU shared state
// The host-side state lives in turbo-innerq.cu; device-side state is per-TU
// in turbo-quant.cuh (only set-rows.cu needs device access).

#define INNERQ_MAX_CHANNELS 128

// Called from set-rows.cu after InnerQ finalization to publish scale_inv
void turbo_innerq_publish(const float * scale_inv, int group_size);

// Calibrated scale_inv (INNERQ_MAX_CHANNELS floats), nullptr until calibration is final
const float * turbo_innerq_get_scale_inv(void);
