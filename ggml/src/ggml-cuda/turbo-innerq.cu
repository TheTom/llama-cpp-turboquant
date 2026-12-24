#include "turbo-innerq.cuh"

// Host-side shared state for InnerQ cross-TU communication
static bool  g_innerq_finalized = false;
static float g_innerq_scale_inv_host[INNERQ_MAX_CHANNELS];

void turbo_innerq_publish(const float * scale_inv, int group_size) {
    for (int i = 0; i < INNERQ_MAX_CHANNELS; i++) {
        g_innerq_scale_inv_host[i] = i < group_size ? scale_inv[i] : 1.0f;
    }
    g_innerq_finalized = true;
}

const float * turbo_innerq_get_scale_inv(void) {
    return g_innerq_finalized ? g_innerq_scale_inv_host : nullptr;
}
