#include "llama-moe-cache-backend.h"

#include "../ggml/src/ggml-backend-moe-cache.h"

#include "llama-model.h"
#include "llama-impl.h"

#include <algorithm>

// Probe the provider that owns the model's backends; fall back to the
// thread's active provider (first registered).
static ggml_moe_cache_api llama_moe_cache_backend_api(const std::vector<ggml_backend_t> & backends) {
    ggml_moe_cache_api api = ggml_moe_cache_active();
    for (ggml_backend_t backend : backends) {
        if (!backend) {
            continue;
        }
        const ggml_moe_cache_api owned =
            ggml_moe_cache_get(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)));
        if (owned.owner) {
            api = owned;
            break;
        }
    }
    return api;
}

static bool llama_model_has_cacheable_moe_weights(const llama_model &                 model,
                                                  llama_moe_cache_mode                mode,
                                                  size_t                              budget_mib,
                                                  const std::vector<ggml_backend_t> & backends) {
    const ggml_moe_cache_api api = llama_moe_cache_backend_api(backends);

    if (mode == LLAMA_MOE_CACHE_MODE_OFF) {
        LLAMA_LOG_INFO("%s: MoE cache disabled (mode=off)\n", __func__);
        return false;
    }
    if (!api.query_config || !api.query_device || !api.query_shape) {
        LLAMA_LOG_INFO("%s: MoE cache disabled (no provider registered)\n", __func__);
        return false;
    }

    ggml_moe_cache_config config    = {};
    const int             automatic = mode == LLAMA_MOE_CACHE_MODE_UNSPECIFIED ? -1 : mode == LLAMA_MOE_CACHE_MODE_AUTO;
    if (!api.query_config(automatic, budget_mib, &config)) {
        LLAMA_LOG_INFO("%s: MoE cache disabled (provider query_config returned false)\n", __func__);
        return false;
    }

    std::vector<int32_t> physical_devices;
    size_t               min_expert_bytes = 0;
    for (ggml_backend_t backend : backends) {
        if (!backend) {
            continue;
        }
        ggml_moe_cache_device_caps caps = {};
        if (!api.query_device(ggml_backend_get_device(backend), &config, &caps) ||
            std::find(physical_devices.begin(), physical_devices.end(), caps.physical_device) !=
                physical_devices.end()) {
            continue;
        }
        physical_devices.push_back(caps.physical_device);
        min_expert_bytes = std::max(min_expert_bytes, caps.min_expert_bytes);
    }
    if ((int) physical_devices.size() < config.min_devices) {
        LLAMA_LOG_INFO("%s: MoE cache disabled (eligible devices=%d, need=%d, min_cc=%d)\n", __func__,
                       (int) physical_devices.size(), config.min_devices, config.min_compute_capability);
        return false;
    }

    size_t largest_expert_bytes = 0;
    for (const auto & entry : model.tensors_by_name) {
        const std::string & name   = entry.first;
        const ggml_tensor * tensor = entry.second;
        if (!tensor || (name.find("_exps") == std::string::npos &&
                        name.find("_chexps") == std::string::npos) ||
            ggml_n_dims(tensor) != 3 || tensor->ne[0] <= 0 ||
            tensor->ne[1] <= 0 || tensor->ne[2] <= 0) {
            continue;
        }
        largest_expert_bytes = std::max(largest_expert_bytes, tensor->nb[2]);
        if (tensor->nb[2] < min_expert_bytes) {
            continue;
        }

        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        if (!buffer || !ggml_backend_buffer_is_host(buffer) ||
            ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            continue;
        }

        ggml_moe_cache_shape_caps shape = {};
        if (api.query_shape(tensor->type, tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->nb[2], &shape)) {
            const size_t slab_bytes = std::max(shape.pool_bytes, config.minimum_slab_bytes);
            if (config.budget_bytes > 0 &&
                (shape.scratch_bytes > config.budget_bytes || slab_bytes > config.budget_bytes - shape.scratch_bytes)) {
                continue;
            }
            return true;
        }
    }
    LLAMA_LOG_INFO("%s: MoE cache disabled (no cacheable expert tensors found; largest expert slab=%zu KiB, minimum=%zu KiB)\n",
            __func__, largest_expert_bytes >> 10, min_expert_bytes >> 10);
    return false;
}

int llama_moe_cache_backend_mode(const llama_model &                 model,
                                 llama_moe_cache_mode                mode,
                                 size_t                              budget_mib,
                                 const std::vector<ggml_backend_t> & backends) {
    if (!llama_model_has_cacheable_moe_weights(model, mode, budget_mib, backends)) {
        return GGML_MOE_CACHE_MODE_OFF;
    }
    return (int) mode;
}

const char * llama_moe_cache_backend_mode_name(llama_moe_cache_mode mode) {
    switch (mode) {
        case LLAMA_MOE_CACHE_MODE_OFF:
            return "off";
        case LLAMA_MOE_CACHE_MODE_AUTO:
            return "auto";
        case LLAMA_MOE_CACHE_MODE_ON:
            return "on";
        case LLAMA_MOE_CACHE_MODE_UNSPECIFIED:
            return "provider";
    }
    return "provider";
}
