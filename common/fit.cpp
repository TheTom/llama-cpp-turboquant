#include "fit.h"

#include "common.h"
#include "json.h"
#include "llama-cpp.h"
#include "log.h"

#include "../ggml/src/ggml-backend-moe-cache.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <stdexcept>
#include <cinttypes>
#include <set>
#include <string>
#include <regex>
#include <vector>

// this enum is only used in llama_params_fit_impl but needs to be defined outside of it to fix a Windows compilation issue
// enum to identify part of a layer for distributing its tensors:
enum common_layer_fraction_t {
    LAYER_FRACTION_NONE = 0, // nothing
    LAYER_FRACTION_ATTN = 1, // attention
    LAYER_FRACTION_UP   = 2, // attention + up
    LAYER_FRACTION_GATE = 3, // attention + up + gate
    LAYER_FRACTION_MOE  = 4, // everything but sparse MoE weights
};

class common_params_fit_exception : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

const char * common_moe_cache_tensor_override_pattern() {
    return "blk\\.\\d+\\.ffn_(up|down|gate_up|gate)_(ch|)exps";
}

std::vector<int64_t> common_fit_llama_cache_reserve(
        size_t cache_bytes,
        const std::vector<float> & tensor_split,
        const std::vector<int64_t> & free_bytes,
        const std::vector<bool> & can_cache) {
    const size_t nd = can_cache.size();

    std::vector<int64_t> reserve(nd, 0);
    if (cache_bytes == 0 || nd == 0) {
        return reserve;
    }

    // the runtime splits the buffer by the tensor split when it is set, by the free memory otherwise
    bool split_by_free = tensor_split.size() < nd;
    if (!split_by_free) {
        split_by_free = true;
        for (size_t id = 0; id < nd; id++) {
            if (tensor_split[id] != 0.0f) {
                split_by_free = false;
                break;
            }
        }
    }

    double sum = 0.0;
    for (size_t id = 0; id < nd; id++) {
        if (!can_cache[id]) {
            continue;
        }
        sum += split_by_free ? (double) free_bytes[id] : (double) tensor_split[id];
    }
    if (sum <= 0.0) {
        return reserve;
    }

    for (size_t id = 0; id < nd; id++) {
        if (!can_cache[id]) {
            continue;
        }
        const double share = (split_by_free ? (double) free_bytes[id] : (double) tensor_split[id]) / sum;
        reserve[id] = (int64_t) (cache_bytes * share);
    }

    return reserve;
}

std::vector<llama_model_tensor_buft_override> common_fit_candidate_overrides(
        const llama_model_tensor_buft_override * user_overrides,
        size_t n_user_overrides,
        const std::vector<std::string> & fit_patterns) {
    std::vector<llama_model_tensor_buft_override> overrides(
        n_user_overrides + fit_patterns.size() + 1, {nullptr, nullptr});

    for (size_t i = 0; i < n_user_overrides; i++) {
        overrides[i] = user_overrides[i];
    }
    for (size_t i = 0; i < fit_patterns.size(); i++) {
        overrides[n_user_overrides + i] = {fit_patterns[i].c_str(), ggml_backend_cpu_buffer_type()};
    }

    return overrides;
}

std::string common_fit_params_args(
        const llama_model_params & mparams,
        const llama_context_params & cparams,
        size_t llama_cache_size,
        const common_moe_cache_params & moe_cache) {
    std::string args = string_format("-c %" PRIu32 " -ngl %" PRIi32, cparams.n_ctx, mparams.n_gpu_layers);

    if (llama_cache_size > 0) {
        args += string_format(" --moe-cache-mib %zu", llama_cache_size/(1024*1024));
    }

    if (moe_cache.fit_selected) {
        if (moe_cache.budget_mib > 0) {
            args += string_format(" --moe-cache %zu", moe_cache.budget_mib);
        } else {
            args += string_format(" --moe-cache %s", moe_cache.mode == COMMON_MOE_CACHE_MODE_AUTO ? "auto" : "on");
        }
    }

    // the repack policy is not tied to the MoE cache: the fit can turn it off for any placement
    if (!mparams.use_extra_bufts) {
        args += " --no-repack";
    }

    // the tensor split has to be printed whenever a device has a share, even when only the first one
    // has it: the placement depends on it. the trailing zeros are dropped, the parser fills them
    // with zero again.
    if (mparams.tensor_split != nullptr) {
        size_t nd = 0;
        for (size_t id = 0; id < llama_max_devices(); id++) {
            if (mparams.tensor_split[id] != 0.0f) {
                nd = id + 1;
            }
        }
        if (nd > 0) {
            args += " -ts ";
            for (size_t id = 0; id < nd; id++) {
                if (id > 0) {
                    args += ",";
                }
                // the split can be fractional: truncating it to an integer changes the placement
                args += string_format("%.9g", (double) mparams.tensor_split[id]);
            }
        }
    }

    if (mparams.tensor_buft_overrides != nullptr) {
        const size_t ntbo = llama_max_tensor_buft_overrides();
        std::string overrides;
        for (size_t itbo = 0; itbo < ntbo && mparams.tensor_buft_overrides[itbo].pattern != nullptr; itbo++) {
            if (itbo > 0) {
                overrides += ",";
            }
            overrides += string_format("%s=%s", mparams.tensor_buft_overrides[itbo].pattern,
                    ggml_backend_buft_name(mparams.tensor_buft_overrides[itbo].buft));
        }
        if (!overrides.empty()) {
            args += " -ot \"" + overrides + "\"";
        }
    }

    return args;
}

struct common_moe_cache_fit_pool {
    ggml_type type = GGML_TYPE_COUNT;
    size_t expert_size = 0;
    size_t pool_bytes = 0;
    size_t tensor_bytes = 0;
    size_t scratch_bytes = 0;
};

common_moe_cache_fit_result common_moe_cache_plan_fit(
        const std::vector<common_moe_cache_fit_device_input> & device_inputs,
        const std::vector<common_moe_cache_fit_shape_input> & shapes,
        size_t reserve_bytes,
        size_t budget_bytes,
        int min_devices,
        size_t minimum_slab_bytes) {
    common_moe_cache_fit_result result;

    for (const common_moe_cache_fit_device_input & input : device_inputs) {
        if (input.physical_device < 0 || input.free_bytes < 0 || input.used_bytes > INT64_MAX) {
            result.reason = "device memory accounting overflowed";
            LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
            return result;
        }

        size_t device_index = result.devices.size();
        for (size_t candidate = 0; candidate < result.devices.size(); candidate++) {
            if (result.devices[candidate].physical_device == input.physical_device) {
                device_index = candidate;
                break;
            }
        }
        if (device_index == result.devices.size()) {
            common_moe_cache_fit_device device;
            device.physical_device = input.physical_device;
            device.compute_capability = input.compute_capability;
            device.free_bytes = input.free_bytes;
            result.devices.push_back(device);
        }

        common_moe_cache_fit_device & device = result.devices[device_index];
        device.free_bytes = std::min(device.free_bytes, input.free_bytes);
        device.compute_capability = std::min(device.compute_capability, input.compute_capability);
        if ((int64_t)input.used_bytes > INT64_MAX - device.used_bytes) {
            result.reason = "device memory accounting overflowed";
            LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
            return result;
        }
        device.used_bytes += (int64_t)input.used_bytes;
    }
    if (result.devices.empty()) {
        result.reason = "no selected device satisfies the cache hardware policy";
        LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
        return result;
    }

    for (common_moe_cache_fit_device & device : result.devices) {
        const int64_t projected_free = device.free_bytes - device.used_bytes;
        if (projected_free <= 0 || (uint64_t)projected_free <= reserve_bytes) {
            continue;
        }
        device.cache_bytes = (size_t)projected_free - reserve_bytes;
        if (budget_bytes > 0) {
            device.cache_bytes = std::min(device.cache_bytes, budget_bytes);
        }
    }

    std::vector<common_moe_cache_fit_pool> pools;
    for (const common_moe_cache_fit_shape_input & shape : shapes) {
        if (shape.tensor_bytes == 0 || shape.tensor_bytes > SIZE_MAX - result.expert_bytes) {
            result.reason = "the routed expert tensor inventory overflowed";
            LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
            return result;
        }
        result.expert_bytes += shape.tensor_bytes;
        if (!shape.cacheable) {
            continue;
        }
        bool found = false;
        for (common_moe_cache_fit_pool & pool : pools) {
            if (pool.type == shape.type && pool.expert_size == shape.expert_size) {
                pool.pool_bytes = std::max(pool.pool_bytes, shape.pool_bytes);
                pool.tensor_bytes += shape.tensor_bytes;
                pool.scratch_bytes = std::max(pool.scratch_bytes, shape.scratch_bytes);
                found = true;
                break;
            }
        }
        if (!found) {
            pools.push_back({shape.type, shape.expert_size, shape.pool_bytes,
                    shape.tensor_bytes, shape.scratch_bytes});
        }
    }

    size_t scratch_bytes = 0;
    size_t supported_bytes = 0;
    for (const common_moe_cache_fit_pool & pool : pools) {
        if (pool.tensor_bytes < pool.pool_bytes) {
            continue;
        }
        supported_bytes += pool.tensor_bytes;
        scratch_bytes = std::max(scratch_bytes, pool.scratch_bytes);
    }
    if (supported_bytes == 0) {
        result.reason = "no routed expert shape is cacheable";
        LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
        return result;
    }
    if (supported_bytes != result.expert_bytes) {
        result.reason = "some routed expert weights would remain permanently uncached";
        LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
        return result;
    }

    size_t minimum_pool_bytes = 0;
    for (const common_moe_cache_fit_pool & pool : pools) {
        if (pool.tensor_bytes < pool.pool_bytes) {
            continue;
        }
        if (pool.pool_bytes > SIZE_MAX - minimum_pool_bytes) {
            result.reason = "the minimum cache pool inventory overflowed";
            return result;
        }
        minimum_pool_bytes += pool.pool_bytes;
    }
    minimum_pool_bytes = std::max(minimum_pool_bytes, minimum_slab_bytes);
    if (minimum_pool_bytes > SIZE_MAX - scratch_bytes) {
        result.reason = "the minimum cache pool inventory overflowed";
        return result;
    }
    result.minimum_device_bytes = scratch_bytes + minimum_pool_bytes;

    int useful_devices = 0;
    for (const common_moe_cache_fit_device & device : result.devices) {
        if (device.cache_bytes < result.minimum_device_bytes) {
            continue;
        }
        useful_devices++;
        if (device.cache_bytes > SIZE_MAX - result.cache_bytes) {
            result.cache_bytes = SIZE_MAX;
        } else {
            result.cache_bytes += device.cache_bytes;
        }
    }
    if (useful_devices < min_devices) {
        result.reason = "too few devices can hold the minimum expert pools";
        LOG_INF("%s: MoE cache fit: %s (useful=%d, min=%d, min_device_bytes=%zu MiB)\n", __func__,
                result.reason.c_str(), useful_devices, min_devices,
                result.minimum_device_bytes >> 20);
        return result;
    }

    result.feasible = true;
    result.reason = "cache pools are feasible";
    return result;
}

static common_moe_cache_fit_result common_moe_cache_evaluate_fit(
        const common_moe_cache_params * params,
        const std::vector<llama_moe_tensor_info> & tensors,
        const std::vector<ggml_backend_dev_t> & devices,
        const std::vector<llama_device_memory_data> & memory,
        const std::vector<int64_t> & margins) {
    common_moe_cache_fit_result result;
    if (!params || params->mode == COMMON_MOE_CACHE_MODE_OFF) {
        result.reason = "disabled";
        return result;
    }
    // Probe the provider that owns the fitted devices; fall back to the
    // thread's active provider (first registered) when no device is given.
    ggml_moe_cache_api api = ggml_moe_cache_active();
    if (!devices.empty()) {
        const ggml_moe_cache_api owned =
            ggml_moe_cache_get(ggml_backend_dev_backend_reg(devices[0]));
        if (owned.owner) {
            api = owned;
        }
    }
    if (!api.query_config || !api.query_device || !api.query_shape) {
        result.reason = "no cache provider is loaded";
        LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
        return result;
    }

    int automatic = -1;
    if (params->mode_explicit) {
        automatic = params->mode == COMMON_MOE_CACHE_MODE_AUTO ? 1 : 0;
    }
    ggml_moe_cache_config config = {};
    if (!api.query_config(automatic, params->budget_mib, &config)) {
        result.reason = "the cache provider is disabled";
        LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
        return result;
    }
    if (tensors.empty()) {
        result.reason = "the model has no routed expert weight tensors";
        LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
        return result;
    }
    if (memory.size() != devices.size() + 1 || margins.size() != devices.size()) {
        result.reason = "the fitted device inventory changed";
        LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
        return result;
    }

    std::vector<common_moe_cache_fit_device_input> device_inputs;
    size_t min_expert_bytes = 0;
    for (size_t index = 0; index < devices.size(); index++) {
        ggml_moe_cache_device_caps caps = {};
        if (!api.query_device(devices[index], &config, &caps)) {
            continue;
        }
        if (margins[index] < 0 || memory[index].free < margins[index]) {
            result.reason = "the fitted device margin exceeds free memory";
            LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
            return result;
        }
        device_inputs.push_back({caps.physical_device, caps.compute_capability,
                memory[index].free - margins[index], memory[index].mb.total()});
        min_expert_bytes = std::max(min_expert_bytes, caps.min_expert_bytes);
    }

    std::vector<common_moe_cache_fit_shape_input> shape_inputs;
    shape_inputs.reserve(tensors.size());
    for (const llama_moe_tensor_info & tensor : tensors) {
        if (tensor.n_expert <= 0 || tensor.expert_size == 0 ||
            (uint64_t)tensor.n_expert > SIZE_MAX / tensor.expert_size) {
            result.reason = "the model has an invalid routed expert tensor size";
            LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
            return result;
        }
        const size_t tensor_bytes = (size_t)tensor.n_expert * tensor.expert_size;
        ggml_moe_cache_shape_caps caps = {};
        const bool cacheable = tensor.expert_size >= min_expert_bytes &&
            api.query_shape(tensor.type, tensor.n_input, tensor.n_output,
                    tensor.n_expert, tensor.expert_size, &caps);
        shape_inputs.push_back({tensor.type, tensor.expert_size, tensor_bytes,
                caps.scratch_bytes, caps.pool_bytes, cacheable});
    }

    return common_moe_cache_plan_fit(
            device_inputs, shape_inputs, config.reserve_bytes, config.budget_bytes,
            config.min_devices, config.minimum_slab_bytes);
}

// RAII: send llama logs below min_level to the debug log
struct common_fit_log_scope {
    common_fit_log_scope(ggml_log_level min_level) : min_level(min_level) {
        llama_log_get(&original_logger.callback, &original_logger.user_data);
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            const common_fit_log_scope * self = (const common_fit_log_scope *) user_data;
            const ggml_log_level level_eff = level >= self->min_level ? level : GGML_LOG_LEVEL_DEBUG;
            self->original_logger.callback(level_eff, text, self->original_logger.user_data);
        }, this);
    }

    ~common_fit_log_scope() {
        llama_log_set(original_logger.callback, original_logger.user_data);
    }

    common_fit_log_scope(const common_fit_log_scope &) = delete;
    common_fit_log_scope & operator=(const common_fit_log_scope &) = delete;

private:
    struct {
        ggml_log_callback callback;
        void * user_data;
    } original_logger;
    ggml_log_level min_level;
};

static std::vector<llama_device_memory_data> common_get_device_memory_data_impl(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_ngl_skip,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level,
        std::vector<llama_moe_tensor_info> * moe_tensors = nullptr) {
    common_fit_log_scope log_scope(log_level);

    llama_model_params mparams_copy = *mparams;
    mparams_copy.no_alloc  = true;
    mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model * model = common_model_load(paths_model, mparams_copy);
    if (model == nullptr) {
        throw std::runtime_error("failed to load model");
    }

    if (moe_tensors) {
        const size_t count = llama_model_get_moe_tensor_info(model, nullptr, 0);
        moe_tensors->resize(count);
        const size_t written = llama_model_get_moe_tensor_info(model, moe_tensors->data(), moe_tensors->size());
        GGML_ASSERT(written == count);
    }

    llama_context * ctx = llama_init_from_model(model, *cparams);
    if (ctx == nullptr) {
        llama_model_free(model);
        throw std::runtime_error("failed to create llama_context from model");
    }

    const size_t nd = llama_model_n_devices(model);
    std::vector<llama_device_memory_data> ret(nd + 1);

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx);

    for (const auto & [buft, mb] : memory_breakdown) {
        if (ggml_backend_buft_is_host(buft)) {
            ret.back().mb.model   += mb.model;
            ret.back().mb.context += mb.context;
            ret.back().mb.compute += mb.compute;
            continue;
        }

        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            continue;
        }
        for (size_t i = 0; i < nd; i++) {
            if (dev == llama_model_get_device(model, i)) {
                ret[i].mb.model   += mb.model;
                ret[i].mb.context += mb.context;
                ret[i].mb.compute += mb.compute;
                break;
            }
        }
    }

    {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error("no CPU backend found");
        }
        size_t free;
        size_t total;
        ggml_backend_dev_memory(cpu_dev, &free, &total);
        ret.back().free  = free;
        ret.back().total = total;
    }
    for (size_t i = 0; i < nd; i++) {
        ggml_backend_dev_t dev = llama_model_get_device(model, i);

        size_t free;
        size_t total;
        ggml_backend_dev_memory(dev, &free, &total);

        // Some non-GPU accelerator backends, such as BLAS, report 0/0 and rely on
        // the host-memory fallback. For GPU-like backends, keep 0/0 so --fit does
        // not assign anything to a device with an unknown memory budget.
        if (free == 0 && total == 0) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                LOG_WRN("%s: device %s did not report memory; --fit will not use it\n",
                        __func__, ggml_backend_dev_name(dev));
            } else {
                free  = ret.back().free;
                total = ret.back().total;
            }
        }
        ret[i].free  = free;
        ret[i].total = total;
    }

    devs.clear();
    for (int i = 0; i < llama_model_n_devices(model); i++) {
        devs.push_back(llama_model_get_device(model, i));
    }

    hp_ngl         = llama_model_n_layer(model);
    if (mparams->load_mtp) {
        hp_ngl    += llama_model_n_layer_nextn(model);
    }
    // without MTP the NextN layers hold no weights but the model loader still counts them for n_gpu_layers
    hp_ngl_skip    = mparams->load_mtp ? 0 : llama_model_n_layer_nextn(model);
    hp_n_ctx_train = llama_model_n_ctx_train(model);
    hp_n_expert    = llama_model_n_expert(model);

    common_memory_breakdown_print(ctx);

    llama_free(ctx);
    llama_model_free(model);

    return ret;
}

std::vector<common_memory_breakdown_row> common_fit_measure(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        uint32_t * n_ctx_train,
        uint32_t * n_ctx,
        ggml_log_level log_level) {
    common_fit_log_scope log_scope(log_level);

    llama_model_params mparams_copy = *mparams;
    mparams_copy.no_alloc  = true;
    mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model_ptr model(common_model_load(paths_model, mparams_copy));
    if (!model) {
        throw std::runtime_error("failed to load model");
    }

    llama_context_ptr ctx(llama_init_from_model(model.get(), *cparams));
    if (!ctx) {
        throw std::runtime_error("failed to create llama_context from model");
    }

    if (n_ctx_train) {
        *n_ctx_train = llama_model_n_ctx_train(model.get());
    }
    if (n_ctx) {
        *n_ctx = llama_n_ctx(ctx.get());
    }

    return common_memory_breakdown_rows(ctx.get());
}

common_memory_reports common_measure_memory(common_params & params) {
    const ggml_log_level log_level = params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR;
    const std::vector<std::string> paths_model = params.model.get_paths();

    common_memory_reports res;

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    // max: what --fit picks now, no-op with -fit off
    {
        auto mparams_fit = mparams;
        auto cparams_fit = cparams;
        common_fit_apply(params, mparams_fit, cparams_fit);
        res.info_max = common_fit_measure(paths_model, &mparams_fit, &cparams_fit, &res.n_ctx_train, &res.n_ctx_max, log_level);
    }

    // min: the smallest context --fit may pick (--fit only changes n_ctx when it is 0)
    uint32_t n_ctx_min = cparams.n_ctx;
    if (n_ctx_min == 0 && params.fit_params) {
        const uint32_t n_streams = cparams.kv_unified ? 1 : std::max<uint32_t>(1, cparams.n_seq_max);
        // -c 0 sets fit_params_min_ctx to UINT32_MAX, cap at n_ctx_train like --fit
        n_ctx_min = (uint32_t) std::min<uint64_t>(
            uint64_t(params.fit_params_min_ctx) * n_streams,
            uint64_t(res.n_ctx_train) * n_streams);
    }
    if (n_ctx_min == 0 || n_ctx_min >= res.n_ctx_max) {
        // nothing to reduce, or -fit off with the trained context
        res.n_ctx_min = res.n_ctx_max;
        res.info_min  = res.info_max;
    } else {
        cparams.n_ctx = n_ctx_min;
        res.info_min  = common_fit_measure(paths_model, &mparams, &cparams, nullptr, &res.n_ctx_min, log_level);
    }

    return res;
}

common_device_memory_data_vec common_get_device_memory_data(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_ngl_skip,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level) {
    std::vector<llama_device_memory_data> impl = common_get_device_memory_data_impl(
            paths_model, mparams, cparams, devs, hp_ngl, hp_ngl_skip, hp_n_ctx_train, hp_n_expert, log_level);

    common_device_memory_data_vec ret(impl.size());
    for (size_t i = 0; i < impl.size(); i++) {
        ret[i].total   = impl[i].total;
        ret[i].free    = impl[i].free;
        ret[i].model   = impl[i].mb.model;
        ret[i].context = impl[i].mb.context;
        ret[i].compute = impl[i].mb.compute;
    }
    return ret;
}

static void common_params_fit_impl(
        const std::vector<std::string> & paths_model, struct llama_model_params * mparams, struct llama_context_params * cparams,
        float * tensor_split, struct llama_model_tensor_buft_override * tensor_buft_overrides,
        common_moe_cache_params * moe_cache, size_t * margins_s, uint32_t n_ctx_min, const common_fit_extra_model * extra, enum ggml_log_level log_level) {
    if (mparams->split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        throw common_params_fit_exception("llama_params_fit is not implemented for SPLIT_MODE_TENSOR, abort");
    }
    constexpr int64_t MiB = 1024*1024;
    typedef std::vector<llama_device_memory_data> dmds_t;
    const llama_model_params default_mparams = llama_model_default_params();

    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nsk = 0; // number of skipped NextN layers, counted by the model loader but not by hp_ngl
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert

    std::vector<llama_moe_tensor_info> moe_tensors; // routed expert weight tensors of the model

    if (moe_cache) {
        moe_cache->fit_selected = false;
    }

    // the llama-layer MoE cache copies the hot experts into a device buffer, the fit has to leave room for it
    const size_t llama_cache_size = moe_cache ? moe_cache->llama_layer_size : 0;

    // the probes must not create the cache: it would take the device memory that the fit is planning for.
    // the cache is reserved in the margins instead
    const size_t cparams_cache_size = cparams->moe_cache_size;
    cparams->moe_cache_size = 0;

    // restore what was changed when the fit returns
    struct fit_scope {
        llama_context_params * cparams;
        size_t cparams_cache_size;
        ~fit_scope() {
            cparams->moe_cache_size = cparams_cache_size;
        }
    } fit_scope { cparams, cparams_cache_size };

    // with non-unified kv, we need to take into account n_streams
    // for example, if memory can hold more than model's trained context size, we must extend the n_ctx to hold enough n_streams
    const uint32_t n_streams  = cparams->kv_unified ? 1 : std::max<uint32_t>(1, cparams->n_seq_max);
    const bool     n_ctx_auto = cparams->n_ctx == 0;

    dmds_t   dmds_extra;       // memory of the extra model, laid out on the devices of the main model
    uint32_t n_ctx_extra = 0;  // context that memory was measured at

    // the extra model competes for the same memory as the main model, add it to every measurement
    // its memory is measured again whenever the context it follows changes
    auto add_extra_memory = [&](dmds_t & dmds) {
        if (extra == nullptr) {
            return;
        }

        if (dmds_extra.empty() || n_ctx_extra != cparams->n_ctx) {
            std::vector<ggml_backend_dev_t> devs_extra;
            uint32_t ngl_extra = 0;
            uint32_t nsk_extra = 0;
            uint32_t nct_extra = 0;
            uint32_t nex_extra = 0;

            extra->cparams->n_ctx = cparams->n_ctx;

            LOG_TRC("%s: getting device memory data for the extra model at a context size of %" PRIu32 ":\n",
                __func__, cparams->n_ctx);

            dmds_t measured;
            try {
                measured = common_get_device_memory_data_impl(
                    extra->paths_model, extra->mparams, extra->cparams, devs_extra, ngl_extra, nsk_extra, nct_extra, nex_extra, log_level);
            } catch (const std::runtime_error & e) {
                // the extra model is optional, fit the main model alone rather than giving up
                LOG_WRN("%s: failed to measure the memory of the extra model, fitting without it: %s\n", __func__, e.what());
                dmds_extra = dmds_t(devs.size() + 1);
                n_ctx_extra = cparams->n_ctx;
                return;
            }

            dmds_extra = dmds_t(devs.size() + 1);
            dmds_extra.back().mb = measured.back().mb;
            for (size_t je = 0; je < devs_extra.size(); je++) {
                for (size_t id = 0; id < devs.size(); id++) {
                    if (devs_extra[je] == devs[id]) {
                        dmds_extra[id].mb.model   += measured[je].mb.model;
                        dmds_extra[id].mb.context += measured[je].mb.context;
                        dmds_extra[id].mb.compute += measured[je].mb.compute;
                        break;
                    }
                }
            }
            if (extra->shares_model) {
                for (llama_device_memory_data & dmd : dmds_extra) {
                    dmd.mb.model = 0;
                }
            }

            n_ctx_extra = cparams->n_ctx;
        }

        for (size_t id = 0; id < dmds.size(); id++) {
            dmds[id].mb.model   += dmds_extra[id].mb.model;
            dmds[id].mb.context += dmds_extra[id].mb.context;
            dmds[id].mb.compute += dmds_extra[id].mb.compute;
        }
    };

    // step 1: get data for default parameters and check whether any changes are necessary in the first place

    LOG_TRC("%s: getting device memory data for initial parameters:\n", __func__);
    dmds_t dmds_full = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level, &moe_tensors);

    // saturate instead of overflowing, this also preserves the UINT32_MAX sentinel of n_ctx_min:
    const uint32_t n_ctx_max       = (uint32_t) std::min<uint64_t>(uint64_t(hp_nct)    * n_streams, UINT32_MAX);
    const uint32_t n_ctx_min_total = (uint32_t) std::min<uint64_t>(uint64_t(n_ctx_min) * n_streams, UINT32_MAX);

    // llama_context would use only hp_nct in total for n_ctx == 0, resolve the context before measuring anything else:
    if (n_ctx_auto) {
        cparams->n_ctx = n_ctx_max;
        if (n_streams > 1) {
            LOG_TRC("%s: context size unset and KV cache not unified -> using %" PRIu32 " for %" PRIu32 " sequences:\n",
                __func__, n_ctx_max, n_streams);
            dmds_full = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
        }
    }
    add_extra_memory(dmds_full);

    const size_t nd = devs.size(); // number of devices

    auto log_stock_fit = [&] {
        if (moe_cache && moe_cache->mode != COMMON_MOE_CACHE_MODE_OFF &&
            !moe_tensors.empty() &&
            (!mparams->tensor_buft_overrides || !mparams->tensor_buft_overrides[0].pattern)) {
            LOG_INF("%s: MoE cache fit kept stock placement because the complete model already meets the fit targets\n", __func__);
        }
    };

    std::vector<int64_t> margins; // this function uses int64_t rather than size_t for memory sizes to more conveniently handle deficits
    margins.reserve(nd);
    if (nd == 0) {
        margins.push_back(margins_s[0]);
    } else {
        for (size_t id = 0; id < nd; id++) {
            margins.push_back(margins_s[id]);
        }
    }

    // the user's own tensor buffer overrides are kept, the fit's own overrides are appended after them.
    // The fit used to refuse to run at all when the user had set any, which silently disabled it: the
    // refusal is caught as a warning and the pre-fit parameters are restored, so the model loads with
    // everything on the device.
    //
    // That matters for the qwen4 arch, which needs
    // "-ot per_layer_token_embd=CPU" to keep the 10.7 GiB PLE n-gram table
    // in host RAM. With the fit disabled by that override, the 35B-A3B
    // model loads with its whole trunk on the card, the card goes to
    // 99.7% and the compute buffer has nowhere to go.
    const size_t ntbo = llama_max_tensor_buft_overrides();

    size_t n_user_tbo = 0;
    if (mparams->tensor_buft_overrides) {
        while (mparams->tensor_buft_overrides[n_user_tbo].pattern != nullptr) {
            n_user_tbo++;
            if (n_user_tbo + 1 >= ntbo) {
                throw common_params_fit_exception("not enough tensor buffer override slots for the user's overrides, abort");
            }
        }
        for (size_t i = 0; i < n_user_tbo; i++) {
            tensor_buft_overrides[i] = mparams->tensor_buft_overrides[i];
        }
    }

    // do the user's own overrides move the routed experts to the host? then the cache can hold them on
    // every device that has a layer, and the fit has to reserve the cache there
    const bool user_experts_in_host = [&]() {
        static const std::vector<std::string> expert_names = {
            "blk.0.ffn_up_exps.weight",      "blk.0.ffn_down_exps.weight",
            "blk.0.ffn_gate_exps.weight",    "blk.0.ffn_gate_up_exps.weight",
            "blk.0.ffn_chexps.weight",       "blk.0.ffn_gate_chexps.weight",
        };

        for (size_t itbo = 0; itbo < n_user_tbo; itbo++) {
            const char * pattern = tensor_buft_overrides[itbo].pattern;
            if (pattern == nullptr || tensor_buft_overrides[itbo].buft != ggml_backend_cpu_buffer_type()) {
                continue;
            }
            try {
                const std::regex re(pattern);
                for (const std::string & name : expert_names) {
                    if (std::regex_search(name, re)) {
                        return true;
                    }
                }
            } catch (const std::regex_error &) {
                // an invalid pattern matches nothing
            }
        }

        return false;
    }();

    // the llama-layer cache takes a device buffer. the fit has to leave room for it on the devices
    // that will hold it, which depends on the placement: the cache is split among the devices that
    // have a layer with all of its experts in host memory, by the tensor split when it is set and
    // by the free memory otherwise (src/llama-moe-cache.cpp). the reserve is computed per placement,
    // in cache_reserve() below.

    std::vector<std::string> dev_names;
    {
        dev_names.reserve(nd);
        size_t max_length = 0;
        for (const auto & dev : devs) {
            std::string name = ggml_backend_dev_name(dev);
            name += " (";
            name += ggml_backend_dev_description(dev);
            name += ")";
            dev_names.push_back(name);
            max_length = std::max(max_length, name.length());
        }
        for (std::string & dn : dev_names) {
            dn.insert(dn.end(), max_length - dn.length(), ' ');
        }
    }

    int64_t sum_free            = 0;
    int64_t sum_projected_free  = 0;
    int64_t sum_projected_used  = 0;
    int64_t sum_projected_model = 0;
    std::vector<int64_t> projected_free_per_device;
    projected_free_per_device.reserve(nd);

    // the cache reserve of the stock placement: with the user's own overrides the experts can be in
    // host memory on any device that gets a layer. the fit does not know the layer distribution of
    // the automatic split, so it reserves the cache on every device the split gives a share to.
    std::vector<int64_t> stock_cache_reserve(nd, 0);
    if (llama_cache_size > 0 && user_experts_in_host) {
        std::vector<float>  split(llama_max_devices(), 0.0f);
        std::vector<int64_t> free(nd, 0);
        for (size_t id = 0; id < llama_max_devices(); id++) {
            if (mparams->tensor_split) {
                split[id] = mparams->tensor_split[id];
            }
        }
        for (size_t id = 0; id < nd; id++) {
            free[id] = dmds_full[id].free;
        }
        stock_cache_reserve = common_fit_llama_cache_reserve(
                llama_cache_size, split, free, std::vector<bool>(nd, true));
    }

    if (nd == 0) {
        sum_projected_used = dmds_full.back().mb.total();
        sum_free           = dmds_full.back().total;
        sum_projected_free = sum_free - sum_projected_used;
        LOG_TRC("%s: projected to use %" PRId64 " MiB of host memory vs. %" PRId64 " MiB of total host memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
        if (sum_projected_free >= margins[0]) {
            LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of system memory, no changes needed\n",
                __func__, sum_projected_free/MiB, margins[0]/MiB);
            log_stock_fit();
            return;
        }
    } else {
        if (nd > 1) {
            LOG_TRC("%s: projected memory use with initial parameters [MiB]:\n", __func__);
        }
        for (size_t id = 0; id < nd; id++) {
            const llama_device_memory_data & dmd = dmds_full[id];

            const int64_t projected_used = dmd.mb.total();
            const int64_t projected_free = dmd.free - projected_used;
            projected_free_per_device.push_back(projected_free);

            sum_free            += dmd.free;
            sum_projected_used  += projected_used;
            sum_projected_free  += projected_free;
            sum_projected_model += dmd.mb.model;

            if (nd > 1) {
                LOG_TRC("%s:   - %s: %6" PRId64 " total, %6" PRId64 " used, %6" PRId64 " free vs. target of %6" PRId64 "\n",
                    __func__, dev_names[id].c_str(), dmd.total/MiB, projected_used/MiB, projected_free/MiB, margins[id]/MiB);
            }
        }
        assert(sum_free >= 0 && sum_projected_used >= 0);
        LOG_TRC("%s: projected to use %" PRId64 " MiB of device memory vs. %" PRId64 " MiB of free device memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
        if (nd == 1) {
            if (projected_free_per_device[0] >= margins[0] + stock_cache_reserve[0]) {
                LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of free device memory, no changes needed\n",
                    __func__, projected_free_per_device[0]/MiB, (margins[0] + stock_cache_reserve[0])/MiB);
                log_stock_fit();
                return;
            }
        } else {
            bool changes_needed = false;
            for (size_t id = 0; id < nd; id++) {
                if (projected_free_per_device[id] < margins[id] + stock_cache_reserve[id]) {
                    changes_needed = true;
                    break;
                }
            }
            if (!changes_needed) {
                LOG_TRC("%s: targets for free memory can be met on all devices, no changes needed\n", __func__);
                log_stock_fit();
                return;
            }
        }
    }

    // step 2: try reducing memory use by reducing the context size

    {
        int64_t global_surplus = sum_projected_free;
        if (nd == 0) {
            global_surplus -= margins[0];
        } else {
            for (size_t id = 0; id < nd; id++) {
                global_surplus -= margins[id];
            }
        }
        if (global_surplus < 0) {
            if (nd <= 1) {
                LOG_TRC("%s: cannot meet free memory target of %" PRId64 " MiB, need to reduce device memory by %" PRId64 " MiB\n",
                    __func__, margins[0]/MiB, -global_surplus/MiB);
            } else {
                LOG_TRC(
                    "%s: cannot meet free memory targets on all devices, need to use %" PRId64 " MiB less in total\n",
                    __func__, -global_surplus/MiB);
            }
            if (n_ctx_auto) {
                if (n_ctx_max > n_ctx_min_total) {
                    int64_t sum_used_target = sum_free;
                    if (nd == 0) {
                        sum_used_target -= margins[0];
                    } else {
                        for (size_t id = 0; id < nd; id++) {
                            sum_used_target -= margins[id];
                        }
                    }
                    if (nd > 1) {
                        // for multiple devices we need to be more conservative in terms of how much context we think can fit:
                        //   - for dense models only whole layers can be assigned to devices
                        //   - for MoE models only whole tensors can be assigned to devices, which we estimate to be <= 1/3 of a layer
                        //   - on average we expect a waste of 0.5 layers/tensors per device
                        //   - use slightly more than the expected average for nd devices to be safe
                        const int64_t model_per_layer = sum_projected_model / std::min(uint32_t(mparams->n_gpu_layers), hp_ngl);
                        sum_used_target -= (nd + 1) * model_per_layer / (hp_nex == 0 ? 2 : 6);
                    }

                    int64_t sum_projected_used_min_ctx = 0;
                    cparams->n_ctx = n_ctx_min_total;
                    dmds_t dmds_min_ctx = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
                    add_extra_memory(dmds_min_ctx);
                    if (nd == 0) {
                        sum_projected_used_min_ctx = dmds_min_ctx.back().mb.total();
                    } else {
                        for (size_t id = 0; id < nd; id++) {
                            sum_projected_used_min_ctx += dmds_min_ctx[id].mb.total();
                        }
                    }
                    if (sum_used_target > sum_projected_used_min_ctx) {
                        // linear interpolation between minimum and maximum context size:
                        cparams->n_ctx += (n_ctx_max - n_ctx_min_total) * (sum_used_target - sum_projected_used_min_ctx)
                            / (sum_projected_used - sum_projected_used_min_ctx);
                        // round down context for CUDA backend, keep it divisible by the number of streams:
                        const uint32_t align = 256 * n_streams;
                        cparams->n_ctx = std::max(cparams->n_ctx - cparams->n_ctx % align, n_ctx_min_total);

                        const int64_t bytes_per_ctx = (sum_projected_used - sum_projected_used_min_ctx) / (n_ctx_max - n_ctx_min_total);
                        const int64_t memory_reduction = (n_ctx_max - cparams->n_ctx) * bytes_per_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                        if (nd <= 1) {
                            LOG_TRC("%s: entire model can be fit by reducing context\n", __func__);
                            return;
                        }
                        LOG_TRC("%s: entire model should be fit across devices by reducing context\n", __func__);
                    } else {
                        const int64_t memory_reduction = sum_projected_used - sum_projected_used_min_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                    }
                } else {
                    if (n_ctx_min == UINT32_MAX) {
                        LOG_TRC("%s: user has requested full context size of %" PRIu32 " -> no change\n", __func__, n_ctx_max);
                    } else {
                        LOG_TRC("%s: default model context size is %" PRIu32 " which is <= the min. context size of %" PRIu32 " -> no change\n",
                            __func__, n_ctx_max, n_ctx_min_total);
                    }
                }
            } else {
                LOG_TRC("%s: context size set by user to %" PRIu32 " -> no change\n", __func__, cparams->n_ctx);
            }
        }
    }
    if (nd == 0) {
        throw common_params_fit_exception("was unable to fit model into system memory by reducing context, abort");
    }

    if (mparams->n_gpu_layers != default_mparams.n_gpu_layers) {
        throw common_params_fit_exception("n_gpu_layers already set by user to " + std::to_string(mparams->n_gpu_layers) + ", abort");
    }
    if (nd > 1) {
        if (!tensor_split) {
            throw common_params_fit_exception("did not provide a buffer to write the tensor_split to, abort");
        }
        if (mparams->tensor_split) {
            for (size_t id = 0; id < nd; id++) {
                if (mparams->tensor_split[id] != 0.0f) {
                    throw common_params_fit_exception("model_params::tensor_split already set by user, abort");
                }
            }
        }
        if (mparams->split_mode == LLAMA_SPLIT_MODE_ROW) {
            throw common_params_fit_exception("changing weight allocation for LLAMA_SPLIT_MODE_ROW not implemented, abort");
        }
    }
    if (!tensor_buft_overrides) {
        throw common_params_fit_exception("did not provide buffer to set tensor_buft_overrides, abort");
    }

    // The user's own tensor buffer overrides come first, the fit's overflow
    // overrides are appended after them. The fit used to refuse to run at
    // all when the user had set any, which silently disabled it: the
    // refusal is caught as a warning and the pre-fit parameters are
    // restored, so the model loads with everything on the device.
    //
    // That matters for the qwen4 arch, which needs
    // "-ot per_layer_token_embd=CPU" to keep the 10.7 GiB PLE n-gram table
    // in host RAM. With the fit disabled by that override, the 35B-A3B
    // model loads with its whole trunk on the card, the card goes to
    // 99.7% and the compute buffer has nowhere to go.

    // step 3: iteratively fill the back to front with "dense" layers
    //   - for a dense model simply fill full layers, giving each device a contiguous slice of the model
    //   - for a MoE model, same as dense model but with all MoE tensors in system memory

    // utility function that returns a static C string matching the tensors for a specific layer index and layer fraction:
    auto get_overflow_pattern = [&](const size_t il, const common_layer_fraction_t lf) -> const char * {
        constexpr size_t n_strings = 1000;
        if (il >= n_strings) {
            throw std::runtime_error("at most " + std::to_string(n_strings) + " model layers are supported");
        }
        switch (lf) {
            case LAYER_FRACTION_ATTN: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|up|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_UP: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_GATE: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_down.*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_MOE: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(up|down|gate_up|gate)_(ch|)exps";
                }
                return patterns[il].c_str();
            }
            default:
                GGML_ABORT("fatal error");
        }
    };

    struct ngl_t {
        uint32_t n_layer = 0; // number of total layers
        uint32_t n_part  = 0; // number of partial layers, <= n_layer

        // for the first partial layer varying parts can overflow, all further layers use LAYER_FRACTION_MOE:
        common_layer_fraction_t overflow_type = LAYER_FRACTION_MOE;

        uint32_t n_full() const {
            assert(n_layer >= n_part);
            return n_layer - n_part;
        }
    };

    // utility function to set n_gpu_layers and tensor_split
    auto set_ngl_tensor_split_tbo = [&](
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts,
            llama_model_params & mparams) {
        mparams.n_gpu_layers = 0;
        for (size_t id = 0; id < nd; id++) {
            mparams.n_gpu_layers += ngl_per_device[id].n_layer;
            if (nd > 1) {
                tensor_split[id] = ngl_per_device[id].n_layer;
            }
        }
        assert(uint32_t(mparams.n_gpu_layers) <= hp_ngl + 1);
        uint32_t il0 = hp_ngl + 1 - mparams.n_gpu_layers; // start index for tensor buft overrides

        // the skipped NextN layers come right before the output layer, put them on the same device as the output layer
        // so that the layers assigned by the model loader match the layers above
        if (hp_nsk > 0 && mparams.n_gpu_layers > 0) {
            mparams.n_gpu_layers += hp_nsk;
            if (nd > 1) {
                // the last devices have no layers if not even the output layer fits
                size_t id_last = nd - 1;
                while (ngl_per_device[id_last].n_layer == 0) {
                    id_last--;
                }
                tensor_split[id_last] += hp_nsk;
            }
        }

        mparams.tensor_split = tensor_split;

        size_t itbo = n_user_tbo;
        for (size_t id = 0; id < nd; id++) {
            il0 += ngl_per_device[id].n_full();
            for (uint32_t il = il0; il < il0 + ngl_per_device[id].n_part; il++) {
                if (itbo + 1 >= ntbo) {
                    tensor_buft_overrides[itbo].pattern = nullptr;
                    tensor_buft_overrides[itbo].buft    = nullptr;
                    itbo++;
                    mparams.tensor_buft_overrides = tensor_buft_overrides;
                    throw common_params_fit_exception("llama_max_tensor_buft_overrides() == "
                        + std::to_string(ntbo) + " is insufficient for model");
                }
                tensor_buft_overrides[itbo].pattern = get_overflow_pattern(il, il == il0 ? ngl_per_device[id].overflow_type : LAYER_FRACTION_MOE);
                tensor_buft_overrides[itbo].buft = il == il0 ? overflow_bufts[id] : ggml_backend_cpu_buffer_type();
                itbo++;
            }
            il0 += ngl_per_device[id].n_part;
        }
        tensor_buft_overrides[itbo].pattern = nullptr;
        tensor_buft_overrides[itbo].buft    = nullptr;
        itbo++;
        mparams.tensor_buft_overrides = tensor_buft_overrides;
    };

    // utility function that returns the memory use per device for given numbers of layers per device
    auto get_memory_for_layers = [&](
            const char * func_name,
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts) -> std::vector<int64_t> {
        llama_model_params mparams_copy = *mparams;
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, mparams_copy);

        dmds_t dmd_nl = common_get_device_memory_data_impl(
            paths_model, &mparams_copy, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
        add_extra_memory(dmd_nl);

        LOG_TRC("%s: memory for test allocation by device:\n", func_name);
        for (size_t id = 0; id < nd; id++) {
            const ngl_t & n = ngl_per_device[id];
            LOG_TRC(
                "%s: id=%zu, n_layer=%2" PRIu32 ", n_part=%2" PRIu32 ", overflow_type=%d, mem=%6" PRId64 " MiB\n",
                func_name, id, n.n_layer, n.n_part, int(n.overflow_type), dmd_nl[id].mb.total()/MiB);
        }

        std::vector<int64_t> ret;
        ret.reserve(nd);
        for (size_t id = 0; id < nd; id++) {
            ret.push_back(dmd_nl[id].mb.total());
        }
        return ret;
    };

    auto set_cache_layer_split = [&](const std::vector<uint32_t> & layers,
            llama_model_params & candidate, float * split,
            llama_model_tensor_buft_override * overrides) {
        GGML_ASSERT(layers.size() == nd);
        std::fill(split, split + llama_max_devices(), 0.0f);
        candidate.n_gpu_layers = 0;
        for (size_t id = 0; id < nd; id++) {
            if ((uint64_t)candidate.n_gpu_layers + layers[id] > INT32_MAX) {
                throw std::runtime_error("cache candidate layer count overflowed");
            }
            candidate.n_gpu_layers += layers[id];
            if (nd > 1) {
                split[id] = layers[id];
            }
        }
        // the skipped NextN layers follow the output layer, keep them on the same device
        if (hp_nsk > 0 && candidate.n_gpu_layers > 0) {
            candidate.n_gpu_layers += hp_nsk;
            if (nd > 1) {
                size_t id_last = nd - 1;
                while (layers[id_last] == 0) {
                    id_last--;
                }
                split[id_last] += hp_nsk;
            }
        }
        candidate.tensor_split = split;
        // the user's own overrides come first, the fit's after them
        for (size_t i = 0; i < n_user_tbo; i++) {
            overrides[i] = tensor_buft_overrides[i];
        }
        overrides[n_user_tbo]     = {common_moe_cache_tensor_override_pattern(), ggml_backend_cpu_buffer_type()};
        overrides[n_user_tbo + 1] = {nullptr, nullptr};
        candidate.tensor_buft_overrides = overrides;
        candidate.use_extra_bufts = false;
    };

    std::vector<int64_t> free_bytes(nd); // the free memory the cache split falls back to
    for (size_t id = 0; id < nd; id++) {
        free_bytes[id] = dmds_full[id].free;
    }

    // the bytes the llama-layer cache takes on each device for a placement:
    // the cache holds the experts of the layers that keep all of their experts in host memory, on the
    // device the layer is assigned to. the further partial layers of a device overflow with
    // LAYER_FRACTION_MOE, so their experts are in host memory, the first one only when it overflows
    // with LAYER_FRACTION_MOE as well.
    auto cache_reserve = [&](const std::vector<ngl_t> & ngl_per_device) {
        std::vector<bool> can_cache(nd, false);
        for (size_t id = 0; id < nd; id++) {
            if (ngl_per_device[id].n_layer == 0) {
                continue;
            }
            if (user_experts_in_host) {
                // the user's own overrides can put the experts of any layer in host memory
                can_cache[id] = true;
                continue;
            }
            if (ngl_per_device[id].n_part > 0 &&
                (ngl_per_device[id].overflow_type == LAYER_FRACTION_MOE || ngl_per_device[id].n_part > 1)) {
                can_cache[id] = true;
            }
        }

        std::vector<float> split(nd, 0.0f);
        for (size_t id = 0; id < nd; id++) {
            split[id] = (float) ngl_per_device[id].n_layer;
        }

        return common_fit_llama_cache_reserve(llama_cache_size, split, free_bytes, can_cache);
    };

    // the cache candidates keep all the routed experts in host memory, so every device that holds a
    // layer can cache them
    auto cache_candidate_reserve = [&](const std::vector<uint32_t> & layers) {
        std::vector<bool> can_cache(nd, false);
        std::vector<float> split(nd, 0.0f);
        for (size_t id = 0; id < nd; id++) {
            can_cache[id] = layers[id] > 0;
            split[id]     = (float) layers[id];
        }

        return common_fit_llama_cache_reserve(llama_cache_size, split, free_bytes, can_cache);
    };

    auto get_cache_candidate_memory = [&](const std::vector<uint32_t> & layers,
            dmds_t & candidate_memory) {
        LOG_TRC("%s: cache candidate: %zu layers\n", __func__, layers.size());
        std::vector<float> candidate_split(llama_max_devices(), 0.0f);
        std::vector<llama_model_tensor_buft_override> candidate_overrides(ntbo, {nullptr, nullptr});
        llama_model_params candidate = *mparams;
        set_cache_layer_split(layers, candidate, candidate_split.data(), candidate_overrides.data());

        std::vector<ggml_backend_dev_t> candidate_devs;
        uint32_t candidate_ngl = 0;
        uint32_t candidate_nsk = 0;
        uint32_t candidate_nct = 0;
        uint32_t candidate_nex = 0;
        candidate_memory = common_get_device_memory_data_impl(
                paths_model, &candidate, cparams, candidate_devs,
                candidate_ngl, candidate_nsk, candidate_nct, candidate_nex, log_level);
        add_extra_memory(candidate_memory);
        if (candidate_devs != devs || candidate_memory.size() != nd + 1) {
            LOG_TRC("%s: cache candidate: the device inventory changed\n", __func__);
            return false;
        }
        // the cache takes its buffer on the devices that hold a layer, split by the layer counts
        const std::vector<int64_t> reserve = cache_candidate_reserve(layers);
        for (size_t id = 0; id < nd; id++) {
            LOG_TRC("%s: cache candidate: id=%zu, %" PRId64 " MiB used, %" PRId64 " MiB free, margin %" PRId64 " MiB, cache %" PRId64 " MiB\n",
                    __func__, id, (int64_t)(candidate_memory[id].mb.total()/MiB),
                    (int64_t)(candidate_memory[id].free/MiB), (int64_t)(margins[id]/MiB), (int64_t)(reserve[id]/MiB));
            if (candidate_memory[id].mb.total() > INT64_MAX ||
                candidate_memory[id].free - (int64_t)candidate_memory[id].mb.total() < margins[id] + reserve[id]) {
                return false;
            }
        }
        return true;
    };

    std::vector<uint32_t> cache_layers;
    dmds_t cache_memory;
    bool cache_candidate_valid = false;
    bool cache_candidate_main = false;

    int64_t global_surplus_cpu_moe = 0;
    if (hp_nex > 0) {
        const static std::string pattern_moe_all = "blk\\.\\d+\\.ffn_(up|down|gate_up|gate)_(ch|)exps"; // matches all MoE tensors
        ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
        // after the user's own overrides, so they stay in effect for the probe
        tensor_buft_overrides[n_user_tbo]     = {pattern_moe_all.c_str(), cpu_buft};
        tensor_buft_overrides[n_user_tbo + 1] = {nullptr, nullptr};
        mparams->tensor_buft_overrides = tensor_buft_overrides;

        LOG_TRC("%s: getting device memory data with all MoE tensors moved to system memory:\n", __func__);
        dmds_t dmds_cpu_moe = common_get_device_memory_data_impl(
            paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
        add_extra_memory(dmds_cpu_moe);

        for (size_t id = 0; id < nd; id++) {
            global_surplus_cpu_moe += dmds_cpu_moe[id].free;
            global_surplus_cpu_moe -= int64_t(dmds_cpu_moe[id].mb.total()) + margins[id];
        }

        if (global_surplus_cpu_moe > 0) {
            LOG_TRC("%s: with only dense weights in device memory there is a total surplus of %" PRId64 " MiB\n",
                __func__, global_surplus_cpu_moe/MiB);
        } else {
            LOG_TRC("%s: with only dense weights in device memory there is still a total deficit of %" PRId64 " MiB\n",
                __func__, -global_surplus_cpu_moe/MiB);
        }

        // reset the fit's own override, the user's ones stay in effect
        tensor_buft_overrides[n_user_tbo] = {nullptr, nullptr};
        mparams->tensor_buft_overrides = tensor_buft_overrides;
    }

    std::vector<int64_t> targets; // maximum acceptable memory use per device
    targets.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        targets.push_back(dmds_full[id].free - margins[id]);
        LOG_TRC("%s: id=%zu, target=%" PRId64 " MiB\n", __func__, id, targets[id]/MiB);
    }

    // does a candidate placement fit into the target of a device, with the cache reserve of that
    // placement? the reserve depends on the placement, so it cannot be part of the static target
    auto fits_target = [&](size_t id, int64_t mem, const std::vector<ngl_t> & ngl_per_device) {
        const std::vector<int64_t> reserve = cache_reserve(ngl_per_device);
        return mem + reserve[id] <= targets[id];
    };

    std::vector<ggml_backend_buffer_type_t> overflow_bufts; // which bufts the first partial layer of a device overflows to:
    overflow_bufts.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        overflow_bufts.push_back(ggml_backend_cpu_buffer_type());
    }

    std::vector<ngl_t> ngl_per_device(nd);
    std::vector<int64_t> mem = get_memory_for_layers(__func__, ngl_per_device, overflow_bufts);

    // optimize the number of layers per device using the method of false position:
    //   - ngl_per_device has 0 layers for each device, lower bound
    //   - try a "high" configuration where a device is given all unassigned layers
    //   - interpolate the memory use / layer between low and high linearly to get a guess where it meets our target
    //   - check memory use of our guess, replace either the low or high bound
    //   - once we only have a difference of a single layer, stop and return the lower bound that just barely still fits
    //   - the last device has the output layer, which cannot be a partial layer
    if (hp_nex == 0) {
        LOG_TRC("%s: filling dense layers back-to-front:\n", __func__);
    } else {
        LOG_TRC("%s: filling dense-only layers back-to-front:\n", __func__);
    }
    for (int id = nd - 1; id >= 0; id--) {
        uint32_t n_unassigned = hp_ngl + 1;
        for (size_t jd = id + 1; jd < nd; ++jd) {
            assert(n_unassigned >= ngl_per_device[jd].n_layer);
            n_unassigned -= ngl_per_device[jd].n_layer;
        }

        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        ngl_per_device_high[id].n_layer = n_unassigned;
        if (hp_nex > 0) {
            ngl_per_device_high[id].n_part = size_t(id) < nd - 1 ? ngl_per_device_high[id].n_layer : ngl_per_device_high[id].n_layer - 1;
        }
        if (ngl_per_device_high[id].n_layer > 0) {
            std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts);
            if (!fits_target(id, mem_high[id], ngl_per_device_high)) {
                assert(ngl_per_device_high[id].n_layer > ngl_per_device[id].n_layer);
                uint32_t delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                LOG_TRC("%s: start filling device %" PRIu32 ", delta=%" PRIu32 "\n", __func__, id, delta);
                while (delta > 1) {
                    uint32_t step_size = int64_t(delta) * (targets[id] - mem[id]) / (mem_high[id] - mem[id]);
                    step_size = std::max(step_size, uint32_t(1));
                    step_size = std::min(step_size, delta - 1);

                    std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                    ngl_per_device_test[id].n_layer += step_size;
                    if (hp_nex) {
                        ngl_per_device_test[id].n_part += size_t(id) == nd - 1 && ngl_per_device_test[id].n_part == 0 ?
                            step_size - 1 : step_size; // the first layer is the output layer which must always be full
                    }
                    const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts);

                    if (fits_target(id, mem_test[id], ngl_per_device_test)) {
                        ngl_per_device = ngl_per_device_test;
                        mem            = mem_test;
                        LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
                    } else {
                        ngl_per_device_high = ngl_per_device_test;
                        mem_high            = mem_test;
                        LOG_TRC("%s: set ngl_per_device_high[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device_high[id].n_layer);
                    }
                    delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                }
            } else {
                assert(ngl_per_device_high[id].n_layer == n_unassigned);
                ngl_per_device = ngl_per_device_high;
                mem            = mem_high;
                LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers, %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, mem[id]/MiB, projected_margin/MiB);
    }
    if (hp_nex > 0 && global_surplus_cpu_moe > 0 && moe_cache &&
        (moe_cache->mode != COMMON_MOE_CACHE_MODE_OFF || llama_cache_size > 0) &&
        !moe_tensors.empty() && ntbo >= 2) {
        LOG_TRC("%s: cache candidate: %zu routed expert tensors, %" PRId64 " MiB of host experts\n",
                __func__, moe_tensors.size(), (int64_t)(llama_cache_size/MiB));
        std::vector<uint32_t> dense_layers(nd, 0);
        uint64_t assigned_layers = 0;
        for (size_t id = 0; id < nd; id++) {
            dense_layers[id] = ngl_per_device[id].n_layer;
            assigned_layers += dense_layers[id];
        }

        const uint64_t required_layers = (uint64_t)hp_ngl + 1;
        const int main_gpu = mparams->main_gpu;
        if (assigned_layers == required_layers) {
            if (main_gpu >= 0 && main_gpu < (int)nd && required_layers <= UINT32_MAX) {
                std::vector<uint32_t> main_layers(nd, 0);
                main_layers[main_gpu] = (uint32_t)required_layers;
                if (get_cache_candidate_memory(main_layers, cache_memory)) {
                    cache_layers = std::move(main_layers);
                    cache_candidate_valid = true;
                    cache_candidate_main = true;
                }
            }
            if (!cache_candidate_valid && get_cache_candidate_memory(dense_layers, cache_memory)) {
                cache_layers = std::move(dense_layers);
                cache_candidate_valid = true;
            }
        } else if (llama_cache_size > 0 && main_gpu >= 0 && main_gpu < (int)nd && required_layers <= UINT32_MAX) {
            // the llama-layer cache caches a layer that is on a device with its experts in host memory, so it
            // wants all the layers on a device: try that placement when the stock one leaves layers on the host
            std::vector<uint32_t> main_layers(nd, 0);
            main_layers[main_gpu] = (uint32_t)required_layers;
            if (get_cache_candidate_memory(main_layers, cache_memory)) {
                cache_layers = std::move(main_layers);
                cache_candidate_valid = true;
                cache_candidate_main = true;
            }
        }
    }

    if (hp_nex == 0 || global_surplus_cpu_moe <= 0) {
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, *mparams);
        return;
    }

    // step 4: for a MoE model where all dense tensors fit,
    //     convert the dense-only layers in the back to full layers in the front until all devices are full
    // essentially the same procedure as for the dense-only layers except front-to-back
    // also, try fitting at least part of one more layer to reduce waste for "small" GPUs with e.g. 24 GiB VRAM

    size_t id_dense_start = nd;
    for (int id = nd - 1; id >= 0; id--) {
        if (ngl_per_device[id].n_layer > 0) {
            id_dense_start = id;
            continue;
        }
        break;
    }
    assert(id_dense_start < nd);

    LOG_TRC("%s: converting dense-only layers to full layers and filling them front-to-back with overflow to next device/system memory:\n", __func__);
    for (size_t id = 0; id <= id_dense_start && id_dense_start < nd; id++) {
        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        for (size_t jd = id_dense_start; jd < nd; jd++) {
            const uint32_t n_layer_move = jd < nd - 1 ? ngl_per_device_high[jd].n_layer : ngl_per_device_high[jd].n_layer - 1;
            ngl_per_device_high[id].n_layer += n_layer_move;
            ngl_per_device_high[jd].n_layer -= n_layer_move;
            ngl_per_device_high[jd].n_part = 0;
        }
        size_t id_dense_start_high = nd - 1;
        std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts);

        if (!fits_target(id, mem_high[id], ngl_per_device_high)) {
            assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
            uint32_t delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();
            while (delta > 1) {
                uint32_t step_size = int64_t(delta) * (targets[id] - mem[id]) / (mem_high[id] - mem[id]);
                step_size = std::max(step_size, uint32_t(1));
                step_size = std::min(step_size, delta - 1);

                std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                size_t id_dense_start_test = id_dense_start;
                uint32_t n_converted_test = 0;
                for (;id_dense_start_test < nd; id_dense_start_test++) {
                    const uint32_t n_convert_jd = std::min(step_size - n_converted_test, ngl_per_device_test[id_dense_start_test].n_part);
                    ngl_per_device_test[id_dense_start_test].n_layer -= n_convert_jd;
                    ngl_per_device_test[id_dense_start_test].n_part -= n_convert_jd;
                    ngl_per_device_test[id].n_layer += n_convert_jd;
                    n_converted_test += n_convert_jd;

                    if (ngl_per_device_test[id_dense_start_test].n_part > 0) {
                        break;
                    }
                }
                const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts);

                if (fits_target(id, mem_test[id], ngl_per_device_test)) {
                    ngl_per_device = ngl_per_device_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                } else {
                    ngl_per_device_high = ngl_per_device_test;
                    mem_high            = mem_test;
                    id_dense_start_high = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device_high[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start_high=%zu\n",
                        __func__, id, ngl_per_device_high[id].n_layer, ngl_per_device_high[id].n_part, id_dense_start_high);
                }
                assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
                delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();
            }
        } else {
            ngl_per_device = ngl_per_device_high;
            mem            = mem_high;
            id_dense_start = id_dense_start_high;
            LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
        }

        // try to fit at least part of one more layer
        if (ngl_per_device[id_dense_start].n_layer > (id < nd - 1 ? 0 : 1)) {
            std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
            size_t id_dense_start_test = id_dense_start;
            ngl_per_device_test[id_dense_start_test].n_layer--;
            ngl_per_device_test[id_dense_start_test].n_part--;
            ngl_per_device_test[id].n_layer++;
            ngl_per_device_test[id].n_part++;
            if (ngl_per_device_test[id_dense_start_test].n_part == 0) {
                id_dense_start_test++;
            }
            ngl_per_device_test[id].overflow_type = LAYER_FRACTION_UP;
            std::vector<ggml_backend_buffer_type_t> overflow_bufts_test = overflow_bufts;
            if (id < nd - 1) {
                overflow_bufts_test[id] = ggml_backend_dev_buffer_type(devs[id + 1]);
            }
            LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_UP\n", __func__);
            std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
            if (fits_target(id, mem_test[id], ngl_per_device_test) &&
                (id + 1 == nd || fits_target(id + 1, mem_test[id + 1], ngl_per_device_test))) {
                ngl_per_device = ngl_per_device_test;
                overflow_bufts = overflow_bufts_test;
                mem            = mem_test;
                id_dense_start = id_dense_start_test;
                LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", UP), id_dense_start=%zu\n",
                    __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);

                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_GATE;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_GATE\n", __func__);
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
                if (fits_target(id, mem_test[id], ngl_per_device_test) &&
                    (id + 1 == nd || fits_target(id + 1, mem_test[id + 1], ngl_per_device_test))) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", GATE), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }
            } else {
                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_ATTN;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_ATTN\n", __func__);
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
                if (fits_target(id, mem_test[id], ngl_per_device_test) &&
                    (id + 1 == nd || fits_target(id + 1, mem_test[id + 1], ngl_per_device_test))) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", ATTN), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
    }

    // print info for devices that were not changed during the conversion from dense only to full layers:
    for (size_t id = id_dense_start + 1; id < nd; id++) {
        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
    }

    bool stock_spills_experts = false;
    for (const ngl_t & layers : ngl_per_device) {
        if (layers.n_part > 0) {
            stock_spills_experts = true;
            break;
        }
    }

    if (moe_cache && moe_cache->mode != COMMON_MOE_CACHE_MODE_OFF) {
        if (!stock_spills_experts) {
            LOG_INF("%s: MoE cache fit kept stock placement because all routed expert weights fit in VRAM\n", __func__);
        } else if (moe_cache->mode == COMMON_MOE_CACHE_MODE_SOFT) {
            // Step 1: try spare-VRAM (stock placement, no expert eviction)
            common_moe_cache_fit_result soft_fit = common_moe_cache_evaluate_fit(
                    moe_cache, moe_tensors, devs, dmds_full, margins);
            if (soft_fit.feasible) {
                moe_cache->fit_selected = true;

                const double coverage = soft_fit.expert_bytes > 0
                    ? 100.0 * (double)std::min(soft_fit.cache_bytes, soft_fit.expert_bytes) /
                        (double)soft_fit.expert_bytes
                    : 0.0;
                LOG_INF("%s: MoE cache soft mode selected stock placement with %" PRId64 " MiB projected cache capacity for %" PRId64 " MiB of routed expert weights (up to %.1f%% coverage, no expert eviction)\n",
                        __func__,
                        (int64_t)(soft_fit.cache_bytes / MiB), (int64_t)(soft_fit.expert_bytes / MiB), coverage);
                for (const common_moe_cache_fit_device & device : soft_fit.devices) {
                    LOG_INF("%s: MoE cache fit CUDA%d leaves %" PRId64 " MiB after reserve; minimum complete pool set is %" PRId64 " MiB\n",
                            __func__, device.physical_device, (int64_t)(device.cache_bytes / MiB),
                            (int64_t)(soft_fit.minimum_device_bytes / MiB));
                }
            } else if (cache_candidate_valid) {
                // Step 2: spare-VRAM insufficient, try partial expert eviction
                // Binary search for minimum evicted layers where cache pools fit
                LOG_INF("%s: MoE cache soft mode: spare-VRAM insufficient (%s), searching for minimum expert eviction\n",
                        __func__, soft_fit.reason.c_str());

                const int total_layers = (int)(hp_ngl + 1);
                static std::vector<std::string> pattern_strings;
                pattern_strings.clear();
                pattern_strings.reserve(total_layers);

                // Per-layer routed-expert bytes from tensor metadata. Evicting
                // layers in ascending footprint order makes the search minimize
                // the bytes evicted, not just the number of prefix layers.
                std::vector<int64_t> layer_bytes(total_layers, 0);
                for (const llama_moe_tensor_info & tensor : moe_tensors) {
                    if (tensor.layer >= 0 && tensor.layer < total_layers &&
                        tensor.n_expert > 0 && tensor.expert_size > 0 &&
                        (uint64_t)tensor.n_expert <= (uint64_t)(INT64_MAX / (int64_t)tensor.expert_size)) {
                        layer_bytes[tensor.layer] +=
                            (int64_t)tensor.n_expert * (int64_t)tensor.expert_size;
                    }
                }
                std::vector<int> order(total_layers);
                for (int i = 0; i < total_layers; i++) {
                    order[i] = i;
                }
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                    return layer_bytes[a] != layer_bytes[b]
                        ? layer_bytes[a] < layer_bytes[b] : a < b;
                });

                int lo = 0, hi = total_layers;
                int best_n_evict = -1;
                int64_t best_evicted_bytes = 0;
                dmds_t best_memory;
                common_moe_cache_fit_result best_cache_fit;

                while (lo <= hi) {
                    const int mid = lo + (hi - lo) / 2;

                    // Build candidate: all layers on main GPU, the 'mid'
                    // smallest-footprint layers' experts moved to CPU
                    std::vector<float> candidate_split(llama_max_devices(), 0.0f);
                    llama_model_params candidate = *mparams;

                    candidate.n_gpu_layers = 0;
                    for (size_t id = 0; id < nd; id++) {
                        if ((uint64_t)candidate.n_gpu_layers + cache_layers[id] > INT32_MAX) break;
                        candidate.n_gpu_layers += cache_layers[id];
                        if (nd > 1) candidate_split[id] = (float)cache_layers[id];
                    }
                    candidate.tensor_split = candidate_split.data();

                    // Per-layer overrides: evict the chosen layers' experts to CPU
                    // after the user's own overrides, so they stay in effect
                    pattern_strings.clear();
                    const int max_evictions = (int)ntbo - 1 - (int)n_user_tbo;
                    for (int i = 0; i < mid && (int)pattern_strings.size() < max_evictions; i++) {
                        pattern_strings.push_back(llm_ffn_exps_block_regex(order[i]));
                    }
                    const std::vector<llama_model_tensor_buft_override> candidate_overrides =
                        common_fit_candidate_overrides(tensor_buft_overrides, n_user_tbo, pattern_strings);
                    candidate.tensor_buft_overrides = candidate_overrides.data();
                    candidate.use_extra_bufts = false;

                    // Evaluate memory and cache for this candidate
                    std::vector<ggml_backend_dev_t> candidate_devs;
                    uint32_t c_ngl = 0, c_nsk = 0, c_nct = 0, c_nex = 0;
                    dmds_t candidate_memory = common_get_device_memory_data_impl(
                            paths_model, &candidate, cparams, candidate_devs,
                            c_ngl, c_nsk, c_nct, c_nex, log_level);
                    add_extra_memory(candidate_memory);

                    bool candidate_valid = (candidate_devs == devs && candidate_memory.size() == nd + 1);
                    if (candidate_valid) {
                        // the cache takes its buffer on the devices that hold a layer, split by the layer counts
                        const std::vector<int64_t> reserve = cache_candidate_reserve(cache_layers);
                        for (size_t id = 0; id < nd; id++) {
                            if (candidate_memory[id].mb.total() > INT64_MAX ||
                                candidate_memory[id].free - (int64_t)candidate_memory[id].mb.total() < margins[id] + reserve[id]) {
                                candidate_valid = false;
                                break;
                            }
                        }
                    }

                    if (candidate_valid) {
                        common_moe_cache_fit_result cf = common_moe_cache_evaluate_fit(
                                moe_cache, moe_tensors, devs, candidate_memory, margins);
                        if (cf.feasible) {
                            best_n_evict = mid;
                            best_evicted_bytes = 0;
                            for (int i = 0; i < mid; i++) {
                                best_evicted_bytes += layer_bytes[order[i]];
                            }
                            best_memory = std::move(candidate_memory);
                            best_cache_fit = cf;
                            hi = mid - 1;  // Try fewer evictions
                        } else {
                            lo = mid + 1;  // Need more evictions
                        }
                    } else {
                        lo = mid + 1;
                    }
                }

                if (best_n_evict >= 0) {
                    // Apply the best placement with minimal expert eviction
                    std::fill(tensor_split, tensor_split + llama_max_devices(), 0.0f);
                    mparams->n_gpu_layers = 0;
                    for (size_t id = 0; id < nd; id++) {
                        mparams->n_gpu_layers += cache_layers[id];
                        if (nd > 1) tensor_split[id] = (float)cache_layers[id];
                    }
                    mparams->tensor_split = tensor_split;

                    // Generate final per-layer overrides
                    // after the user's own overrides, so they stay in effect
                    pattern_strings.clear();
                    int n_overrides = 0;
                    for (int i = 0; i < best_n_evict && n_overrides + (int)n_user_tbo < (int)ntbo - 1; i++) {
                        pattern_strings.push_back(llm_ffn_exps_block_regex(order[i]));
                        tensor_buft_overrides[n_user_tbo + n_overrides++] = {pattern_strings.back().c_str(), ggml_backend_cpu_buffer_type()};
                    }
                    tensor_buft_overrides[n_user_tbo + n_overrides] = {nullptr, nullptr};
                    mparams->tensor_buft_overrides = tensor_buft_overrides;
                    mparams->use_extra_bufts = false;
                    moe_cache->fit_selected = true;

                    const int n_kept = total_layers - best_n_evict;
                    const double coverage = best_cache_fit.expert_bytes > 0
                        ? 100.0 * (double)std::min(best_cache_fit.cache_bytes, best_cache_fit.expert_bytes) /
                            (double)best_cache_fit.expert_bytes
                        : 0.0;
                    const int64_t kept_bytes = best_cache_fit.expert_bytes > (size_t)best_evicted_bytes
                        ? (int64_t)best_cache_fit.expert_bytes - best_evicted_bytes : 0;
                    LOG_INF("%s: MoE cache soft mode selected partial-eviction placement: %d/%d layers keep experts GPU-resident, "
                            "%" PRId64 " MiB of %" PRId64 " MiB routed expert bytes evicted (%" PRId64 " MiB kept), "
                            "%" PRId64 " MiB projected cache capacity (up to %.1f%% coverage)\n",
                            __func__, n_kept, total_layers,
                            (int64_t)(best_evicted_bytes / MiB), (int64_t)(best_cache_fit.expert_bytes / MiB),
                            (int64_t)(kept_bytes / MiB),
                            (int64_t)(best_cache_fit.cache_bytes / MiB), coverage);
                    for (const common_moe_cache_fit_device & device : best_cache_fit.devices) {
                        LOG_INF("%s: MoE cache fit CUDA%d leaves %" PRId64 " MiB after reserve; minimum complete pool set is %" PRId64 " MiB\n",
                                __func__, device.physical_device, (int64_t)(device.cache_bytes / MiB),
                                (int64_t)(best_cache_fit.minimum_device_bytes / MiB));
                    }
                    return;
                }
                LOG_INF("%s: MoE cache soft mode kept stock placement (partial eviction could not fit cache pools)\n",
                        __func__);
            } else {
                LOG_INF("%s: MoE cache soft mode kept stock placement (spare-VRAM insufficient): %s\n",
                        __func__, soft_fit.reason.c_str());
            }
        } else if (!cache_candidate_valid) {
            LOG_INF("%s: MoE cache fit kept stock placement because canonical dense weights do not meet the fit targets\n", __func__);
        } else {
            common_moe_cache_fit_result cache_fit = common_moe_cache_evaluate_fit(
                    moe_cache, moe_tensors, devs, cache_memory, margins);
            if (cache_fit.feasible) {
                set_cache_layer_split(cache_layers, *mparams, tensor_split, tensor_buft_overrides);
                moe_cache->fit_selected = true;

                const double coverage = cache_fit.expert_bytes > 0
                    ? 100.0 * (double)std::min(cache_fit.cache_bytes, cache_fit.expert_bytes) /
                        (double)cache_fit.expert_bytes
                    : 0.0;
                LOG_INF("%s: MoE cache fit selected %s dense placement with %" PRId64 " MiB projected cache capacity for %" PRId64 " MiB of routed expert weights (up to %.1f%% coverage)\n",
                        __func__, cache_candidate_main ? "main-device" : "packed",
                        (int64_t)(cache_fit.cache_bytes / MiB), (int64_t)(cache_fit.expert_bytes / MiB), coverage);
                for (const common_moe_cache_fit_device & device : cache_fit.devices) {
                    LOG_INF("%s: MoE cache fit CUDA%d leaves %" PRId64 " MiB after reserve; minimum complete pool set is %" PRId64 " MiB\n",
                            __func__, device.physical_device, (int64_t)(device.cache_bytes / MiB),
                            (int64_t)(cache_fit.minimum_device_bytes / MiB));
                }
                return;
            }
            LOG_INF("%s: MoE cache fit kept stock placement: %s\n", __func__, cache_fit.reason.c_str());
        }
    }

    if (moe_cache && llama_cache_size > 0) {
        // the llama-layer cache copies the hot experts into a device buffer, so the routed experts have to be in
        // host memory while their layers stay on the device
        uint64_t stock_layers = 0;
        bool    stock_partial = false;
        for (const ngl_t & layers : ngl_per_device) {
            stock_layers += layers.n_layer;
            stock_partial = stock_partial || layers.n_part > 0;
        }
        if (stock_layers >= (uint64_t) hp_ngl + 1 && !stock_partial) {
            LOG_INF("%s: MoE cache fit kept the stock placement because it already has all the layers on the device\n", __func__);
        } else if (!cache_candidate_valid) {
            LOG_INF("%s: MoE cache fit kept the stock placement because the dense placement with the llama-layer cache does not fit\n", __func__);
        } else {
            set_cache_layer_split(cache_layers, *mparams, tensor_split, tensor_buft_overrides);
            LOG_INF("%s: MoE cache fit selected the %s dense placement with a %" PRId64 " MiB llama-layer cache\n",
                    __func__, cache_candidate_main ? "main-device" : "packed", (int64_t) (llama_cache_size/MiB));
            return;
        }
    }

    set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, *mparams);
}

enum common_params_fit_status common_fit_params(
        const std::vector<std::string> & paths_model,
        llama_model_params * mparams,
        llama_context_params * cparams,
        float * tensor_split,
        llama_model_tensor_buft_override * tensor_buft_overrides,
        common_moe_cache_params * moe_cache,
        size_t * margins,
        uint32_t n_ctx_min,
        const common_fit_extra_model * extra,
        ggml_log_level log_level) {
    const int64_t t0_us = llama_time_us();
    common_params_fit_status status = COMMON_PARAMS_FIT_STATUS_SUCCESS;
    try {
        common_params_fit_impl(paths_model, mparams, cparams, tensor_split, tensor_buft_overrides, moe_cache, margins, n_ctx_min, extra, log_level);
        LOG_TRC("%s: successfully fit params to free device memory\n", __func__);
    } catch (const common_params_fit_exception & e) {
        LOG_WRN("%s: failed to fit params to free device memory: %s\n", __func__, e.what());
        status = COMMON_PARAMS_FIT_STATUS_FAILURE;
    } catch (const std::runtime_error & e) {
        LOG_ERR("%s: encountered an error while trying to fit params to free device memory: %s\n", __func__, e.what());
        status = COMMON_PARAMS_FIT_STATUS_ERROR;
    }
    const int64_t t1_us = llama_time_us();
    LOG_TRC("%s: fitting params to free memory took %.2f seconds\n", __func__, (t1_us - t0_us) * 1e-6);
    return status;
}

std::vector<common_memory_breakdown_row> common_memory_breakdown_rows(const struct llama_context * ctx) {
    const auto * model = llama_get_model(ctx);

    std::vector<ggml_backend_dev_t> devices;
    for (int i = 0; i < llama_model_n_devices(model); i++) {
        devices.push_back(llama_model_get_device(model, i));
    }

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx);

    const std::vector<std::string> desc_prefixes_strip = {"NVIDIA ", "GeForce ", "Tesla ", "AMD ", "Radeon ", "Instinct "};

    // track seen buffer types to avoid double counting:
    std::set<ggml_backend_buffer_type_t> seen_buffer_types;

    // accumulative memory breakdown for each device and for host:
    std::vector<llama_memory_breakdown_data> mb_dev(devices.size());
    llama_memory_breakdown_data              mb_host;

    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (ggml_backend_buft_is_host(buft)) {
            mb_host.model   += mb.model;
            mb_host.context += mb.context;
            mb_host.compute += mb.compute;
            seen_buffer_types.insert(buft);
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev) {
            int i_dev = -1;
            for (size_t i = 0; i < devices.size(); i++) {
                if (devices[i] == dev) {
                    i_dev = i;
                    break;
                }
            }
            if (i_dev != -1) {
                mb_dev[i_dev].model   += mb.model;
                mb_dev[i_dev].context += mb.context;
                mb_dev[i_dev].compute += mb.compute;
                seen_buffer_types.insert(buft);
                continue;
            }
        }
    }

    std::vector<common_memory_breakdown_row> rows;
    rows.reserve(devices.size() + 1 + memory_breakdown.size());

    for (size_t i = 0; i < devices.size(); i++) {
        ggml_backend_dev_t dev = devices[i];

        common_memory_breakdown_row row;
        row.kind        = common_memory_breakdown_row::DEVICE;
        row.name        = ggml_backend_dev_name(dev);
        row.description = ggml_backend_dev_description(dev);
        for (const std::string & prefix : desc_prefixes_strip) {
            if (row.description.length() >= prefix.length() && row.description.substr(0, prefix.length()) == prefix) {
                row.description = row.description.substr(prefix.length());
            }
        }

        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        row.total   = total;
        row.free    = free;
        row.model   = mb_dev[i].model;
        row.context = mb_dev[i].context;
        row.compute = mb_dev[i].compute;
        rows.push_back(std::move(row));
    }

    {
        common_memory_breakdown_row row;
        row.kind    = common_memory_breakdown_row::HOST;
        row.name    = "Host";
        row.model   = mb_host.model;
        row.context = mb_host.context;
        row.compute = mb_host.compute;
        rows.push_back(std::move(row));
    }

    // all remaining buffer types:
    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (seen_buffer_types.count(buft) == 1) {
            continue;
        }
        common_memory_breakdown_row row;
        row.kind    = common_memory_breakdown_row::BUFFER_TYPE;
        row.name    = ggml_backend_buft_name(buft);
        row.model   = mb.model;
        row.context = mb.context;
        row.compute = mb.compute;
        rows.push_back(std::move(row));

        seen_buffer_types.insert(buft);
    }

    return rows;
}

void common_memory_breakdown_print(const struct llama_context * ctx) {
    const std::vector<common_memory_breakdown_row> rows = common_memory_breakdown_rows(ctx);

    std::vector<std::array<std::string, 9>> table_data;
    table_data.reserve(rows.size() + 1);

    // same data as the table below, for --log-jsonl consumers
    common_json json_rows = common_json::array();
    const std::string template_header = "%s: | %s | %s   %s    %s   %s   %s   %s    %s |\n";
    const std::string template_gpu    = "%s: | %s | %s = %s + (%s = %s + %s + %s) + %s |\n";
    const std::string template_other  = "%s: | %s | %s   %s    %s = %s + %s + %s    %s |\n";

    table_data.push_back({template_header, "memory breakdown [MiB]", "total", "free", "self", "model", "context", "compute", "unaccounted"});

    constexpr size_t MiB = 1024 * 1024;

    for (const auto & row : rows) {
        const size_t self = row.model + row.context + row.compute;

        if (row.kind == common_memory_breakdown_row::DEVICE) {
            const int64_t unaccounted = row.total - row.free - static_cast<int64_t>(self);

            table_data.push_back({
                template_gpu,
                "  - " + row.name + " (" + row.description + ")",
                std::to_string(row.total / MiB),
                std::to_string(row.free / MiB),
                std::to_string(self / MiB),
                std::to_string(row.model / MiB),
                std::to_string(row.context / MiB),
                std::to_string(row.compute / MiB),
                std::to_string(unaccounted / static_cast<int64_t>(MiB))});

            json_rows.push_back({
                {"kind",        "device"},
                {"name",        row.name},
                {"description", row.description},
                {"total",       row.total / MiB},
                {"free",        row.free / MiB},
                {"self",        self / MiB},
                {"model",       row.model / MiB},
                {"context",     row.context / MiB},
                {"compute",     row.compute / MiB},
                {"unaccounted", unaccounted / static_cast<int64_t>(MiB)},
            });
            continue;
        }

        table_data.push_back({
            template_other,
            "  - " + row.name,
            "", // total
            "", // free
            std::to_string(self / MiB),
            std::to_string(row.model / MiB),
            std::to_string(row.context / MiB),
            std::to_string(row.compute / MiB),
            ""}); // unaccounted

        json_rows.push_back({
            {"kind",    row.kind == common_memory_breakdown_row::HOST ? "host" : "buffer_type"},
            {"name",    row.name},
            {"self",    self / MiB},
            {"model",   row.model / MiB},
            {"context", row.context / MiB},
            {"compute", row.compute / MiB},
        });
    }

    for (size_t j = 1; j < table_data[0].size(); j++) {
        size_t max_len = 0;
        for (const auto & td : table_data) {
            max_len = std::max(max_len, td[j].length());
        }
        for (auto & td : table_data) {
            td[j].insert(j == 1 ? td[j].length() : 0, max_len - td[j].length(), ' ');
        }
    }
    for (const auto & td : table_data) {
        LOG_TRC(td[0].c_str(),
            __func__, td[1].c_str(), td[2].c_str(), td[3].c_str(), td[4].c_str(), td[5].c_str(),
            td[6].c_str(), td[7].c_str(), td[8].c_str());
    }

    LOG_JSON("fit_memory_breakdown", common_json({
        {"unit", "MiB"},
        {"rows", json_rows},
    }));
}

void common_fit_print(
        const std::vector<std::string> & paths_model,
        llama_model_params * mparams,
        llama_context_params * cparams) {
    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nsk = 0; // number of skipped NextN layers, counted by the model loader but not by hp_ngl
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert

    auto dmd = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, GGML_LOG_LEVEL_ERROR);
    GGML_ASSERT(dmd.size() == devs.size() + 1);

    for (size_t id = 0; id < devs.size(); id++) {
        printf("%s ",  ggml_backend_dev_name(devs[id]));
        printf("%zu ", dmd[id].mb.model/1024/1024);
        printf("%zu ", dmd[id].mb.context/1024/1024);
        printf("%zu ", dmd[id].mb.compute/1024/1024);
        printf("\n");
    }

    printf("Host ");
    printf("%zu ", dmd.back().mb.model/1024/1024);
    printf("%zu ", dmd.back().mb.context/1024/1024);
    printf("%zu ", dmd.back().mb.compute/1024/1024);
    printf("\n");
}
