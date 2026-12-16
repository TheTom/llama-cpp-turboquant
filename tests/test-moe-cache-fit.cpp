#include "fit.h"

#include "ggml-backend.h"

#include "../src/llama-ext.h"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

static int failures = 0;

static void expect(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        failures++;
    }
}

static common_moe_cache_fit_shape_input shape(
        enum ggml_type type,
        size_t expert_size,
        size_t tensor_bytes,
        size_t scratch_bytes,
        size_t pool_bytes,
        bool cacheable = true) {
    return {type, expert_size, tensor_bytes, scratch_bytes, pool_bytes, cacheable};
}

int main() {
    constexpr size_t MiB = 1024*1024;

    const std::vector<common_moe_cache_fit_shape_input> one_pool = {
        shape(GGML_TYPE_Q4_0, MiB, 128*MiB, MiB/4, MiB),
    };

    {
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 10*(int64_t)MiB, 2*MiB},
            {1, 860, 10*(int64_t)MiB, 2*MiB},
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(
                devices, one_pool, MiB, 4*MiB, 2);
        expect(result.feasible, "two devices should satisfy the pool floor");
        expect(result.devices.size() == 2, "two physical devices should remain distinct");
        expect(result.minimum_device_bytes == 5*MiB/4, "scratch and pool bytes should be combined");
        expect(result.cache_bytes == 8*MiB, "fixed budget should cap each device");
    }

    {
        const size_t minimum = 5*MiB/4;
        const std::vector<common_moe_cache_fit_device_input> exact = {
            {0, 860, (int64_t)(2*MiB + MiB + minimum), 2*MiB},
        };
        const common_moe_cache_fit_result at_boundary = common_moe_cache_plan_fit(
                exact, one_pool, MiB, 0, 1);
        expect(at_boundary.feasible, "a cache equal to the complete pool floor should be usable");
        expect(at_boundary.cache_bytes == minimum, "the pool boundary should preserve all available bytes");

        std::vector<common_moe_cache_fit_device_input> below = exact;
        below[0].free_bytes--;
        expect(!common_moe_cache_plan_fit(below, one_pool, MiB, 0, 1).feasible,
                "one byte below the pool floor should be rejected");
    }

    {
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 12*(int64_t)MiB, 0},
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(
                devices, one_pool, 0, 0, 1, 8*MiB);
        expect(result.feasible, "an automatic slab floor should be usable at its boundary");
        expect(result.minimum_device_bytes == 8*MiB + MiB/4,
                "the automatic slab floor should replace a smaller pool inventory");

        std::vector<common_moe_cache_fit_device_input> below = devices;
        below[0].free_bytes = (int64_t)result.minimum_device_bytes - 1;
        expect(!common_moe_cache_plan_fit(below, one_pool, 0, 0, 1, 8*MiB).feasible,
                "one byte below the automatic slab floor should be rejected");
    }

    {
        const std::vector<common_moe_cache_fit_device_input> aliases = {
            {7, 860, 10*(int64_t)MiB, 2*MiB},
            {7, 750, 10*(int64_t)MiB, 3*MiB},
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(
                aliases, one_pool, MiB, 0, 1);
        expect(result.feasible, "one physical device represented by aliases should be usable once");
        expect(result.devices.size() == 1, "logical aliases should be deduplicated");
        expect(result.devices[0].cache_bytes == 4*MiB, "aliases must not duplicate physical free memory");
        expect(result.devices[0].compute_capability == 750, "alias policy should use the conservative capability");
        expect(!common_moe_cache_plan_fit(aliases, one_pool, MiB, 0, 2).feasible,
                "aliases must not satisfy a two-device hardware policy");
    }

    {
        const std::vector<common_moe_cache_fit_shape_input> mixed = {
            shape(GGML_TYPE_Q4_0, MiB, 100*MiB, MiB, 2*MiB),
            shape(GGML_TYPE_Q4_0, MiB, 100*MiB, MiB/2, 3*MiB),
            shape(GGML_TYPE_Q8_0, 2*MiB, 100*MiB, MiB/2, 4*MiB),
        };
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 10*(int64_t)MiB, MiB},
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(devices, mixed, MiB, 0, 1);
        expect(result.feasible, "mixed complete pool shapes should be usable");
        expect(result.minimum_device_bytes == 8*MiB,
                "duplicate pool shapes should use their maximum floor instead of summing");
        expect(result.expert_bytes == 300*MiB, "all routed expert bytes should be inventoried");

        std::vector<common_moe_cache_fit_shape_input> unsupported = mixed;
        unsupported[2].cacheable = false;
        expect(!common_moe_cache_plan_fit(devices, unsupported, MiB, 0, 1).feasible,
                "partially unsupported routed weights should reject global cache placement");
    }

    {
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 128*(int64_t)MiB, 0},
        };
        const std::vector<common_moe_cache_fit_shape_input> aggregated = {
            shape(GGML_TYPE_Q4_0, MiB, 16*MiB, MiB/4, 64*MiB),
            shape(GGML_TYPE_Q4_0, MiB, 49*MiB, MiB/2, 64*MiB),
        };
        const common_moe_cache_fit_result result = common_moe_cache_plan_fit(
                devices, aggregated, 0, 0, 1);
        expect(result.feasible, "small tensors should satisfy a shared pool floor in aggregate");
        expect(result.minimum_device_bytes == 64*MiB + MiB/2,
                "an aggregate pool should retain its largest scratch requirement");

        const std::vector<common_moe_cache_fit_shape_input> underfilled = {
            aggregated.front(),
        };
        expect(!common_moe_cache_plan_fit(devices, underfilled, 0, 0, 1).feasible,
                "a shape with too few aggregate entries should remain ineligible");
    }

    {
        const std::vector<common_moe_cache_fit_device_input> devices = {
            {0, 860, 16*(int64_t)MiB, MiB},
        };
        const std::vector<common_moe_cache_fit_shape_input> tensor_overflow = {
            shape(GGML_TYPE_Q4_0, MiB, std::numeric_limits<size_t>::max(), 0, MiB),
            shape(GGML_TYPE_Q4_0, MiB, 1, 0, MiB),
        };
        expect(!common_moe_cache_plan_fit(devices, tensor_overflow, MiB, 0, 1).feasible,
                "expert inventory overflow should fail closed");

        const std::vector<common_moe_cache_fit_shape_input> pool_overflow = {
            shape(GGML_TYPE_Q4_0, MiB, MiB, std::numeric_limits<size_t>::max(), 1),
        };
        expect(!common_moe_cache_plan_fit(devices, pool_overflow, MiB, 0, 1).feasible,
                "pool inventory overflow should fail closed");

        const std::vector<common_moe_cache_fit_device_input> used_overflow = {
            {0, 860, std::numeric_limits<int64_t>::max(), (size_t)std::numeric_limits<int64_t>::max()},
            {0, 860, std::numeric_limits<int64_t>::max(), 1},
        };
        expect(!common_moe_cache_plan_fit(used_overflow, one_pool, MiB, 0, 1).feasible,
                "aliased projected usage overflow should fail closed");
    }

    expect(!common_moe_cache_plan_fit({}, one_pool, MiB, 0, 1).feasible,
            "an empty eligible device set should be rejected");

    {
        // the fit candidate must keep the user's own overrides in front of the fit's own:
        // the loader stops at the first empty pattern, so an empty first slot drops them
        llama_model_tensor_buft_override user_overrides[2] = {};
        user_overrides[0].pattern = "per_layer_token_embd";
        user_overrides[0].buft    = ggml_backend_cpu_buffer_type();

        const auto no_eviction = common_fit_candidate_overrides(user_overrides, 1, {});
        expect(no_eviction.size() == 2,
                "a candidate without evictions holds the user's override and the terminator");
        expect(no_eviction[0].pattern != nullptr && std::string(no_eviction[0].pattern) == "per_layer_token_embd",
                "the user's own override must be kept");
        expect(no_eviction[1].pattern == nullptr, "the candidate override list must be terminated");

        const auto one_eviction = common_fit_candidate_overrides(
                user_overrides, 1, {"blk\\.0\\.ffn_exps\\.block\\.[0-9]+\\.weight"});
        expect(one_eviction.size() == 3,
                "a candidate with one eviction holds the user's override, the eviction and the terminator");
        expect(one_eviction[0].pattern != nullptr && std::string(one_eviction[0].pattern) == "per_layer_token_embd",
                "the user's own override must come first");
        expect(one_eviction[1].pattern != nullptr,
                "the fit's own eviction must follow the user's override");
        expect(one_eviction[2].pattern == nullptr, "the candidate override list must be terminated");

        // the loader walk stops at the first empty pattern
        int n_loaded = 0;
        for (const auto * override = one_eviction.data(); override->pattern != nullptr; ++override) {
            n_loaded++;
        }
        expect(n_loaded == 2, "the loader must see the user's override and the eviction");

        n_loaded = 0;
        for (const auto * override = no_eviction.data(); override->pattern != nullptr; ++override) {
            n_loaded++;
        }
        expect(n_loaded == 1, "the loader must see the user's override alone");
    }

    {
        // the llama-layer cache takes its buffer on the devices that have a layer with all of its
        // experts in host memory, split by the tensor split. a 13,0 split with only the first device
        // holding host experts puts the whole cache there, so the first device has to have room for
        // it: 8192 MiB free is not enough next to 6656 MiB of dense weights, 8960 MiB is.
        const std::vector<float> split_13_0 = {13.0f, 0.0f};
        const std::vector<float> split_13_1 = {13.0f, 1.0f};
        const std::vector<bool>  only_0     = {true, false};
        const std::vector<bool>  both       = {true, true};

        const std::vector<int64_t> free_8192 = {8192*(int64_t)MiB, 8192*(int64_t)MiB};
        const std::vector<int64_t> free_8960 = {8960*(int64_t)MiB, 8960*(int64_t)MiB};

        // only the first device has host experts: it takes the whole cache
        const auto reserve_13_0 = common_fit_llama_cache_reserve(2048*MiB, split_13_0, free_8192, only_0);
        expect(reserve_13_0.size() == 2, "the reserve has one entry per device");
        expect(reserve_13_0[0] == 2048*(int64_t)MiB,
                "the only device with host experts takes the whole cache");
        expect(reserve_13_0[1] == 0, "a device without host experts takes no cache");

        // the dense weights of the 13 layers leave this much room on the first device
        const int64_t room_8192 = free_8192[0] - 6656*(int64_t)MiB;
        const int64_t room_8960 = free_8960[0] - 6656*(int64_t)MiB;
        expect(room_8192 < reserve_13_0[0], "8192 MiB free do not fit the cache next to the dense weights");
        expect(room_8960 >= reserve_13_0[0], "8960 MiB free fit the cache next to the dense weights");

        // with both devices holding host experts the cache is split by the layer counts
        const auto reserve_both = common_fit_llama_cache_reserve(2048*MiB, split_13_1, free_8192, both);
        expect(reserve_both[0] > reserve_both[1], "the device with more layers takes more of the cache");
        expect(reserve_both[0] + reserve_both[1] <= 2048*(int64_t)MiB,
                "the split must not reserve more than the cache");

        // without a tensor split the cache is split by the free memory
        const std::vector<float> no_split = {0.0f, 0.0f};
        const auto reserve_free = common_fit_llama_cache_reserve(2048*MiB, no_split, free_8192, both);
        expect(reserve_free[0] == reserve_free[1],
                "without a tensor split the cache is split by the free memory");

        // a device that cannot cache experts takes nothing, even with a split of its own
        const auto reserve_none = common_fit_llama_cache_reserve(2048*MiB, split_13_0, free_8192, {false, false});
        expect(reserve_none[0] == 0 && reserve_none[1] == 0,
                "without a device that can cache experts there is no reserve");
    }

    {
        // the cache holds the layers whose routed experts are all in the host memory, on the device
        // the layer is assigned to. the eligibility follows the overrides of the placement.
        std::vector<llama_model_tensor_buft_override> overrides = {
            { "blk\\.1\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() },
            { nullptr, nullptr },
        };

        // two layers with the routed experts of a qwen4 block, on two devices
        std::vector<std::vector<std::string>> expert_names = {
            { "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight", "blk.0.ffn_gate_exps.weight" },
            { "blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight", "blk.1.ffn_gate_exps.weight" },
        };
        const std::vector<int32_t> layer_devices = { 0, 1 };

        // the override covers the second layer only: the first one stays on the device
        const auto hosts = llama_model_host_expert_layers(expert_names, layer_devices, overrides.data(), 1);
        expect(hosts.size() == 2, "one entry per layer");
        expect(hosts[0] == -1, "a layer without host experts is not cacheable");
        expect(hosts[1] == 1, "the layer with host experts is cacheable, on its own device");

        // the cache goes to the device of the cacheable layer alone, so it takes the whole buffer
        const std::vector<bool> can_cache = { hosts[0] == 0, hosts[1] == 1 };
        const std::vector<float>  split     = { 0.0f, 0.0f };
        const std::vector<int64_t> free     = { 12800*(int64_t)MiB, 12800*(int64_t)MiB };
        const auto reserve = common_fit_llama_cache_reserve(2048*MiB, split, free, can_cache);
        expect(reserve[0] == 0, "the device without a cacheable layer takes no cache");
        expect(reserve[1] == 2048*(int64_t)MiB, "the device with the cacheable layer takes the whole cache");

        // an override for another block is not missed: the fit used to look at the first block only
        std::vector<llama_model_tensor_buft_override> other_overrides = {
            { "blk\\.2\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() },
            { nullptr, nullptr },
        };
        const auto hosts_other = llama_model_host_expert_layers(expert_names, layer_devices, other_overrides.data(), 1);
        expect(hosts_other[0] == -1 && hosts_other[1] == -1,
                "an override for another block does not make a layer cacheable");

        // a layer with only some of its routed experts in the host is not cacheable
        std::vector<llama_model_tensor_buft_override> partial_overrides = {
            { "blk\\.0\\.ffn_up_exps", ggml_backend_cpu_buffer_type() },
            { nullptr, nullptr },
        };
        const auto hosts_partial = llama_model_host_expert_layers(expert_names, layer_devices, partial_overrides.data(), 1);
        expect(hosts_partial[0] == -1, "a layer with only some of its experts in the host is not cacheable");
        expect(hosts_partial[1] == -1, "the other layer has no host experts either");
    }

    if (failures != 0) {
        std::fprintf(stderr, "%d MoE cache fit tests failed\n", failures);
        return 1;
    }
    std::printf("MoE cache fit tests passed\n");
    return 0;
}
