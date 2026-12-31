#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-mma-turbo.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"
#include "convert.cuh"
#include "kv-stream-span-tuner.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <vector>

struct ggml_cuda_kv_stream_resident_cache;

namespace {

constexpr size_t KV_STREAM_NO_REQUEST = std::numeric_limits<size_t>::max();
constexpr uint32_t KV_STREAM_NO_LAYER = std::numeric_limits<uint32_t>::max();
constexpr uint32_t KV_STREAM_COPY_BATCH_PAGES = 32;
constexpr uint32_t KV_STREAM_DECODE_SPAN_PAGES = KV_STREAM_COPY_BATCH_PAGES;

struct kv_stream_graph_request {
    const char * k_data = nullptr;
    const char * v_data = nullptr;
    size_t k_nb1 = 0;
    size_t k_nb2 = 0;
    size_t v_nb1 = 0;
    size_t v_nb2 = 0;
    int64_t n_head_kv = 0;
    int64_t token_begin = 0;
    int64_t token_count = 0;
    size_t k_row_bytes = 0;
    size_t v_row_bytes = 0;
    size_t k_head_bytes = 0;
    size_t k_bytes = 0;
    size_t v_offset = 0;
    size_t v_head_bytes = 0;
    size_t v_bytes = 0;
    uint32_t layer = 0;
    uint32_t slot = 0;
    uint32_t ready_slot = 0;
    bool mutable_tail = false;
    bool eligible = false;
    bool scheduled = false;
    bool consumed = false;
    bool deadline_sample = false;
};

} // namespace

struct ggml_cuda_kv_stream_transfer_ring {
    char * pool_data = nullptr;
    size_t page_bytes = 0;
    char * conversion_data = nullptr;
    size_t conversion_bytes = 0;
    uint32_t capacity_slots = 0;
    uint32_t active_slots = 0;
    uint32_t forced_decode_span_pages = 0;
    uint32_t graph_decode_span_pages = UINT32_MAX;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t producer_ready = nullptr;
    cudaEvent_t eval_start = nullptr;
    cudaEvent_t eval_end = nullptr;
    cudaEvent_t copy_sample_start = nullptr;
    cudaEvent_t copy_sample_end = nullptr;
    std::vector<cudaEvent_t> ready;
    std::vector<cudaEvent_t> consumed;
    std::vector<uint8_t> slot_used;
    std::vector<size_t> slot_request;
    uint32_t * ready_flags_host = nullptr;
    uint32_t * ready_flags_device = nullptr;
    uint64_t * deadline_counters_host = nullptr;
    uint64_t * deadline_counters_device = nullptr;

    bool graph_active = false;
    bool graph_decode = true;
    ggml_cuda_kv_stream_span_tuner span_tuner;
    uint32_t graph_layer_count = 0;
    uint32_t current_layer = KV_STREAM_NO_LAYER;
    size_t next_request = 0;
    ggml_cuda_kv_stream_resident_cache * graph_resident_cache = nullptr;
    std::vector<kv_stream_graph_request> graph_requests;
    std::unordered_map<const void *, uint32_t> graph_layer_by_k;
    std::unordered_map<const void *, std::vector<size_t>> graph_request_by_k_page;

    uint64_t asynchronous_page_uploads = 0;
    uint64_t host_to_device_copy_commands = 0;
    uint64_t compute_stream_waits = 0;
    uint64_t stage_slot_reuses = 0;
    uint64_t cross_layer_prefetches = 0;
    uint32_t current_occupancy = 0;
    uint32_t ring_peak_occupancy = 0;
    uint32_t current_ring_peak_occupancy = 0;
    uint32_t last_ring_peak_occupancy = 0;
    uint64_t current_epoch_uploads = 0;
    double last_copy_engine_busy_ratio = 0.0;
    uint32_t copy_sample_uploads = 0;
    bool timing_pending = false;
    bool timing_current = false;
    bool last_graph_decode = false;
    bool last_graph_bounded = false;
    bool last_graph_streamed = false;
    bool copy_sample_recorded = false;
};

ggml_cuda_kv_stream_transfer_ring * ggml_cuda_kv_stream_transfer_ring_new(
        void * pool_data, size_t page_bytes, uint32_t stage_slots,
        void * conversion_data, size_t conversion_bytes,
        uint32_t forced_decode_span_pages) {
    if (pool_data == nullptr || page_bytes == 0 || stage_slots == 0 ||
            (conversion_bytes != 0 && conversion_data == nullptr)) {
        return nullptr;
    }

    auto * ring = new ggml_cuda_kv_stream_transfer_ring;
    ring->pool_data = static_cast<char *>(pool_data);
    ring->page_bytes = page_bytes;
    ring->conversion_data = static_cast<char *>(conversion_data);
    ring->conversion_bytes = conversion_bytes;
    ring->capacity_slots = stage_slots;
    ring->active_slots = stage_slots;
    ring->ready.resize(stage_slots, nullptr);
    ring->forced_decode_span_pages = forced_decode_span_pages;
    ring->consumed.resize(stage_slots, nullptr);
    ring->slot_used.resize(stage_slots, 0);
    ring->slot_request.resize(stage_slots, KV_STREAM_NO_REQUEST);

    auto cleanup = [&]() {
        for (cudaEvent_t event : ring->ready) {
            if (event != nullptr) {
                (void) cudaEventDestroy(event);
            }
        }
        for (cudaEvent_t event : ring->consumed) {
            if (event != nullptr) {
                (void) cudaEventDestroy(event);
            }
        }
        if (ring->producer_ready != nullptr) {
            (void) cudaEventDestroy(ring->producer_ready);
        }
        if (ring->eval_start != nullptr) {
            (void) cudaEventDestroy(ring->eval_start);
        }
        if (ring->eval_end != nullptr) {
            (void) cudaEventDestroy(ring->eval_end);
        }
        if (ring->copy_sample_start != nullptr) {
            (void) cudaEventDestroy(ring->copy_sample_start);
        }
        if (ring->copy_sample_end != nullptr) {
            (void) cudaEventDestroy(ring->copy_sample_end);
        }
        if (ring->copy_stream != nullptr) {
            (void) cudaStreamDestroy(ring->copy_stream);
        }
        if (ring->ready_flags_host != nullptr) {
            (void) cudaFreeHost(ring->ready_flags_host);
        }
        if (ring->deadline_counters_host != nullptr) {
            (void) cudaFreeHost(ring->deadline_counters_host);
        }
        delete ring;
    };

    if (cudaHostAlloc(reinterpret_cast<void **>(&ring->ready_flags_host),
            stage_slots*sizeof(uint32_t), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void **>(&ring->ready_flags_device),
            ring->ready_flags_host, 0) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void **>(&ring->deadline_counters_host),
            2*sizeof(uint64_t), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void **>(&ring->deadline_counters_device),
            ring->deadline_counters_host, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        cleanup();
        return nullptr;
    }
    std::fill_n(ring->ready_flags_host, stage_slots, 0u);
    std::fill_n(ring->deadline_counters_host, 2, uint64_t(0));

    if (cudaStreamCreateWithFlags(&ring->copy_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ring->producer_ready, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreate(&ring->eval_start) != cudaSuccess ||
        cudaEventCreate(&ring->eval_end) != cudaSuccess ||
        cudaEventCreate(&ring->copy_sample_start) != cudaSuccess ||
        cudaEventCreate(&ring->copy_sample_end) != cudaSuccess) {
        (void) cudaGetLastError();
        cleanup();
        return nullptr;
    }
    for (uint32_t slot = 0; slot < stage_slots; ++slot) {
        if (cudaEventCreateWithFlags(&ring->ready[slot], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ring->consumed[slot], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            cleanup();
            return nullptr;
        }
    }
    return ring;
}

void ggml_cuda_kv_stream_transfer_ring_free(ggml_cuda_kv_stream_transfer_ring * ring) {
    if (ring == nullptr) {
        return;
    }
    CUDA_CHECK(cudaStreamSynchronize(ring->copy_stream));
    for (cudaEvent_t event : ring->ready) {
        CUDA_CHECK(cudaEventDestroy(event));
    }
    for (cudaEvent_t event : ring->consumed) {
        CUDA_CHECK(cudaEventDestroy(event));
    }
    CUDA_CHECK(cudaEventDestroy(ring->producer_ready));
    CUDA_CHECK(cudaEventDestroy(ring->eval_start));
    CUDA_CHECK(cudaEventDestroy(ring->eval_end));
    CUDA_CHECK(cudaEventDestroy(ring->copy_sample_start));
    CUDA_CHECK(cudaEventDestroy(ring->copy_sample_end));
    CUDA_CHECK(cudaStreamDestroy(ring->copy_stream));
    CUDA_CHECK(cudaFreeHost(ring->ready_flags_host));
    CUDA_CHECK(cudaFreeHost(ring->deadline_counters_host));
    delete ring;
}

bool ggml_cuda_kv_stream_transfer_ring_set_active_slots(
        ggml_cuda_kv_stream_transfer_ring * ring, uint32_t stage_slots) {
    if (ring == nullptr || stage_slots == 0 || stage_slots > ring->capacity_slots) {
        return false;
    }
    if (ring->active_slots != stage_slots) {
        ring->span_tuner.reset();
        ring->timing_pending = false;
        ring->timing_current = false;
    }
    ring->active_slots = stage_slots;
    return true;
}

void ggml_cuda_kv_stream_transfer_ring_set_conversion_data(
        ggml_cuda_kv_stream_transfer_ring * ring, void * conversion_data) {
    if (ring != nullptr) {
        ring->conversion_data = static_cast<char *>(conversion_data);
    }
}

void ggml_cuda_kv_stream_transfer_ring_reset_span_tuner(
        ggml_cuda_kv_stream_transfer_ring * ring) {
    if (ring != nullptr) {
        ring->span_tuner.reset();
        ring->timing_pending = false;
        ring->timing_current = false;
    }
}

bool ggml_cuda_kv_stream_transfer_ring_observe_decode_latency(
        ggml_cuda_kv_stream_transfer_ring * ring, double elapsed_ms) {
    if (ring == nullptr) {
        return false;
    }
    if (ring->forced_decode_span_pages != 0) {
        return true;
    }
    const bool was_selected = ring->span_tuner.selected();
    ring->span_tuner.observe(
        elapsed_ms, ring->last_graph_decode && ring->last_graph_streamed,
        ring->last_graph_bounded);
    if (!was_selected && ring->span_tuner.selected()) {
        GGML_LOG_WARN(
            "%s: selected %s decode spans from end-to-end latency "
            "(unbounded %.3f ms, %u-page %.3f ms)\n",
            __func__, ring->span_tuner.use_bounded() ? "bounded" : "unbounded",
            ring->span_tuner.unbounded_average_ms(), KV_STREAM_DECODE_SPAN_PAGES,
            ring->span_tuner.bounded_average_ms());
    }
    return true;
}

ggml_cuda_kv_stream_transfer_stats ggml_cuda_kv_stream_transfer_ring_get_stats(
        const ggml_cuda_kv_stream_transfer_ring * ring) {
    if (ring == nullptr) {
        return {};
    }
    return {
        ring->asynchronous_page_uploads,
        ring->host_to_device_copy_commands,
        ring->compute_stream_waits,
        ring->stage_slot_reuses,
        ring->cross_layer_prefetches,
        ring->deadline_counters_host[0],
        ring->deadline_counters_host[1],
        ring->ring_peak_occupancy,
    };
}

struct ggml_cuda_kv_stream_resident_cache {
    char * pool_data = nullptr;
    size_t pool_bytes = 0;
    size_t scratch_bytes = 0;
    size_t page_bytes = 0;
    uint32_t layer_count = 0;
    uint32_t page_tokens = 0;
    uint32_t resident_pages_per_layer = 0;
    uint32_t decode_active_pages = 0;
    uint32_t next_layer = 0;
    std::vector<uint32_t> layer_pages;
    std::vector<size_t> layer_offsets;
    std::unordered_map<const void *, uint32_t> layer_by_k;
    std::unordered_map<const void *, uint32_t> layer_by_data;
    std::unordered_map<const void *, void *> mirror_by_data;
    std::vector<uint8_t> loaded;
    std::vector<uint8_t> dirty;
    std::vector<uint8_t> precise_dirty_tracking;
    std::vector<int64_t> dirty_rows;
    std::vector<uint32_t> mutable_pages;
    bool all_pages_mutable = false;
    ggml_cuda_kv_stream_resident_stats stats;
};

static bool kv_stream_resident_cache_layout(
        const ggml_cuda_kv_stream_resident_cache * cache,
        size_t pool_bytes,
        size_t scratch_bytes,
        uint32_t decode_active_pages,
        uint32_t & resident_pages_per_layer,
        std::vector<uint32_t> & layer_pages,
        std::vector<size_t> & layer_offsets) {
    if (cache == nullptr || scratch_bytes > pool_bytes ||
            scratch_bytes%cache->page_bytes != 0) {
        return false;
    }
    const size_t resident_pages_total =
        (pool_bytes - scratch_bytes)/cache->page_bytes;
    const size_t pages_per_layer = resident_pages_total/cache->layer_count;
    if (pages_per_layer > UINT32_MAX ||
            pages_per_layer > std::numeric_limits<size_t>::max()/cache->layer_count) {
        return false;
    }

    resident_pages_per_layer = uint32_t(pages_per_layer);
    const size_t controlled_resident_pages = pages_per_layer*cache->layer_count;
    layer_pages.assign(cache->layer_count, resident_pages_per_layer);
    if (decode_active_pages > resident_pages_per_layer) {
        const uint64_t total_active_pages =
            uint64_t(decode_active_pages)*cache->layer_count;
        if (total_active_pages < controlled_resident_pages) {
            return false;
        }
        const uint64_t streamed_pages =
            total_active_pages - controlled_resident_pages;
        const uint64_t ring_pages = scratch_bytes/cache->page_bytes;
        if (ring_pages == 0 || streamed_pages == 0) {
            return false;
        }

        // Reduce the number of split-attention layers while each streamed
        // working set fits in both the shared ring and the active pages owned
        // by one layer. When even one split per model layer exceeds the ring,
        // that layer streams in multiple waves. Spread split layers across
        // model order so resident layers provide prefetch windows.
        const auto ceil_div = [](uint64_t numerator, uint64_t denominator) {
            return numerator/denominator + (numerator%denominator != 0);
        };
        const uint64_t splits_for_ring = ceil_div(streamed_pages, ring_pages);
        const uint64_t splits_for_layer_capacity =
            ceil_div(streamed_pages, decode_active_pages);
        const uint64_t ring_bounded_splits =
            std::min<uint64_t>(cache->layer_count, splits_for_ring);
        const uint64_t split_layers_wide =
            std::max(ring_bounded_splits, splits_for_layer_capacity);
        if (split_layers_wide == 0 || split_layers_wide > cache->layer_count) {
            return false;
        }
        const uint32_t split_layers = uint32_t(split_layers_wide);
        const uint64_t base_streamed = streamed_pages/split_layers;
        const uint64_t remainder = streamed_pages%split_layers;
        layer_pages.assign(cache->layer_count, decode_active_pages);
        for (uint32_t split = 0; split < split_layers; ++split) {
            const uint32_t layer = uint32_t(
                uint64_t(split)*cache->layer_count/split_layers);
            const uint64_t layer_streamed = base_streamed + (split < remainder ? 1 : 0);
            if (layer_streamed > decode_active_pages) {
                return false;
            }
            layer_pages[layer] = decode_active_pages - uint32_t(layer_streamed);
        }
    }

    layer_offsets.assign(size_t(cache->layer_count) + 1, 0);
    for (uint32_t layer = 0; layer < cache->layer_count; ++layer) {
        layer_offsets[layer + 1] = layer_offsets[layer] + layer_pages[layer];
    }
    return layer_offsets.back() == controlled_resident_pages;
}

static size_t kv_stream_resident_index(
        const ggml_cuda_kv_stream_resident_cache * cache,
        uint32_t layer,
        uint32_t page) {
    GGML_ASSERT(layer < cache->layer_count && page < cache->layer_pages[layer]);
    return cache->layer_offsets[layer] + page;
}

ggml_cuda_kv_stream_resident_cache * ggml_cuda_kv_stream_resident_cache_new(
        void * pool_data, size_t pool_bytes, size_t scratch_bytes, size_t page_bytes,
        uint32_t layer_count, uint32_t page_tokens) {
    if (pool_data == nullptr || scratch_bytes == 0 || scratch_bytes >= pool_bytes ||
            page_bytes == 0 || scratch_bytes%page_bytes != 0 ||
            layer_count == 0 || page_tokens != 256) {
        return nullptr;
    }

    const size_t resident_pages = (pool_bytes - scratch_bytes)/(page_bytes*layer_count);
    if (resident_pages == 0 || resident_pages > UINT32_MAX) {
        return nullptr;
    }

    auto * cache = new ggml_cuda_kv_stream_resident_cache;
    cache->pool_data = static_cast<char *>(pool_data);
    cache->pool_bytes = pool_bytes;
    cache->scratch_bytes = scratch_bytes;
    cache->page_bytes = page_bytes;
    cache->layer_count = layer_count;
    cache->page_tokens = page_tokens;
    cache->resident_pages_per_layer = resident_pages;
    cache->layer_pages.assign(layer_count, uint32_t(resident_pages));
    cache->layer_offsets.resize(size_t(layer_count) + 1);
    for (uint32_t layer = 0; layer <= layer_count; ++layer) {
        cache->layer_offsets[layer] = size_t(layer)*resident_pages;
    }
    cache->loaded.resize(cache->layer_offsets.back(), 0);
    cache->dirty.resize(cache->layer_offsets.back(), 0);
    cache->precise_dirty_tracking.resize(layer_count, 0);
    return cache;
}

void ggml_cuda_kv_stream_resident_cache_free(ggml_cuda_kv_stream_resident_cache * cache) {
    delete cache;
}

void ggml_cuda_kv_stream_resident_cache_reset(ggml_cuda_kv_stream_resident_cache * cache) {
    if (cache == nullptr) {
        return;
    }
    std::fill(cache->loaded.begin(), cache->loaded.end(), 0);
    std::fill(cache->dirty.begin(), cache->dirty.end(), 0);
    std::fill(cache->precise_dirty_tracking.begin(), cache->precise_dirty_tracking.end(), 0);
    cache->dirty_rows.clear();
    cache->mutable_pages.clear();
    cache->all_pages_mutable = false;
    cache->layer_by_k.clear();
    cache->layer_by_data.clear();
    cache->mirror_by_data.clear();
    cache->next_layer = 0;
    cache->stats = {};
}

bool ggml_cuda_kv_stream_resident_cache_reshape(
        ggml_cuda_kv_stream_resident_cache * cache,
        size_t pool_bytes,
        size_t scratch_bytes,
        uint32_t active_pages_per_layer) {
    if (cache == nullptr) {
        return false;
    }

    // KV_STREAM_KEEP in any position leaves that dimension untouched, so one
    // entry point covers a pool resize, a scratch repartition, a decode layout
    // switch, and any combination of them.
    if (pool_bytes == KV_STREAM_KEEP_BYTES) {
        pool_bytes = cache->pool_bytes;
    }
    if (scratch_bytes == KV_STREAM_KEEP_BYTES) {
        scratch_bytes = cache->scratch_bytes;
    }
    if (active_pages_per_layer == KV_STREAM_KEEP_PAGES) {
        active_pages_per_layer = cache->decode_active_pages;
    }

    uint32_t pages_per_layer = 0;
    std::vector<uint32_t> layer_pages;
    std::vector<size_t> layer_offsets;
    if (!kv_stream_resident_cache_layout(
            cache, pool_bytes, scratch_bytes, active_pages_per_layer,
            pages_per_layer, layer_pages, layer_offsets)) {
        return false;
    }

    const bool pool_changed = cache->pool_bytes != pool_bytes;
    const bool scratch_changed = cache->scratch_bytes != scratch_bytes;
    const bool layout_changed = cache->layer_pages != layer_pages;
    cache->pool_bytes = pool_bytes;
    cache->decode_active_pages = active_pages_per_layer;
    cache->resident_pages_per_layer = pages_per_layer;
    if (!scratch_changed && !layout_changed) {
        return true;
    }

    // Publish the scratch boundary and the layout together. Both change
    // physical K/V addresses, so one invalidation is required; applying them
    // separately would discard and reload the same resident working set twice.
    // Resident storage uses separate contiguous K and V planes per layer, so a
    // layout change moves both the layer base and the V-plane boundary and
    // page-sized byte slots cannot be migrated. Reload lazily from the
    // authoritative host cache instead.
    cache->scratch_bytes = scratch_bytes;
    cache->layer_pages = std::move(layer_pages);
    cache->layer_offsets = std::move(layer_offsets);
    cache->loaded.assign(cache->layer_offsets.back(), 0);
    cache->dirty.assign(cache->layer_offsets.back(), 0);
    cache->precise_dirty_tracking.assign(cache->layer_count, 0);
    cache->dirty_rows.clear();
    cache->mutable_pages.clear();
    cache->all_pages_mutable = false;
    cache->layer_by_k.clear();
    cache->layer_by_data.clear();
    cache->mirror_by_data.clear();
    cache->next_layer = 0;
    if (pool_changed || scratch_changed) {
        cache->stats = {};
    }
    return true;
}

uint32_t ggml_cuda_kv_stream_resident_cache_pages_per_layer(
        const ggml_cuda_kv_stream_resident_cache * cache) {
    return cache == nullptr ? 0 : cache->resident_pages_per_layer;
}

uint32_t ggml_cuda_kv_stream_resident_cache_decode_active_pages(
        const ggml_cuda_kv_stream_resident_cache * cache) {
    return cache == nullptr ? 0 : cache->decode_active_pages;
}

ggml_cuda_kv_stream_resident_stats ggml_cuda_kv_stream_resident_cache_get_stats(
        const ggml_cuda_kv_stream_resident_cache * cache) {
    return cache == nullptr ? ggml_cuda_kv_stream_resident_stats{} : cache->stats;
}

bool ggml_cuda_kv_stream_resident_cache_mark_dirty_rows(
        ggml_cuda_kv_stream_resident_cache * cache,
        const int64_t * rows, size_t count) {
    if (cache == nullptr || (rows == nullptr && count != 0)) {
        return false;
    }

    cache->mutable_pages.clear();
    cache->all_pages_mutable = false;
    if (count == 0) {
        cache->dirty_rows.clear();
    } else {
        cache->dirty_rows.assign(rows, rows + count);
    }
    std::fill(cache->dirty.begin(), cache->dirty.end(), 0);
    for (uint32_t layer = 0; layer < cache->layer_count; ++layer) {
        cache->precise_dirty_tracking[layer] = 1;
    }
    for (size_t i = 0; i < count; ++i) {
        if (rows[i] < 0) {
            cache->all_pages_mutable = true;
            std::fill(cache->dirty.begin(), cache->dirty.end(), 1);
            return true;
        }
        const uint32_t page = uint32_t(uint64_t(rows[i])/cache->page_tokens);
        if (std::find(cache->mutable_pages.begin(), cache->mutable_pages.end(), page) ==
                cache->mutable_pages.end()) {
            cache->mutable_pages.push_back(page);
        }
        for (uint32_t layer = 0; layer < cache->layer_count; ++layer) {
            if (page < cache->layer_pages[layer]) {
                cache->dirty[kv_stream_resident_index(cache, layer, page)] = 1;
            }
        }
    }
    return true;
}

bool ggml_cuda_kv_stream_resident_cache_all_layers_fit(
        const ggml_cuda_kv_stream_resident_cache * cache,
        uint32_t active_pages) {
    if (cache == nullptr || active_pages == 0) {
        return false;
    }
    return std::all_of(cache->layer_pages.begin(), cache->layer_pages.end(),
        [active_pages](uint32_t pages) { return pages >= active_pages; });
}

bool ggml_cuda_kv_stream_resident_cache_get_mirror(
        ggml_cuda_kv_stream_resident_cache * cache,
        const ggml_tensor * target,
        void ** data) {
    if (cache == nullptr || target == nullptr || data == nullptr ||
            cache->dirty_rows.empty()) {
        return false;
    }
    const auto layer_it = cache->layer_by_data.find(target->data);
    const auto mirror_it = cache->mirror_by_data.find(target->data);
    if (layer_it == cache->layer_by_data.end() || mirror_it == cache->mirror_by_data.end()) {
        return false;
    }
    const uint64_t capacity = uint64_t(cache->layer_pages[layer_it->second])*cache->page_tokens;
    for (const int64_t row : cache->dirty_rows) {
        if (row < 0 || uint64_t(row) >= capacity) {
            return false;
        }
    }
    *data = mirror_it->second;
    return true;
}

void ggml_cuda_kv_stream_resident_cache_mark_mirrored(
        ggml_cuda_kv_stream_resident_cache * cache,
        const ggml_tensor * target) {
    if (cache == nullptr || target == nullptr) {
        return;
    }
    const auto layer_it = cache->layer_by_data.find(target->data);
    if (layer_it == cache->layer_by_data.end()) {
        return;
    }
    const uint32_t layer = layer_it->second;
    for (const int64_t row : cache->dirty_rows) {
        if (row < 0) {
            return;
        }
        const uint32_t page = uint32_t(uint64_t(row)/cache->page_tokens);
        if (page < cache->layer_pages[layer]) {
            cache->dirty[kv_stream_resident_index(cache, layer, page)] = 0;
        }
    }
}

void ggml_cuda_kv_stream_resident_cache_mark_dirty(
        ggml_cuda_kv_stream_resident_cache * cache,
        const ggml_tensor * target, const ggml_tensor * indices) {
    if (cache == nullptr || target == nullptr || indices == nullptr) {
        return;
    }
    const auto layer_it = cache->layer_by_data.find(target->data);
    if (layer_it == cache->layer_by_data.end()) {
        return;
    }
    const uint32_t layer = layer_it->second;
    GGML_ASSERT(layer < cache->layer_count);
    if (indices->buffer == nullptr || !ggml_backend_buffer_is_host(indices->buffer) ||
            !ggml_is_contiguous(indices) ||
            (indices->type != GGML_TYPE_I32 && indices->type != GGML_TYPE_I64)) {
        return;
    }

    cache->precise_dirty_tracking[layer] = 1;
    const size_t begin = cache->layer_offsets[layer];
    const size_t end = cache->layer_offsets[layer + 1];
    const size_t count = ggml_nelements(indices);
    for (size_t i = 0; i < count; ++i) {
        const int64_t row = indices->type == GGML_TYPE_I32 ?
            static_cast<const int32_t *>(indices->data)[i] :
            static_cast<const int64_t *>(indices->data)[i];
        if (row < 0) {
            std::fill(cache->dirty.begin() + begin, cache->dirty.begin() + end, 1);
            return;
        }
        const uint64_t page = uint64_t(row)/cache->page_tokens;
        if (page < cache->layer_pages[layer]) {
            cache->dirty[begin + page] = 1;
        }
    }
}

static uint32_t kv_stream_resident_layer(
        ggml_cuda_kv_stream_resident_cache * cache, const void * k_key) {
    GGML_ASSERT(cache != nullptr);
    auto [it, inserted] = cache->layer_by_k.emplace(k_key, cache->next_layer);
    if (inserted) {
        GGML_ASSERT(cache->next_layer < cache->layer_count);
        ++cache->next_layer;
    }
    return it->second;
}

static bool kv_stream_page_mutable(
        const ggml_cuda_kv_stream_resident_cache * cache,
        uint32_t page) {
    return cache->all_pages_mutable ||
        std::find(cache->mutable_pages.begin(), cache->mutable_pages.end(), page) !=
            cache->mutable_pages.end();
}

namespace {

constexpr int KV_STREAM_HEAD_DIM = 256;
constexpr int KV_STREAM_MAX_PARTS_PER_CHUNK = 16;
constexpr int KV_STREAM_QUERY_WORKSPACE_TOKENS = 256;

static int kv_stream_parts_per_chunk() {
    static const int parts = []() {
        const char * value = getenv("GGML_CUDA_KV_STREAM_PARTS");
        const int parsed = value == nullptr ? 16 : atoi(value);
        return parsed == 2 || parsed == 4 || parsed == 8 || parsed == 16 ? parsed : 16;
    }();
    return parts;
}

static int64_t kv_stream_block_tokens(const ggml_tensor * dst, size_t stage_bytes) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const size_t k_row_bytes = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row_bytes = ggml_row_size(V->type, V->ne[0]);
    const size_t bytes_per_token = k_row_bytes*K->ne[2] + v_row_bytes*V->ne[2];
    if (bytes_per_token == 0) {
        return 0;
    }

    int64_t tokens = std::min<int64_t>(K->ne[1], stage_bytes/bytes_per_token);
    tokens = tokens/FATTN_KQ_STRIDE*FATTN_KQ_STRIDE;
    while (tokens > 0) {
        const size_t k_bytes = k_row_bytes*tokens*K->ne[2];
        const size_t v_offset = GGML_PAD(k_bytes, 128);
        const size_t v_bytes = v_row_bytes*tokens*V->ne[2];
        if (v_offset <= stage_bytes && v_bytes <= stage_bytes - v_offset) {
            return tokens;
        }
        tokens -= FATTN_KQ_STRIDE;
    }
    return 0;
}

template<int D>
static __global__ void kv_stream_accumulate_chunk_results(
        const float * parts,
        const float2 * meta,
        float * accumulator,
        float2 * accumulator_meta,
        int nrows,
        bool initialize,
        int nparts) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= nrows || tid >= D) {
        return;
    }
    ggml_cuda_pdl_sync();

    __shared__ float old_maximum;
    __shared__ float maximum;
    __shared__ float old_scale;
    __shared__ float denominator;

    const int base = row*nparts;
    if (tid == 0) {
        old_maximum = initialize ? -FLT_MAX : accumulator_meta[row].x;
        maximum = old_maximum;
        for (int part = 0; part < nparts; ++part) {
            maximum = fmaxf(maximum, meta[base + part].x);
        }

        old_scale = initialize ? 0.0f : expf(old_maximum - maximum);
        denominator = initialize ? 0.0f : old_scale*accumulator_meta[row].y;
        for (int part = 0; part < nparts; ++part) {
            const float weight = expf(meta[base + part].x - maximum);
            denominator += weight*meta[base + part].y;
        }
        accumulator_meta[row] = make_float2(maximum, denominator);
    }
    __syncthreads();

    float numerator = initialize ? 0.0f : old_scale*accumulator[row*D + tid];
    for (int part = 0; part < nparts; ++part) {
        const float weight = expf(meta[base + part].x - maximum);
        numerator += weight*parts[(base + part)*D + tid];
    }
    accumulator[row*D + tid] = numerator;
}

template<int D>
static __global__ void kv_stream_normalize_chunk_results(
        const float * accumulator,
        const float2 * accumulator_meta,
        float * dst,
        int nrows) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= nrows || tid >= D) {
        return;
    }
    ggml_cuda_pdl_sync();

    // A row whose mask is entirely -inf (e.g. a padding row filled in just to
    // round the grid out to a uniform block/row count, never written back to
    // the real output) has a zero softmax normalizer here. Guard the divide
    // so that stays a harmless zero rather than a silent NaN/Inf that could
    // propagate if such a row's output were ever read by mistake.
    const float denom = accumulator_meta[row].y;
    dst[row*D + tid] = denom > 0.0f ? accumulator[row*D + tid]/denom : 0.0f;
}

#ifdef GGML_CUDA_FA_ALL_QUANTS
using kv_stream_native_partial_fn = void (*)(
    ggml_backend_cuda_context &, ggml_tensor *, float *, float2 *, int);

template<ggml_type type_K>
static kv_stream_native_partial_fn kv_stream_resolve_native_partial_for_v(ggml_type type_v) {
    // TurboQuant cross-type native kernels are only instantiated for a
    // deliberately narrow set of pairings (turbo K/V combined with {f16,
    // q8_0} and with each other) - see fattn-vec.cuh's EXTERN_DECL_FATTN_VEC_CASE
    // blocks for turbo2/3/4/5/6. Every other case below must be compile-time
    // excluded (if constexpr, not a runtime check) whenever it isn't one of
    // those instantiated pairs, or taking the function's address would be an
    // undefined reference at link time for a pairing nobody built.
    constexpr bool k_is_turbo =
        type_K == GGML_TYPE_TURBO2_0 || type_K == GGML_TYPE_TURBO3_0 || type_K == GGML_TYPE_TURBO4_0 ||
        type_K == GGML_TYPE_TURBO5_0 || type_K == GGML_TYPE_TURBO6_0;
    switch (type_v) {
        case GGML_TYPE_F16:
            return &ggml_cuda_flash_attn_ext_vec_partial_case<
                KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_F16>;
        case GGML_TYPE_Q4_0:
            if constexpr (!k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_Q4_0>;
            }
            return nullptr;
        case GGML_TYPE_Q4_1:
            if constexpr (!k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_Q4_1>;
            }
            return nullptr;
        case GGML_TYPE_Q5_0:
            if constexpr (!k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_Q5_0>;
            }
            return nullptr;
        case GGML_TYPE_Q5_1:
            if constexpr (!k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_Q5_1>;
            }
            return nullptr;
        case GGML_TYPE_Q8_0:
            return &ggml_cuda_flash_attn_ext_vec_partial_case<
                KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_Q8_0>;
        case GGML_TYPE_BF16:
            if constexpr (!k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_BF16>;
            }
            return nullptr;
        case GGML_TYPE_TURBO2_0:
            if constexpr (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_Q8_0 || k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_TURBO2_0>;
            }
            return nullptr;
        case GGML_TYPE_TURBO3_0:
            if constexpr (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_Q8_0 || k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_TURBO3_0>;
            }
            return nullptr;
        case GGML_TYPE_TURBO4_0:
            if constexpr (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_Q8_0 || k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_TURBO4_0>;
            }
            return nullptr;
        case GGML_TYPE_TURBO5_0:
            if constexpr (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_Q8_0 || k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_TURBO5_0>;
            }
            return nullptr;
        case GGML_TYPE_TURBO6_0:
            if constexpr (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_Q8_0 || k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_TURBO6_0>;
            }
            return nullptr;
        default:
            return nullptr;
    }
}

static kv_stream_native_partial_fn kv_stream_resolve_native_partial(
        ggml_type type_k, ggml_type type_v) {
#define KV_STREAM_NATIVE_K_CASE(type_K) \
        case type_K: return kv_stream_resolve_native_partial_for_v<type_K>(type_v)
    switch (type_k) {
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_F16);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_Q4_0);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_Q4_1);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_Q5_0);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_Q5_1);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_Q8_0);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_BF16);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_TURBO2_0);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_TURBO3_0);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_TURBO4_0);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_TURBO5_0);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_TURBO6_0);
        default: return nullptr;
    }
#undef KV_STREAM_NATIVE_K_CASE
}
#endif // GGML_CUDA_FA_ALL_QUANTS

} // namespace

struct ggml_backend_cuda_kv_stream_type_capabilities
ggml_backend_cuda_kv_stream_get_type_capabilities(ggml_type type) {
    ggml_backend_cuda_kv_stream_type_capabilities result{};

    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        // TurboQuant: WHT-rotated, per-group nearest-centroid quantized K/V
        // types. Real backing storage (storage=true falls out below, since
        // they aren't the Q8_1/Q8_K auxiliary types), writable directly from
        // F32 via set_rows_cuda_turbo{2,3,4,5,6} (set-rows.cu), and dequantizable
        // to F16 via ggml_get_to_fp16_cuda (convert.cu) - so they qualify for
        // ATTENTION_F16 mode below whenever direct_attention isn't available
        // for a given pair (see the direct_attention switch below - a native
        // kernel exists but is only instantiated for a subset of type pairs).
        // The F16 round-trip is correct as-is regardless: Q is unconditionally
        // pre-rotated at the graph level whenever K/V is a turbo type
        // (llama-graph.cpp), and turbo's dequantize functions deliberately
        // do not invert that rotation, so <dequantized-to-F16 K, pre-rotated
        // Q> is exactly right with no extra work.
        case GGML_TYPE_TURBO2_0:
        case GGML_TYPE_TURBO3_0:
        case GGML_TYPE_TURBO4_0:
        case GGML_TYPE_TURBO5_0:
        case GGML_TYPE_TURBO6_0:
            result.classified = true;
            break;
        default:
            return result;
    }

    result.storage = type != GGML_TYPE_Q8_1 && type != GGML_TYPE_Q8_K;

    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_TURBO2_0:
        case GGML_TYPE_TURBO3_0:
        case GGML_TYPE_TURBO4_0:
        case GGML_TYPE_TURBO5_0:
        case GGML_TYPE_TURBO6_0:
            result.online_write = true;
            break;
        default:
            break;
    }

    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_TURBO2_0:
        case GGML_TYPE_TURBO3_0:
        case GGML_TYPE_TURBO4_0:
        case GGML_TYPE_TURBO5_0:
        case GGML_TYPE_TURBO6_0:
            result.decode_f16 = true;
            break;
        default:
            break;
    }

    switch (type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        // TurboQuant: a native decode-inline attention kernel already exists
        // for turbo K/V (fattn-vec.cuh, plus a fused MMA path in
        // fattn-mma-f16.cuh) and is used unconditionally by the ordinary
        // non-streaming FA dispatch - the comment above the `classified`
        // switch previously claiming no such kernel exists was stale. Only
        // instantiated for turbo paired with {f16, q8_0, turbo2, turbo3,
        // turbo4, turbo5, turbo6} (see kv_stream_resolve_native_partial_for_v below, which
        // gates on exactly this set); other pairings fall back to
        // ATTENTION_F16 via the storage/online_write/decode_f16 capabilities
        // set above.
        case GGML_TYPE_TURBO2_0:
        case GGML_TYPE_TURBO3_0:
        case GGML_TYPE_TURBO4_0:
        case GGML_TYPE_TURBO5_0:
        case GGML_TYPE_TURBO6_0:
            result.direct_attention = true;
            break;
        default:
            break;
    }

    result.requires_initialization =
        type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ2_S;
    result.requires_importance_matrix =
        type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
        type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M;
    result.auxiliary = type == GGML_TYPE_Q8_1 || type == GGML_TYPE_Q8_K;
    return result;
}

#ifdef GGML_CUDA_FA_ALL_QUANTS
// The original direct_attention type set (F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0)
// is a fully-connected cross product - every pair among them has a native
// kernel instantiated. TurboQuant breaks that assumption: turbo only pairs
// natively with {f16, q8_0, turbo2, turbo3, turbo4, turbo5, turbo6} (see
// kv_stream_resolve_native_partial_for_v above), not with Q4_0/Q4_1/Q5_0/
// Q5_1/BF16. direct_attention is a per-type capability flag, so without this
// explicit pairwise check, get_attention_mode would wrongly select DIRECT
// for e.g. (Q4_0, TURBO2_0) - a pair with no instantiated kernel - and hit
// the GGML_ASSERT in ggml_cuda_flash_attn_ext_streamed that guards against
// exactly that.
static bool kv_stream_direct_attention_pair_supported(ggml_type type_k, ggml_type type_v) {
    const auto is_turbo = [](ggml_type t) {
        return t == GGML_TYPE_TURBO2_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO4_0 ||
               t == GGML_TYPE_TURBO5_0 || t == GGML_TYPE_TURBO6_0;
    };
    if (!is_turbo(type_k) && !is_turbo(type_v)) {
        return true;
    }
    const auto turbo_compatible = [&](ggml_type t) {
        return t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || is_turbo(t);
    };
    return turbo_compatible(type_k) && turbo_compatible(type_v);
}
#endif // GGML_CUDA_FA_ALL_QUANTS

ggml_backend_cuda_kv_stream_attention_mode
ggml_backend_cuda_kv_stream_get_attention_mode(ggml_type type_k, ggml_type type_v) {
    const auto capabilities_k = ggml_backend_cuda_kv_stream_get_type_capabilities(type_k);
    const auto capabilities_v = ggml_backend_cuda_kv_stream_get_type_capabilities(type_v);
#ifdef GGML_CUDA_FA_ALL_QUANTS
    if (capabilities_k.direct_attention && capabilities_v.direct_attention &&
            kv_stream_direct_attention_pair_supported(type_k, type_v)) {
        return GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_DIRECT;
    }
#endif // GGML_CUDA_FA_ALL_QUANTS
    if (capabilities_k.storage && capabilities_v.storage &&
            capabilities_k.online_write && capabilities_v.online_write &&
            capabilities_k.decode_f16 && capabilities_v.decode_f16 &&
            !capabilities_k.requires_importance_matrix && !capabilities_v.requires_importance_matrix) {
        return GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_F16;
    }
    return GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_UNSUPPORTED;
}

// TurboQuant K/V storage zero-pads non-128-aligned head dims to the next
// multiple of 128 (see llama-kv-cache.cpp) so the WHT rotation always sees
// full 128-wide groups. Streaming page/workspace geometry must size rows
// off that padded width, not the raw model head_dim, or pages allocated
// here would be too small for what llama-kv-cache.cpp actually writes.
static inline uint32_t ggml_cuda_kv_stream_padded_head_dim(ggml_type type, uint32_t head_dim) {
    const bool is_turbo =
        type == GGML_TYPE_TURBO2_0 || type == GGML_TYPE_TURBO3_0 || type == GGML_TYPE_TURBO4_0 ||
        type == GGML_TYPE_TURBO5_0 || type == GGML_TYPE_TURBO6_0;
    if (!is_turbo) {
        return head_dim;
    }
    return ((head_dim + 127) / 128) * 128;
}

// NOTE: an earlier version of this function special-cased head_dim_v == 0 to
// mean "no separate V storage" for MLA-shaped (has_v == false) layers, on
// the assumption that such layers' attention op never needs a real V
// region. That assumption is wrong: DSV4's compressed-cache attention (see
// models/deepseek4.cpp, build_attn_mha called with k_all passed as BOTH K
// and V) and plain MLA's graph-reconstructed V (llama-graph.cpp) both feed
// a real, non-null V tensor into the streamed FLASH_ATTN_EXT op regardless
// of whether the persistent cache stores V separately - reserving zero V
// bytes in the page corrupted those reads. Confirmed empirically: streaming
// vs non-streaming KL-divergence on a real DeepSeek-V4 model showed a real,
// arena-size-independent mismatch (mean KLD 0.07, max 4.3) that vanished
// once this was reverted. Determining the *correct* V-region size for each
// K-only architecture (it's not simply head_dim_k, and not simply the raw
// model head_dim_v either - see llama_hparams::n_embd_head_v_mla() vs plain
// n_embd_head_v()) needs dedicated per-architecture investigation before
// any such special-casing is reintroduced.
bool ggml_cuda_kv_stream_page_bytes(
        ggml_type type_k, ggml_type type_v,
        uint32_t head_dim_k, uint32_t head_dim_v, uint32_t head_count,
        uint32_t page_tokens, size_t * page_bytes) {
    if (head_dim_k == 0 || head_dim_v == 0 || head_count == 0 || page_tokens == 0 || page_bytes == nullptr) {
        return false;
    }

    const auto capabilities_k = ggml_backend_cuda_kv_stream_get_type_capabilities(type_k);
    const auto capabilities_v = ggml_backend_cuda_kv_stream_get_type_capabilities(type_v);
    if (!capabilities_k.storage || !capabilities_v.storage) {
        return false;
    }

    const uint32_t stored_head_dim_k = ggml_cuda_kv_stream_padded_head_dim(type_k, head_dim_k);
    const uint32_t stored_head_dim_v = ggml_cuda_kv_stream_padded_head_dim(type_v, head_dim_v);

    const uint32_t block_size_k = ggml_blck_size(type_k);
    const uint32_t block_size_v = ggml_blck_size(type_v);
    if (block_size_k == 0 || block_size_v == 0 ||
            stored_head_dim_k % block_size_k != 0 || stored_head_dim_v % block_size_v != 0) {
        return false;
    }

    const size_t maximum = std::numeric_limits<size_t>::max();
    const size_t row_bytes_k = ggml_row_size(type_k, stored_head_dim_k);
    const size_t row_bytes_v = ggml_row_size(type_v, stored_head_dim_v);
    if (row_bytes_k > maximum/head_count || row_bytes_v > maximum/head_count) {
        return false;
    }
    const size_t token_bytes_k = row_bytes_k*head_count;
    const size_t token_bytes_v = row_bytes_v*head_count;
    if (token_bytes_k > maximum/page_tokens || token_bytes_v > maximum/page_tokens) {
        return false;
    }
    const size_t page_bytes_k = token_bytes_k*page_tokens;
    const size_t page_bytes_v = token_bytes_v*page_tokens;
    if (page_bytes_k > maximum - 127) {
        return false;
    }
    const size_t page_offset_v = (page_bytes_k + 127) & ~size_t(127);
    if (page_bytes_v > maximum - page_offset_v) {
        return false;
    }

    *page_bytes = page_offset_v + page_bytes_v;
    return true;
}

bool ggml_cuda_kv_stream_workspace_bytes(
        ggml_type type_k, ggml_type type_v,
        uint32_t head_dim_k, uint32_t head_dim_v, uint32_t head_count,
        uint32_t page_tokens, size_t * workspace_bytes) {
    if (workspace_bytes == nullptr) {
        return false;
    }
    const auto mode =
        ggml_backend_cuda_kv_stream_get_attention_mode(type_k, type_v);
    if (mode == GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_DIRECT) {
        *workspace_bytes = 0;
        return true;
    }
    if (mode != GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_F16) {
        return false;
    }
    // The F16 conversion workspace must match the row width Q is padded/rotated
    // to at the graph level, which for turbo K/V is the padded (not raw) head
    // dim - see ggml_cuda_kv_stream_padded_head_dim().
    const uint32_t stored_head_dim_k = ggml_cuda_kv_stream_padded_head_dim(type_k, head_dim_k);
    const uint32_t stored_head_dim_v = ggml_cuda_kv_stream_padded_head_dim(type_v, head_dim_v);
    return ggml_cuda_kv_stream_page_bytes(
        GGML_TYPE_F16, GGML_TYPE_F16,
        stored_head_dim_k, stored_head_dim_v, head_count, page_tokens, workspace_bytes);
}

// ggml_cuda_flash_attn_ext_streamed's chunked partial-attention reduction
// (parts/meta/accumulator/accumulator_meta below) allocates its scratch
// buffers from the device's general ctx.pool() - a separate CUDA memory
// pool from the phase arena, not carved out of it. A caller that sizes the
// arena to exactly fill remaining VRAM can construct successfully and still
// hit a hard, unrecoverable abort the first time this pool needs to grow
// mid-request (see docs/kv-stream.md's "Sizing the arena"). This returns
// the worst case those four allocations can reach, so a caller can confirm
// that much *additional* free VRAM survives reserving the arena, and refuse
// construction up front instead.
bool ggml_cuda_kv_stream_transient_workspace_bytes(
        uint32_t n_head_q, uint32_t head_dim_v, uint32_t n_ubatch, size_t * transient_bytes) {
    if (n_head_q == 0 || head_dim_v == 0 || n_ubatch == 0 || transient_bytes == nullptr) {
        return false;
    }

    // parts/meta size off max(KV_STREAM_MAX_PARTS_PER_CHUNK*KV_STREAM_QUERY_WORKSPACE_TOKENS, n_ubatch)
    // query-rows worth of per-head partial state - the first term bounds the
    // non-MMA chunked-reduction path (partial_count <= 16, workspace_queries
    // <= 256 regardless of n_ubatch), the second bounds the MMA-prefill path
    // (partial_count == 1, workspace_queries == the real ubatch token count,
    // unclamped). accumulator/accumulator_meta are always exactly one
    // n_ubatch-worth of the real destination tensor.
    const uint64_t max_parts_workspace_rows =
        uint64_t(KV_STREAM_MAX_PARTS_PER_CHUNK)*uint64_t(KV_STREAM_QUERY_WORKSPACE_TOKENS);
    const uint64_t worst_case_rows = std::max<uint64_t>(max_parts_workspace_rows, n_ubatch);

    const size_t maximum = std::numeric_limits<size_t>::max();
    if (worst_case_rows > maximum/n_head_q) {
        return false;
    }
    const uint64_t worst_case_row_heads = worst_case_rows*n_head_q;
    if (worst_case_row_heads > maximum/head_dim_v || worst_case_row_heads > maximum/sizeof(float2)) {
        return false;
    }
    const size_t parts_bytes = size_t(worst_case_row_heads)*head_dim_v*sizeof(float);
    const size_t meta_bytes  = size_t(worst_case_row_heads)*sizeof(float2);

    if (uint64_t(n_ubatch) > maximum/n_head_q) {
        return false;
    }
    const uint64_t ubatch_row_heads = uint64_t(n_ubatch)*n_head_q;
    if (ubatch_row_heads > maximum/head_dim_v || ubatch_row_heads > maximum/sizeof(float2)) {
        return false;
    }
    const size_t accumulator_bytes      = size_t(ubatch_row_heads)*head_dim_v*sizeof(float);
    const size_t accumulator_meta_bytes = size_t(ubatch_row_heads)*sizeof(float2);

    if (parts_bytes > maximum - meta_bytes ||
            parts_bytes + meta_bytes > maximum - accumulator_bytes ||
            parts_bytes + meta_bytes + accumulator_bytes > maximum - accumulator_meta_bytes) {
        return false;
    }

    *transient_bytes = parts_bytes + meta_bytes + accumulator_bytes + accumulator_meta_bytes;
    return true;
}

bool ggml_cuda_flash_attn_ext_streamed_supported(const ggml_tensor * dst, size_t stage_bytes) {
    if (dst == nullptr || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    return Q != nullptr && K != nullptr && V != nullptr &&
        Q->type == GGML_TYPE_F32 &&
        ggml_backend_cuda_kv_stream_get_attention_mode(K->type, V->type) != GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_UNSUPPORTED &&
        Q->ne[0] == KV_STREAM_HEAD_DIM && V->ne[0] == KV_STREAM_HEAD_DIM &&
        Q->ne[1] >= 1 && Q->ne[3] == 1 && K->ne[3] == 1 && V->ne[3] == 1 &&
        K->ne[1] == V->ne[1] && K->ne[2] == V->ne[2] &&
        K->ne[1] % FATTN_KQ_STRIDE == 0 &&
        K->nb[0] == ggml_element_size(K) && V->nb[0] == ggml_element_size(V) &&
        K->nb[1] >= ggml_row_size(K->type, K->ne[0]) &&
        V->nb[1] >= ggml_row_size(V->type, V->ne[0]) &&
        K->nb[1] == ggml_row_size(K->type, K->ne[0])*K->ne[2] &&
        K->nb[2] == ggml_row_size(K->type, K->ne[0]) &&
        V->nb[1] == ggml_row_size(V->type, V->ne[0])*V->ne[2] &&
        V->nb[2] == ggml_row_size(V->type, V->ne[0]) &&
        (mask == nullptr || (mask->type == GGML_TYPE_F16 && ggml_is_contiguous(mask))) &&
        sinks == nullptr && dst->src[5] == nullptr &&
        !ggml_flash_attn_ext_has_bias(dst) &&
        kv_stream_block_tokens(dst, stage_bytes) > 0;
}

namespace {

static __global__ void kv_stream_record_deadline(
        const uint32_t * ready_flag,
        uint64_t * samples,
        uint64_t * misses) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        atomicAdd(reinterpret_cast<unsigned long long *>(samples), 1ULL);
        if (*ready_flag == 0) {
            atomicAdd(reinterpret_cast<unsigned long long *>(misses), 1ULL);
        }
    }
}

static bool kv_stream_collect_timing(ggml_cuda_kv_stream_transfer_ring * ring) {
    if (!ring->timing_pending) {
        return true;
    }
    const cudaError_t status = cudaEventQuery(ring->eval_end);
    if (status == cudaErrorNotReady) {
        return false;
    }
    CUDA_CHECK(status);

    float eval_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&eval_ms, ring->eval_start, ring->eval_end));
    double busy_ratio = 0.0;
    if (ring->copy_sample_recorded && eval_ms > 0.0f && ring->current_epoch_uploads > 0) {
        float copy_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(
            &copy_ms, ring->copy_sample_start, ring->copy_sample_end));
        GGML_ASSERT(ring->copy_sample_uploads > 0);
        busy_ratio = std::min(1.0, double(copy_ms)*double(ring->current_epoch_uploads)/
            (double(ring->copy_sample_uploads)*double(eval_ms)));
    }
    ring->last_copy_engine_busy_ratio = busy_ratio;
    ring->last_ring_peak_occupancy = ring->current_ring_peak_occupancy;
    ring->timing_pending = false;
    return true;
}

static void kv_stream_graph_upload(
        ggml_cuda_kv_stream_transfer_ring * ring,
        kv_stream_graph_request & request,
        uint32_t slot) {
    // Preserve the host cache's compact token-major layout. This makes each
    // page one contiguous K transfer plus one contiguous V transfer.
    char * k_stage = ring->pool_data + size_t(slot)*request.k_bytes;
    char * v_stage = ring->pool_data +
        size_t(ring->active_slots)*request.k_bytes + size_t(slot)*request.v_bytes;
    if (ring->slot_used[slot]) {
        CUDA_CHECK(cudaStreamWaitEvent(ring->copy_stream, ring->consumed[slot], 0));
        ++ring->stage_slot_reuses;
    }
    if (request.deadline_sample) {
        CUDA_CHECK(cudaMemsetAsync(
            ring->ready_flags_device + slot, 0, sizeof(uint32_t), ring->copy_stream));
    }
    if (ring->timing_current && !ring->copy_sample_recorded) {
        CUDA_CHECK(cudaEventRecord(ring->copy_sample_start, ring->copy_stream));
    }
    GGML_ASSERT(request.k_nb1 == request.k_row_bytes*request.n_head_kv);
    GGML_ASSERT(request.k_nb2 == request.k_row_bytes);
    GGML_ASSERT(request.v_nb1 == request.v_row_bytes*request.n_head_kv);
    GGML_ASSERT(request.v_nb2 == request.v_row_bytes);
    CUDA_CHECK(cudaMemcpyAsync(
        k_stage, request.k_data + request.token_begin*request.k_nb1,
        request.k_bytes, cudaMemcpyHostToDevice, ring->copy_stream));
    CUDA_CHECK(cudaMemcpyAsync(
        v_stage, request.v_data + request.token_begin*request.v_nb1,
        request.v_bytes, cudaMemcpyHostToDevice, ring->copy_stream));
    ring->host_to_device_copy_commands += 2;
    if (request.deadline_sample) {
        CUDA_CHECK(cudaMemsetAsync(
            ring->ready_flags_device + slot, 1, sizeof(uint32_t), ring->copy_stream));
    }
    if (ring->timing_current && !ring->copy_sample_recorded) {
        CUDA_CHECK(cudaEventRecord(ring->copy_sample_end, ring->copy_stream));
        ring->copy_sample_recorded = true;
        ring->copy_sample_uploads = 1;
    }
    CUDA_CHECK(cudaEventRecord(ring->ready[slot], ring->copy_stream));
    request.slot = slot;
    request.scheduled = true;
    ring->slot_used[slot] = 1;
    request.ready_slot = slot;
    ring->slot_request[slot] = size_t(&request - ring->graph_requests.data());
    ++ring->current_occupancy;
    ring->ring_peak_occupancy = std::max(
        ring->ring_peak_occupancy, ring->current_occupancy);
    ring->current_ring_peak_occupancy = std::max(
        ring->current_ring_peak_occupancy, ring->current_occupancy);
    ++ring->asynchronous_page_uploads;
    ++ring->current_epoch_uploads;
    if (ring->graph_resident_cache != nullptr) {
        ring->graph_resident_cache->stats.host_to_device_bytes +=
            request.k_bytes + request.v_bytes;
    }
    if (ring->current_layer != KV_STREAM_NO_LAYER && request.layer > ring->current_layer) {
        ++ring->cross_layer_prefetches;
    }
}

static bool kv_stream_graph_request_follows(
        const kv_stream_graph_request & previous,
        const kv_stream_graph_request & request) {
    return request.eligible && !request.scheduled && !request.consumed &&
        request.layer == previous.layer &&
        request.k_data == previous.k_data && request.v_data == previous.v_data &&
        request.k_nb1 == previous.k_nb1 && request.v_nb1 == previous.v_nb1 &&
        request.k_bytes == previous.k_bytes && request.v_bytes == previous.v_bytes &&
        request.token_count == previous.token_count &&
        request.token_begin == previous.token_begin + previous.token_count;
}

static void kv_stream_graph_upload_batch(
        ggml_cuda_kv_stream_transfer_ring * ring,
        size_t first_request,
        uint32_t first_slot,
        uint32_t batch_pages) {
    GGML_ASSERT(batch_pages > 1);
    GGML_ASSERT(first_request + batch_pages <= ring->graph_requests.size());
    GGML_ASSERT(first_slot + batch_pages <= ring->active_slots);
    auto & first = ring->graph_requests[first_request];

    for (uint32_t page = 0; page < batch_pages; ++page) {
        auto & request = ring->graph_requests[first_request + page];
        const uint32_t slot = first_slot + page;
        GGML_ASSERT(request.eligible && !request.scheduled && !request.consumed);
        GGML_ASSERT(ring->slot_request[slot] == KV_STREAM_NO_REQUEST);
        if (ring->slot_used[slot]) {
            CUDA_CHECK(cudaStreamWaitEvent(ring->copy_stream, ring->consumed[slot], 0));
            ++ring->stage_slot_reuses;
        }
        if (request.deadline_sample) {
            CUDA_CHECK(cudaMemsetAsync(
                ring->ready_flags_device + slot, 0, sizeof(uint32_t), ring->copy_stream));
        }
    }

    if (ring->timing_current && !ring->copy_sample_recorded) {
        CUDA_CHECK(cudaEventRecord(ring->copy_sample_start, ring->copy_stream));
    }
    GGML_ASSERT(first.k_nb1 == first.k_row_bytes*first.n_head_kv);
    GGML_ASSERT(first.k_nb2 == first.k_row_bytes);
    GGML_ASSERT(first.v_nb1 == first.v_row_bytes*first.n_head_kv);
    GGML_ASSERT(first.v_nb2 == first.v_row_bytes);
    char * k_stage = ring->pool_data + size_t(first_slot)*first.k_bytes;
    char * v_stage = ring->pool_data +
        size_t(ring->active_slots)*first.k_bytes + size_t(first_slot)*first.v_bytes;
    CUDA_CHECK(cudaMemcpyAsync(
        k_stage, first.k_data + first.token_begin*first.k_nb1,
        size_t(batch_pages)*first.k_bytes, cudaMemcpyHostToDevice, ring->copy_stream));
    CUDA_CHECK(cudaMemcpyAsync(
        v_stage, first.v_data + first.token_begin*first.v_nb1,
        size_t(batch_pages)*first.v_bytes, cudaMemcpyHostToDevice, ring->copy_stream));
    ring->host_to_device_copy_commands += 2;

    for (uint32_t page = 0; page < batch_pages; ++page) {
        auto & request = ring->graph_requests[first_request + page];
        if (request.deadline_sample) {
            CUDA_CHECK(cudaMemsetAsync(
                ring->ready_flags_device + first_slot + page, 1,
                sizeof(uint32_t), ring->copy_stream));
        }
    }
    if (ring->timing_current && !ring->copy_sample_recorded) {
        CUDA_CHECK(cudaEventRecord(ring->copy_sample_end, ring->copy_stream));
        ring->copy_sample_recorded = true;
        ring->copy_sample_uploads = batch_pages;
    }
    CUDA_CHECK(cudaEventRecord(ring->ready[first_slot], ring->copy_stream));

    for (uint32_t page = 0; page < batch_pages; ++page) {
        auto & request = ring->graph_requests[first_request + page];
        const uint32_t slot = first_slot + page;
        request.slot = slot;
        request.ready_slot = first_slot;
        request.scheduled = true;
        ring->slot_used[slot] = 1;
        ring->slot_request[slot] = first_request + page;
        ++ring->current_occupancy;
        ++ring->asynchronous_page_uploads;
        ++ring->current_epoch_uploads;
        if (ring->graph_resident_cache != nullptr) {
            ring->graph_resident_cache->stats.host_to_device_bytes +=
                request.k_bytes + request.v_bytes;
        }
        if (ring->current_layer != KV_STREAM_NO_LAYER && request.layer > ring->current_layer) {
            ++ring->cross_layer_prefetches;
        }
    }
    ring->ring_peak_occupancy = std::max(
        ring->ring_peak_occupancy, ring->current_occupancy);
    ring->current_ring_peak_occupancy = std::max(
        ring->current_ring_peak_occupancy, ring->current_occupancy);
}

static uint32_t kv_stream_graph_batch_pages(
        const ggml_cuda_kv_stream_transfer_ring * ring,
        uint32_t first_slot) {
    if (!ring->graph_active || first_slot >= ring->active_slots ||
            ring->next_request >= ring->graph_requests.size() ||
            ring->slot_request[first_slot] != KV_STREAM_NO_REQUEST) {
        return 0;
    }
    const auto & first = ring->graph_requests[ring->next_request];
    if (!first.eligible) {
        return 0;
    }
    GGML_ASSERT(!first.scheduled && !first.consumed);

    const uint32_t maximum = std::min<uint32_t>({
        KV_STREAM_COPY_BATCH_PAGES,
        ring->active_slots - first_slot,
        uint32_t(ring->graph_requests.size() - ring->next_request),
    });
    uint32_t pages = 1;
    while (pages < maximum) {
        if (ring->slot_request[first_slot + pages] != KV_STREAM_NO_REQUEST ||
                !kv_stream_graph_request_follows(
                    ring->graph_requests[ring->next_request + pages - 1],
                    ring->graph_requests[ring->next_request + pages])) {
            break;
        }
        ++pages;
    }
    return pages;
}

static uint32_t kv_stream_graph_schedule_batch(
        ggml_cuda_kv_stream_transfer_ring * ring,
        uint32_t first_slot) {
    const uint32_t batch_pages = kv_stream_graph_batch_pages(ring, first_slot);
    if (batch_pages == 0) {
        return 0;
    }
    const size_t first_request = ring->next_request;
    // Probe every immutable copy batch at its actual compute deadline. Mutable
    // tails are produced by this graph and are excluded from prefetch quality
    // feedback so they do not force unnecessary resident-page demotions.
    ring->graph_requests[first_request].deadline_sample =
        !ring->graph_requests[first_request].mutable_tail;
    ring->next_request += batch_pages;
    if (batch_pages == 1) {
        kv_stream_graph_upload(
            ring, ring->graph_requests[first_request], first_slot);
    } else {
        kv_stream_graph_upload_batch(
            ring, first_request, first_slot, batch_pages);
    }
    return batch_pages;
}

static void kv_stream_graph_fill_free_slots(ggml_cuda_kv_stream_transfer_ring * ring) {
    for (uint32_t slot = 0; slot < ring->active_slots; ++slot) {
        if (ring->slot_request[slot] != KV_STREAM_NO_REQUEST) {
            continue;
        }
        const uint32_t scheduled = kv_stream_graph_schedule_batch(ring, slot);
        if (scheduled == 0) {
            break;
        }
        slot += scheduled - 1;
    }
}

static bool kv_stream_graph_layer_begin(
        ggml_cuda_kv_stream_transfer_ring * ring,
        const void * k_key,
        cudaStream_t compute_stream) {
    if (!ring->graph_active) {
        return false;
    }
    const auto layer_it = ring->graph_layer_by_k.find(k_key);
    if (layer_it == ring->graph_layer_by_k.end()) {
        return false;
    }

    ring->current_layer = layer_it->second;
    CUDA_CHECK(cudaEventRecord(ring->producer_ready, compute_stream));
    CUDA_CHECK(cudaStreamWaitEvent(ring->copy_stream, ring->producer_ready, 0));
    for (auto & request : ring->graph_requests) {
        if (request.layer == ring->current_layer && request.mutable_tail) {
            request.eligible = true;
        }
    }
    kv_stream_graph_fill_free_slots(ring);
    return true;
}

static size_t kv_stream_graph_request_index(
        const ggml_cuda_kv_stream_transfer_ring * ring,
        const void * k_key,
        uint32_t page) {
    const auto it = ring->graph_request_by_k_page.find(k_key);
    if (it == ring->graph_request_by_k_page.end() || page >= it->second.size()) {
        return KV_STREAM_NO_REQUEST;
    }
    return it->second[page];
}

static void kv_stream_graph_release(
        ggml_cuda_kv_stream_transfer_ring * ring,
        size_t request_index,
        cudaStream_t compute_stream) {
    GGML_ASSERT(request_index < ring->graph_requests.size());
    auto & request = ring->graph_requests[request_index];
    GGML_ASSERT(request.scheduled && !request.consumed);
    const uint32_t slot = request.slot;
    GGML_ASSERT(ring->slot_request[slot] == request_index);
    CUDA_CHECK(cudaEventRecord(ring->consumed[slot], compute_stream));
    request.consumed = true;
    ring->slot_request[slot] = KV_STREAM_NO_REQUEST;
    GGML_ASSERT(ring->current_occupancy > 0);
    --ring->current_occupancy;
}

} // namespace

void ggml_cuda_kv_stream_graph_begin(ggml_cuda_kv_stream_transfer_ring * ring) {
    GGML_ASSERT(ring != nullptr);
    const bool timing_available = kv_stream_collect_timing(ring);
    ring->graph_active = true;
    ring->graph_decode = true;
    ring->graph_decode_span_pages = ring->forced_decode_span_pages != 0 ?
        ring->forced_decode_span_pages :
        (ring->span_tuner.use_bounded() ? KV_STREAM_DECODE_SPAN_PAGES : UINT32_MAX);
    ring->graph_layer_count = 0;
    ring->current_layer = KV_STREAM_NO_LAYER;
    ring->next_request = 0;
    ring->graph_resident_cache = nullptr;
    ring->graph_requests.clear();
    ring->graph_layer_by_k.clear();
    ring->graph_request_by_k_page.clear();
    ring->current_occupancy = 0;
    if (timing_available) {
        ring->current_ring_peak_occupancy = 0;
        ring->current_epoch_uploads = 0;
        ring->copy_sample_recorded = false;
        ring->copy_sample_uploads = 0;
    }
    ring->timing_current = timing_available;
    std::fill(ring->slot_request.begin(), ring->slot_request.end(), KV_STREAM_NO_REQUEST);
}

bool ggml_cuda_kv_stream_graph_add_attention(
        ggml_cuda_kv_stream_transfer_ring * ring,
        ggml_cuda_kv_stream_resident_cache * resident_cache,
        const ggml_tensor * dst) {
    GGML_ASSERT(ring != nullptr);
    const ggml_tensor * K = dst == nullptr ? nullptr : dst->src[1];
    const ggml_tensor * V = dst == nullptr ? nullptr : dst->src[2];
    if (resident_cache == nullptr || dst == nullptr ||
            !ggml_cuda_flash_attn_ext_streamed_supported(dst, ring->page_bytes)) {
        return false;
    }
    if (ring->graph_resident_cache != nullptr && ring->graph_resident_cache != resident_cache) {
        return false;
    }
    ring->graph_decode = ring->graph_decode && dst->src[0]->ne[1] == 1;
    if (dst->src[0]->ne[1] != 1) {
        // Graphs are rebuilt across warmup, prompt chunks, and slot reuse.
        // Relearn pointer-to-layer identity once per prefill graph while the
        // resident page contents are refreshed by the local multi-token path.
        if (ring->graph_resident_cache == nullptr) {
            resident_cache->layer_by_k.clear();
            resident_cache->layer_by_data.clear();
            resident_cache->next_layer = 0;
            ring->graph_resident_cache = resident_cache;
        }
        const uint32_t resident_layer = kv_stream_resident_layer(resident_cache, K->data);
        resident_cache->layer_by_data[K->data] = resident_layer;
        resident_cache->layer_by_data[V->data] = resident_layer;
        char * layer_base = resident_cache->pool_data + resident_cache->scratch_bytes +
            resident_cache->layer_offsets[resident_layer]*resident_cache->page_bytes;
        resident_cache->mirror_by_data[K->data] = layer_base;
        resident_cache->mirror_by_data[V->data] = layer_base +
            size_t(resident_cache->layer_pages[resident_layer])*K->nb[1]*resident_cache->page_tokens;
        return false;
    }
    ring->graph_resident_cache = resident_cache;
    // Resident placement is stable across evaluations, while deadlines must
    // follow this graph's finalized execution order.
    const uint32_t resident_layer = kv_stream_resident_layer(resident_cache, K->data);
    resident_cache->layer_by_data[K->data] = resident_layer;
    resident_cache->layer_by_data[V->data] = resident_layer;
    char * layer_base = resident_cache->pool_data + resident_cache->scratch_bytes +
        resident_cache->layer_offsets[resident_layer]*resident_cache->page_bytes;
    resident_cache->mirror_by_data[K->data] = layer_base;
    resident_cache->mirror_by_data[V->data] = layer_base +
        size_t(resident_cache->layer_pages[resident_layer])*K->nb[1]*resident_cache->page_tokens;

    const int64_t block_tokens = resident_cache->page_tokens;
    const int nchunks = int((K->ne[1] + block_tokens - 1)/block_tokens);
    if (uint32_t(nchunks) <= resident_cache->layer_pages[resident_layer]) {
        return true;
    }
    const uint32_t layer = ring->graph_layer_count++;
    ring->graph_layer_by_k[K->data] = layer;
    auto & page_requests = ring->graph_request_by_k_page[K->data];
    page_requests.assign(nchunks, KV_STREAM_NO_REQUEST);

    for (int chunk = 0; chunk < nchunks; ++chunk) {
        const uint32_t page = uint32_t(chunk);
        if (page < resident_cache->layer_pages[resident_layer]) {
            continue;
        }
        const int64_t token_begin = chunk*block_tokens;
        const int64_t token_count = std::min<int64_t>(block_tokens, K->ne[1] - token_begin);
        const size_t k_row_bytes = ggml_row_size(K->type, K->ne[0]);
        const size_t v_row_bytes = ggml_row_size(V->type, V->ne[0]);

        kv_stream_graph_request request;
        request.k_data = static_cast<const char *>(K->data);
        request.v_data = static_cast<const char *>(V->data);
        request.k_nb1 = K->nb[1];
        request.k_nb2 = K->nb[2];
        request.v_nb1 = V->nb[1];
        request.v_nb2 = V->nb[2];
        request.n_head_kv = K->ne[2];
        request.token_begin = token_begin;
        request.token_count = token_count;
        request.k_row_bytes = k_row_bytes;
        request.v_row_bytes = v_row_bytes;
        request.k_head_bytes = k_row_bytes*token_count;
        request.k_bytes = request.k_head_bytes*K->ne[2];
        request.v_offset = GGML_PAD(request.k_bytes, 128);
        request.v_head_bytes = v_row_bytes*token_count;
        request.v_bytes = request.v_head_bytes*V->ne[2];
        request.layer = layer;
        request.mutable_tail = chunk == nchunks - 1 ||
            kv_stream_page_mutable(resident_cache, page);
        request.eligible = !request.mutable_tail;
        GGML_ASSERT(request.v_offset + request.v_bytes == ring->page_bytes);

        page_requests[page] = ring->graph_requests.size();
        ring->graph_requests.push_back(request);
    }
    return true;
}

void ggml_cuda_kv_stream_graph_finalize(
        ggml_cuda_kv_stream_transfer_ring * ring, cudaStream_t compute_stream) {
    GGML_ASSERT(ring != nullptr);
    ring->last_graph_decode = ring->graph_decode;
    ring->last_graph_bounded = ring->graph_decode_span_pages != UINT32_MAX;
    ring->last_graph_streamed = !ring->graph_requests.empty();
    if (ring->graph_requests.empty()) {
        ring->timing_current = false;
        return;
    }
    if (ring->timing_current) {
        CUDA_CHECK(cudaEventRecord(ring->eval_start, compute_stream));
    }
    kv_stream_graph_fill_free_slots(ring);
}

void ggml_cuda_kv_stream_graph_end(
        ggml_cuda_kv_stream_transfer_ring * ring, cudaStream_t compute_stream) {
    GGML_ASSERT(ring != nullptr);
    if (ring->timing_current) {
        CUDA_CHECK(cudaEventRecord(ring->eval_end, compute_stream));
        ring->timing_pending = true;
        ring->timing_current = false;
    }
}

double ggml_cuda_kv_stream_copy_engine_busy_ratio(
        ggml_cuda_kv_stream_transfer_ring * ring) {
    if (ring == nullptr) {
        return 0.0;
    }
    (void) kv_stream_collect_timing(ring);
    return ring->last_copy_engine_busy_ratio;
}

uint32_t ggml_cuda_kv_stream_last_ring_peak_occupancy(
        const ggml_cuda_kv_stream_transfer_ring * ring) {
    return ring == nullptr ? 0 : ring->last_ring_peak_occupancy;
}

void ggml_cuda_flash_attn_ext_streamed(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        ggml_cuda_kv_stream_transfer_ring * transfer_ring,
        ggml_cuda_kv_stream_resident_cache * resident_cache) {
    GGML_ASSERT(transfer_ring != nullptr);
    void * stage_data = transfer_ring->pool_data;
    const size_t stage_bytes = transfer_ring->page_bytes;
    GGML_ASSERT(ggml_cuda_flash_attn_ext_streamed_supported(dst, stage_bytes));

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const auto attention_mode =
        ggml_backend_cuda_kv_stream_get_attention_mode(K->type, V->type);
    const bool convert_to_f16 =
        attention_mode == GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_F16;
#ifdef GGML_CUDA_FA_ALL_QUANTS
    const kv_stream_native_partial_fn native_partial =
        attention_mode == GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_DIRECT ?
            kv_stream_resolve_native_partial(K->type, V->type) : nullptr;
    GGML_ASSERT(attention_mode != GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_DIRECT ||
        native_partial != nullptr);
#endif // GGML_CUDA_FA_ALL_QUANTS
    const to_fp16_cuda_t converter_k = convert_to_f16 && K->type != GGML_TYPE_F16 ?
        ggml_get_to_fp16_cuda(K->type) : nullptr;
    const to_fp16_cuda_t converter_v = convert_to_f16 && V->type != GGML_TYPE_F16 ?
        ggml_get_to_fp16_cuda(V->type) : nullptr;
    GGML_ASSERT(!convert_to_f16 || K->type == GGML_TYPE_F16 || converter_k != nullptr);
    GGML_ASSERT(!convert_to_f16 || V->type == GGML_TYPE_F16 || converter_v != nullptr);
    const int64_t block_tokens = resident_cache != nullptr ?
        resident_cache->page_tokens : kv_stream_block_tokens(dst, stage_bytes);
    const int nchunks = (K->ne[1] + block_tokens - 1)/block_tokens;
    const int nrows = ggml_nrows(dst);
    const uint32_t maximum_streamed_span_pages = Q->ne[1] == 1 ?
        transfer_ring->graph_decode_span_pages : UINT32_MAX;

    struct chunk_descriptor {
        int64_t token_begin = 0;
        int64_t token_count = 0;
        size_t k_row_bytes = 0;
        size_t v_row_bytes = 0;
        size_t k_head_bytes = 0;
        size_t k_bytes = 0;
        size_t v_offset = 0;
        size_t v_head_bytes = 0;
        size_t v_bytes = 0;
        char * k_stage = nullptr;
        char * v_stage = nullptr;
        size_t k_stage_token_stride = 0;
        size_t k_stage_head_stride = 0;
        size_t v_stage_token_stride = 0;
        size_t v_stage_head_stride = 0;
        bool upload = true;
        bool resident_refresh = false;
        bool streamed = false;
        uint32_t slot = 0;
        size_t request_index = KV_STREAM_NO_REQUEST;
    };

    uint32_t resident_layer = 0;
    if (resident_cache != nullptr) {
        resident_layer = kv_stream_resident_layer(resident_cache, K->data);
    }
    const uint32_t resident_layer_pages = resident_cache == nullptr ?
        0 : resident_cache->layer_pages[resident_layer];
    const bool graph_planned = kv_stream_graph_layer_begin(
        transfer_ring, K->data, ctx.stream());

    std::vector<chunk_descriptor> chunks(nchunks);
    std::vector<size_t> streamed_chunks;
    streamed_chunks.reserve(nchunks);

    for (int chunk = 0; chunk < nchunks; ++chunk) {
        auto & desc = chunks[chunk];
        const int64_t token_begin = chunk*block_tokens;
        const int64_t token_count = std::min<int64_t>(block_tokens, K->ne[1] - token_begin);
        const size_t k_row_bytes = ggml_row_size(K->type, K->ne[0]);
        const size_t v_row_bytes = ggml_row_size(V->type, V->ne[0]);
        const size_t k_head_bytes = k_row_bytes*token_count;
        const size_t k_bytes = k_head_bytes*K->ne[2];
        const size_t v_offset = GGML_PAD(k_bytes, 128);
        const size_t v_head_bytes = v_row_bytes*token_count;
        const size_t v_bytes = v_head_bytes*V->ne[2];
        GGML_ASSERT(v_offset <= stage_bytes && v_bytes <= stage_bytes - v_offset);

        desc.token_begin = token_begin;
        desc.token_count = token_count;
        desc.k_row_bytes = k_row_bytes;
        desc.v_row_bytes = v_row_bytes;
        desc.k_head_bytes = k_head_bytes;
        desc.k_bytes = k_bytes;
        desc.v_offset = v_offset;
        desc.v_head_bytes = v_head_bytes;
        desc.v_bytes = v_bytes;
        desc.k_stage = static_cast<char *>(stage_data);
        desc.v_stage = desc.k_stage + v_offset;
        desc.k_stage_token_stride = k_row_bytes*K->ne[2];
        desc.k_stage_head_stride = k_row_bytes;
        desc.v_stage_token_stride = v_row_bytes*V->ne[2];
        desc.v_stage_head_stride = v_row_bytes;

        if (resident_cache != nullptr) {
            GGML_ASSERT(token_count == resident_cache->page_tokens);
            GGML_ASSERT(v_offset + v_bytes == resident_cache->page_bytes);

            const uint32_t page = token_begin/resident_cache->page_tokens;
            if (page < resident_layer_pages) {
                const size_t resident_index =
                    kv_stream_resident_index(resident_cache, resident_layer, page);
                // Keep each layer's resident K and V in separate token-major
                // planes so resident pages form one directly consumable span.
                char * layer_base = resident_cache->pool_data + resident_cache->scratch_bytes +
                    resident_cache->layer_offsets[resident_layer]*resident_cache->page_bytes;
                const size_t resident_k_plane_bytes =
                    size_t(resident_layer_pages)*k_bytes;
                desc.k_stage = layer_base + size_t(page)*k_bytes;
                desc.v_stage = layer_base + resident_k_plane_bytes + size_t(page)*v_bytes;
                if (resident_cache->loaded[resident_index]) {
                    ++resident_cache->stats.resident_hits;
                    desc.upload = resident_cache->precise_dirty_tracking[resident_layer] ?
                        resident_cache->dirty[resident_index] :
                        (dst->src[0]->ne[1] > 1 || chunk == nchunks - 1);
                    desc.resident_refresh = desc.upload;
                } else {
                    ++resident_cache->stats.resident_misses;
                    resident_cache->loaded[resident_index] = 1;
                }
            } else {
                ++resident_cache->stats.streamed_pages;
                desc.streamed = true;
            }
        } else {
            desc.streamed = true;
        }

        if (desc.streamed) {
            const size_t stream_index = streamed_chunks.size();
            if (graph_planned) {
                desc.request_index = kv_stream_graph_request_index(
                    transfer_ring, K->data, uint32_t(chunk));
                GGML_ASSERT(desc.request_index != KV_STREAM_NO_REQUEST);
            } else {
                desc.slot = uint32_t(stream_index%transfer_ring->active_slots);
                desc.k_stage = transfer_ring->pool_data + size_t(desc.slot)*desc.k_bytes;
                desc.v_stage = transfer_ring->pool_data +
                    size_t(transfer_ring->active_slots)*desc.k_bytes +
                    size_t(desc.slot)*desc.v_bytes;
            }
            streamed_chunks.push_back(chunk);
        }
    }

    // Turbo pairs classify to the F16 path so streamed spans can dequantize,
    // but their native kernels read the coalesced resident span directly.
    // Route fully resident (or single-page) turbo runs to native FA like
    // DIRECT. Support-gated: native FA aborts on uncovered geometries.
    // Turbo on either side makes the per-page F16 conversion wasteful: the
    // plain native kernels take mixed turbo + q8_0/f16 pairs directly.
    // Narrowed to both sides in {turbo, q8_0, f16} with at least one turbo:
    // the tip's pair check (kv_stream_direct_attention_pair_supported)
    // encodes the same set, and the VEC dispatch has no BF16/Q4_x/Q5_x
    // x turbo instances.
    const auto turbo_kv = [](ggml_type t) {
        return t == GGML_TYPE_TURBO2_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO4_0
            || t == GGML_TYPE_TURBO5_0 || t == GGML_TYPE_TURBO6_0;
    };
    const auto turbo_fast_side = [&](ggml_type t) {
        return turbo_kv(t) || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_F16;
    };
    const bool turbo_pair =
        turbo_fast_side(K->type) && turbo_fast_side(V->type) &&
        (turbo_kv(K->type) || turbo_kv(V->type));
    const bool turbo_native_supported =
        turbo_pair && ggml_cuda_flash_attn_ext_supported(ggml_cuda_get_device(), dst);
    const bool turbo_fast = convert_to_f16 && turbo_native_supported &&
        (streamed_chunks.empty() || nchunks == 1);
    const bool effective_convert = convert_to_f16 && !turbo_fast;
    // MMA reads staged pages directly: native quantized/turbo tiles in native
    // mode, F16-converted tiles in F16 mode. So type is not a gate. Width is:
    // MMA partial pins parallel_blocks to 1, so narrow decode queries stay on
    // vec partial.
    const bool use_mma_prefill =
        Q->ne[1] > 8 && Q->ne[0] == 256 && V->ne[0] == 256 &&
        mask != nullptr && Q->ne[2] % K->ne[2] == 0 && Q->ne[2]/K->ne[2] <= 8;
    const int partial_count = use_mma_prefill ? 1 : kv_stream_parts_per_chunk();
    GGML_ASSERT(partial_count > 0 && partial_count <= KV_STREAM_MAX_PARTS_PER_CHUNK);
    GGML_ASSERT(Q->ne[1] > 0 && nrows % Q->ne[1] == 0);
    const int64_t rows_per_query = nrows/Q->ne[1];
    const int64_t workspace_queries = use_mma_prefill ? Q->ne[1] :
        std::min<int64_t>(Q->ne[1], KV_STREAM_QUERY_WORKSPACE_TOKENS);
    const size_t workspace_rows = size_t(workspace_queries*rows_per_query);
    const size_t workspace_elements = workspace_rows*dst->ne[0];

    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<float> parts(pool);
    ggml_cuda_pool_alloc<float2> meta(pool);
    ggml_cuda_pool_alloc<float> accumulator(pool);
    ggml_cuda_pool_alloc<float2> accumulator_meta(pool);
    const bool needs_partial_reduction = effective_convert || (!streamed_chunks.empty() && nchunks > 1);
    if (needs_partial_reduction) {
        parts.alloc(size_t(partial_count)*workspace_elements);
        meta.alloc(size_t(partial_count)*workspace_rows);
        accumulator.alloc(ggml_nelements(dst));
        accumulator_meta.alloc(nrows);
    }

    auto upload = [&](const chunk_descriptor & desc, cudaStream_t stream) {
        if (!desc.upload) {
            return;
        }
        GGML_ASSERT(K->nb[1] == desc.k_stage_token_stride && K->nb[2] == desc.k_stage_head_stride);
        GGML_ASSERT(V->nb[1] == desc.v_stage_token_stride && V->nb[2] == desc.v_stage_head_stride);
        size_t dirty_row_count = 0;
        if (resident_cache != nullptr && desc.resident_refresh &&
                !resident_cache->all_pages_mutable) {
            for (const int64_t row : resident_cache->dirty_rows) {
                if (row >= desc.token_begin && row < desc.token_begin + desc.token_count) {
                    ++dirty_row_count;
                }
            }
        }
        const size_t dirty_bytes = dirty_row_count*(desc.k_stage_token_stride + desc.v_stage_token_stride);
        if (dirty_row_count > 0 && dirty_bytes < desc.k_bytes + desc.v_bytes) {
            for (const int64_t row : resident_cache->dirty_rows) {
                if (row < desc.token_begin || row >= desc.token_begin + desc.token_count) {
                    continue;
                }
                const size_t page_row = size_t(row - desc.token_begin);
                CUDA_CHECK(cudaMemcpyAsync(
                    desc.k_stage + page_row*desc.k_stage_token_stride,
                    static_cast<const char *>(K->data) + row*K->nb[1],
                    desc.k_stage_token_stride, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(
                    desc.v_stage + page_row*desc.v_stage_token_stride,
                    static_cast<const char *>(V->data) + row*V->nb[1],
                    desc.v_stage_token_stride, cudaMemcpyHostToDevice, stream));
            }
            transfer_ring->host_to_device_copy_commands += 2*dirty_row_count;
            resident_cache->stats.host_to_device_bytes += dirty_bytes;
            return;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            desc.k_stage, static_cast<const char *>(K->data) + desc.token_begin*K->nb[1],
            desc.k_bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            desc.v_stage, static_cast<const char *>(V->data) + desc.token_begin*V->nb[1],
            desc.v_bytes, cudaMemcpyHostToDevice, stream));
        transfer_ring->host_to_device_copy_commands += 2;
        if (resident_cache != nullptr) {
            resident_cache->stats.host_to_device_bytes += desc.k_bytes + desc.v_bytes;
        }
    };

    auto schedule_streamed = [&](size_t stream_index) {
        auto & desc = chunks[streamed_chunks[stream_index]];
        const uint32_t slot = desc.slot;
        if (transfer_ring->slot_used[slot]) {
            CUDA_CHECK(cudaStreamWaitEvent(
                transfer_ring->copy_stream, transfer_ring->consumed[slot], 0));
            ++transfer_ring->stage_slot_reuses;
        }
        upload(desc, transfer_ring->copy_stream);
        CUDA_CHECK(cudaEventRecord(transfer_ring->ready[slot], transfer_ring->copy_stream));
        transfer_ring->slot_used[slot] = 1;
        ++transfer_ring->asynchronous_page_uploads;
        return size_t(1);
    };

    // Group consecutive streamed pages with consecutive stage slots and token
    // ranges into one wide H2D copy pair: WDDM call overhead dominates deep
    // spill decode, so one wide memcpy beats per-page copies.
    auto schedule_streamed_batch = [&](size_t stream_index, size_t max_pages) {
        auto & first = chunks[streamed_chunks[stream_index]];
        if (!first.upload) {
            return schedule_streamed(stream_index);
        }
        size_t count = 1;
        while (count < max_pages && stream_index + count < streamed_chunks.size()) {
            auto & next = chunks[streamed_chunks[stream_index + count]];
            if (!next.upload ||
                    next.slot != first.slot + count ||
                    next.token_begin != first.token_begin + int64_t(count)*block_tokens ||
                    next.token_count != first.token_count) {
                break;
            }
            ++count;
        }
        // The wide memcpy relies on host contiguity; upload() carried these
        // asserts, so repeat them here (the batch path skips upload()).
        GGML_ASSERT(K->nb[1] == first.k_stage_token_stride && K->nb[2] == first.k_stage_head_stride);
        GGML_ASSERT(V->nb[1] == first.v_stage_token_stride && V->nb[2] == first.v_stage_head_stride);
        for (size_t i = 0; i < count; ++i) {
            auto & member = chunks[streamed_chunks[stream_index + i]];
            if (transfer_ring->slot_used[member.slot]) {
                CUDA_CHECK(cudaStreamWaitEvent(
                    transfer_ring->copy_stream, transfer_ring->consumed[member.slot], 0));
                ++transfer_ring->stage_slot_reuses;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(
            first.k_stage, static_cast<const char *>(K->data) + first.token_begin*K->nb[1],
            count*first.k_bytes, cudaMemcpyHostToDevice, transfer_ring->copy_stream));
        CUDA_CHECK(cudaMemcpyAsync(
            first.v_stage, static_cast<const char *>(V->data) + first.token_begin*V->nb[1],
            count*first.v_bytes, cudaMemcpyHostToDevice, transfer_ring->copy_stream));
        transfer_ring->host_to_device_copy_commands += 2;
        if (resident_cache != nullptr) {
            resident_cache->stats.host_to_device_bytes += count*(first.k_bytes + first.v_bytes);
        }
        // Record a ready event per member: one shared batch event would be
        // re-recorded by a refill before a partially consumed span's later
        // members are waited on (F16 mode always spans one page), stalling
        // the copy. Costs count event records and the compute-wait
        // reduction, keeps the copy reduction.
        for (size_t i = 0; i < count; ++i) {
            auto & member = chunks[streamed_chunks[stream_index + i]];
            CUDA_CHECK(cudaEventRecord(
                transfer_ring->ready[member.slot], transfer_ring->copy_stream));
            transfer_ring->slot_used[member.slot] = 1;
            ++transfer_ring->asynchronous_page_uploads;
        }
        return count;
    };

    size_t stream_index = 0;
    if (!graph_planned && !streamed_chunks.empty()) {
        // SET_ROWS and all other producers for this layer are ordered before
        // this marker on the compute stream. The copy stream may then run
        // independently while attention consumes previously prepared pages.
        CUDA_CHECK(cudaEventRecord(transfer_ring->producer_ready, ctx.stream()));
        CUDA_CHECK(cudaStreamWaitEvent(
            transfer_ring->copy_stream, transfer_ring->producer_ready, 0));
        const size_t initial = std::min<size_t>(
            transfer_ring->active_slots, streamed_chunks.size());
        while (stream_index < initial) {
            stream_index += schedule_streamed_batch(stream_index, initial - stream_index);
        }
    }

    for (int chunk = 0; chunk < nchunks; ++chunk) {
        auto & desc = chunks[chunk];
        uint32_t streamed_span_pages = 0;
        if (desc.streamed) {
            streamed_span_pages = 1;
            uint32_t ready_slot = desc.slot;
            if (graph_planned) {
                auto & request = transfer_ring->graph_requests[desc.request_index];
                GGML_ASSERT(request.scheduled && !request.consumed);
                desc.slot = request.slot;
                ready_slot = request.ready_slot;
                desc.k_stage = transfer_ring->pool_data + size_t(desc.slot)*desc.k_bytes;
                desc.v_stage = transfer_ring->pool_data +
                    size_t(transfer_ring->active_slots)*desc.k_bytes +
                    size_t(desc.slot)*desc.v_bytes;
                if (request.deadline_sample) {
                    kv_stream_record_deadline<<<1, 1, 0, ctx.stream()>>>(
                        transfer_ring->ready_flags_device + desc.slot,
                        transfer_ring->deadline_counters_device + 0,
                        transfer_ring->deadline_counters_device + 1);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
            CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), transfer_ring->ready[ready_slot], 0));
            ++transfer_ring->compute_stream_waits;

            // Coalesce ready pages that occupy consecutive plane slots. The
            // head stride remains the full active-ring plane width, while the
            // tensor's token extent grows across adjacent slots.
            // Kept on the raw convert flag: turbo-fast runs never enter this
            // loop (nothing streams, or a single staged page needs no coalescing).
            while (!convert_to_f16 &&
                    streamed_span_pages < maximum_streamed_span_pages &&
                    chunk + int(streamed_span_pages) < nchunks) {
                auto & candidate = chunks[chunk + streamed_span_pages];
                uint32_t candidate_ready_slot = candidate.slot;
                if (!candidate.streamed) {
                    break;
                }
                if (graph_planned) {
                    auto & request = transfer_ring->graph_requests[candidate.request_index];
                    if (!request.scheduled || request.consumed) {
                        break;
                    }
                    candidate.slot = request.slot;
                    candidate_ready_slot = request.ready_slot;
                    candidate.k_stage = transfer_ring->pool_data +
                        size_t(candidate.slot)*candidate.k_bytes;
                    candidate.v_stage = transfer_ring->pool_data +
                        size_t(transfer_ring->active_slots)*candidate.k_bytes +
                        size_t(candidate.slot)*candidate.v_bytes;
                }
                if (candidate.slot != desc.slot + streamed_span_pages ||
                        candidate.token_begin != desc.token_begin +
                            int64_t(streamed_span_pages)*block_tokens) {
                    break;
                }
                if (graph_planned) {
                    auto & request = transfer_ring->graph_requests[candidate.request_index];
                    if (request.deadline_sample) {
                        kv_stream_record_deadline<<<1, 1, 0, ctx.stream()>>>(
                            transfer_ring->ready_flags_device + candidate.slot,
                            transfer_ring->deadline_counters_device + 0,
                            transfer_ring->deadline_counters_device + 1);
                        CUDA_CHECK(cudaGetLastError());
                    }
                }
                if (candidate_ready_slot != ready_slot) {
                    CUDA_CHECK(cudaStreamWaitEvent(
                        ctx.stream(), transfer_ring->ready[candidate_ready_slot], 0));
                    ++transfer_ring->compute_stream_waits;
                    ready_slot = candidate_ready_slot;
                }
                ++streamed_span_pages;
            }
            desc.token_count = int64_t(streamed_span_pages)*block_tokens;
            if (resident_cache != nullptr) {
                ++resident_cache->stats.streamed_attention_spans;
                resident_cache->stats.streamed_pages_attended += streamed_span_pages;
            }
        } else {
            if (effective_convert) {
                // Generic quantized K/V is converted one page at a time into
                // the bounded workspace. Keep resident pages separate so the
                // fallback never creates a context-sized F16 allocation.
                upload(desc, ctx.stream());
                if (desc.upload && resident_cache->precise_dirty_tracking[resident_layer]) {
                    resident_cache->dirty[kv_stream_resident_index(
                        resident_cache, resident_layer, uint32_t(chunk))] = 0;
                }
                ++resident_cache->stats.resident_attention_spans;
                ++resident_cache->stats.resident_pages_attended;
            } else {
                // Native kernels consume the resident K/V prefix in one span.
                if (chunk > 0) {
                    continue;
                }
                const uint32_t resident_span_pages =
                    std::min<uint32_t>(uint32_t(nchunks), resident_layer_pages);
                GGML_ASSERT(resident_span_pages > 0);
                for (uint32_t page = 0; page < resident_span_pages; ++page) {
                    upload(chunks[page], ctx.stream());
                    if (chunks[page].upload &&
                            resident_cache->precise_dirty_tracking[resident_layer]) {
                        resident_cache->dirty[
                            kv_stream_resident_index(resident_cache, resident_layer, page)] = 0;
                    }
                }
                desc.token_count = int64_t(resident_span_pages)*block_tokens;
                desc.k_head_bytes = desc.k_row_bytes*desc.token_count;
                desc.k_bytes = desc.k_head_bytes*K->ne[2];
                desc.v_head_bytes = desc.v_row_bytes*desc.token_count;
                desc.v_bytes = desc.v_head_bytes*V->ne[2];
                ++resident_cache->stats.resident_attention_spans;
                resident_cache->stats.resident_pages_attended += resident_span_pages;
            }
        }

        ggml_tensor staged_k = *K;
        ggml_tensor staged_v = *V;
        staged_k.data = desc.k_stage;
        staged_k.ne[1] = desc.token_count;
        staged_k.nb[1] = desc.k_stage_token_stride;
        staged_k.nb[2] = desc.k_stage_head_stride;
        staged_k.nb[3] = desc.k_stage_token_stride*desc.token_count;
        staged_v.data = desc.v_stage;
        staged_v.ne[1] = desc.token_count;
        staged_v.nb[1] = desc.v_stage_token_stride;
        staged_v.nb[2] = desc.v_stage_head_stride;
        staged_v.nb[3] = desc.v_stage_token_stride*desc.token_count;
        if (turbo_fast) {
            // turbo_fast implies nchunks == 1, so the single chunk spans all
            // K->ne[1] rows; the native FA path needs the full extent.
            GGML_ASSERT(staged_k.ne[1] == K->ne[1]);
        }

        ggml_tensor converted_k{};
        ggml_tensor converted_v{};
        if (effective_convert) {
            GGML_ASSERT(transfer_ring->conversion_data != nullptr);
            const size_t k_elements = size_t(K->ne[0])*desc.token_count*K->ne[2];
            const size_t v_elements = size_t(V->ne[0])*desc.token_count*V->ne[2];
            const size_t k_f16_bytes = k_elements*sizeof(half);
            const size_t v_f16_offset = GGML_PAD(k_f16_bytes, 128);
            const size_t v_f16_bytes = v_elements*sizeof(half);
            GGML_ASSERT(v_f16_offset <= transfer_ring->conversion_bytes &&
                v_f16_bytes <= transfer_ring->conversion_bytes - v_f16_offset);

            auto convert_page = [&](const ggml_tensor & src, half * converted,
                    size_t elements, to_fp16_cuda_t converter) {
                if (converter == nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        converted, src.data, elements*sizeof(half),
                        cudaMemcpyDeviceToDevice, ctx.stream()));
                    return;
                }
                converter(src.data, converted, elements, ctx.stream());
            };

            auto * converted_k_data = reinterpret_cast<half *>(transfer_ring->conversion_data);
            auto * converted_v_data = reinterpret_cast<half *>(
                transfer_ring->conversion_data + v_f16_offset);
            convert_page(staged_k, converted_k_data, k_elements, converter_k);
            convert_page(staged_v, converted_v_data, v_elements, converter_v);

            converted_k = staged_k;
            converted_k.type = GGML_TYPE_F16;
            converted_k.data = converted_k_data;
            converted_k.nb[0] = sizeof(half);
            converted_k.nb[1] = size_t(K->ne[0])*K->ne[2]*sizeof(half);
            converted_k.nb[2] = size_t(K->ne[0])*sizeof(half);
            converted_k.nb[3] = converted_k.nb[1]*converted_k.ne[1];
            converted_v = staged_v;
            converted_v.type = GGML_TYPE_F16;
            converted_v.data = converted_v_data;
            converted_v.nb[0] = sizeof(half);
            converted_v.nb[1] = size_t(V->ne[0])*V->ne[2]*sizeof(half);
            converted_v.nb[2] = size_t(V->ne[0])*sizeof(half);
            converted_v.nb[3] = converted_v.nb[1]*converted_v.ne[1];
        }
        ggml_tensor staged_mask{};
        ggml_tensor * staged_mask_ptr = nullptr;
        if (mask != nullptr) {
            staged_mask = *mask;
            staged_mask.data = static_cast<char *>(mask->data) + desc.token_begin*mask->nb[0];
            staged_mask.ne[0] = desc.token_count;
            staged_mask_ptr = &staged_mask;
        }
        GGML_ASSERT(staged_mask_ptr == nullptr || staged_mask_ptr->ne[0] == staged_k.ne[1]);

        ggml_tensor staged_dst = *dst;
        staged_dst.src[1] = effective_convert ? &converted_k : &staged_k;
        staged_dst.src[2] = effective_convert ? &converted_v : &staged_v;
        staged_dst.src[3] = staged_mask_ptr;

        // Preserve normal CUDA flash attention when the active cache is fully resident or fits in one streamed page.
        // This avoids a partial reduction and keeps logits identical to a non-streamed cache.
        if (!effective_convert && (streamed_chunks.empty() || nchunks == 1)) {
            ggml_cuda_flash_attn_ext(ctx, &staged_dst);
            if (desc.streamed) {
                if (graph_planned) {
                    kv_stream_graph_release(transfer_ring, desc.request_index, ctx.stream());
                    kv_stream_graph_fill_free_slots(transfer_ring);
                } else {
                    CUDA_CHECK(cudaEventRecord(transfer_ring->consumed[desc.slot], ctx.stream()));
                }
            }
            return;
        }

        GGML_ASSERT(needs_partial_reduction);

        // Keep each staged KV span alive while all bounded query tiles consume it.
        // This bounds vector scratch without issuing another H2D transfer for the span.
        for (int64_t query_begin = 0; query_begin < Q->ne[1]; query_begin += workspace_queries) {
            const int64_t query_count = std::min<int64_t>(
                workspace_queries, Q->ne[1] - query_begin);
            ggml_tensor query_q = *Q;
            query_q.data = static_cast<char *>(Q->data) + query_begin*Q->nb[1];
            query_q.ne[1] = query_count;

            ggml_tensor query_mask{};
            ggml_tensor * query_mask_ptr = nullptr;
            if (staged_mask_ptr != nullptr) {
                query_mask = *staged_mask_ptr;
                query_mask.data = static_cast<char *>(staged_mask_ptr->data) +
                    query_begin*mask->nb[1];
                query_mask.ne[1] = query_count;
                query_mask_ptr = &query_mask;
            }

            ggml_tensor query_dst = staged_dst;
            query_dst.ne[1] = query_count;
            query_dst.src[0] = &query_q;
            query_dst.src[3] = query_mask_ptr;

            if (use_mma_prefill) {
                ggml_cuda_flash_attn_ext_mma_f16_partial_case<256, 256, 8, 8>(
                    ctx, &query_dst, parts.ptr, meta.ptr);
                if (resident_cache != nullptr) {
                    ++resident_cache->stats.mma_prefill_attention_spans;
                }
            } else {
                if (effective_convert) {
                    ggml_cuda_flash_attn_ext_vec_partial_case<
                        KV_STREAM_HEAD_DIM, GGML_TYPE_F16, GGML_TYPE_F16>(
                            ctx, &query_dst, parts.ptr, meta.ptr, partial_count);
                } else {
#ifdef GGML_CUDA_FA_ALL_QUANTS
                    GGML_ASSERT(native_partial != nullptr);
                    native_partial(ctx, &query_dst, parts.ptr, meta.ptr, partial_count);
#else
                    GGML_ABORT("native quantized KV streaming requires GGML_CUDA_FA_ALL_QUANTS");
#endif // GGML_CUDA_FA_ALL_QUANTS
                }
            }

            const int tile_nrows = int(query_count*rows_per_query);
            const size_t row_offset = size_t(query_begin*rows_per_query);
            const dim3 blocks(tile_nrows, 1, 1);
            const dim3 threads(KV_STREAM_HEAD_DIM, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params(blocks, threads, 0, ctx.stream());
            ggml_cuda_kernel_launch(
                kv_stream_accumulate_chunk_results<KV_STREAM_HEAD_DIM>, launch_params,
                parts.ptr, meta.ptr, accumulator.ptr + row_offset*dst->ne[0],
                accumulator_meta.ptr + row_offset, tile_nrows, chunk == 0, partial_count);
            CUDA_CHECK(cudaGetLastError());
        }

        if (desc.streamed) {
            if (graph_planned) {
                for (uint32_t page = 0; page < streamed_span_pages; ++page) {
                    kv_stream_graph_release(
                        transfer_ring, chunks[chunk + page].request_index, ctx.stream());
                }
                kv_stream_graph_fill_free_slots(transfer_ring);
            } else {
                for (uint32_t page = 0; page < streamed_span_pages; ++page) {
                    CUDA_CHECK(cudaEventRecord(
                        transfer_ring->consumed[chunks[chunk + page].slot], ctx.stream()));
                }
                // Refill exactly the consumed pages so freed slots are reused
                // one to one and no batch ever waits on a live consumer.
                size_t remaining = streamed_span_pages;
                while (remaining > 0 && stream_index < streamed_chunks.size()) {
                    const size_t got = schedule_streamed_batch(stream_index, remaining);
                    stream_index += got;
                    remaining -= got;
                }
            }
            chunk += int(streamed_span_pages) - 1;
        }
    }

    const dim3 blocks(nrows, 1, 1);
    const dim3 threads(KV_STREAM_HEAD_DIM, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(kv_stream_normalize_chunk_results<KV_STREAM_HEAD_DIM>, launch_params,
        accumulator.ptr, accumulator_meta.ptr, static_cast<float *>(dst->data), nrows);
    CUDA_CHECK(cudaGetLastError());
}

template <int ncols1>
__launch_bounds__(FATTN_KQ_STRIDE/2, 1)
static __global__ void flash_attn_mask_to_KV_max(
        const half2 * mask_ptr, int * KV_max_ptr, const int ne30, const int64_t s31, const uint3 ne33, const int64_t s33) {
    const half2 * GGML_CUDA_RESTRICT mask   = mask_ptr;
    int         * GGML_CUDA_RESTRICT KV_max = KV_max_ptr;

    const int ne31     = gridDim.x;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int jt       = blockIdx.x;

    mask += fastmodulo(sequence, ne33)*s33 + jt*ncols1*s31;

    __shared__ int buf_iw[WARP_SIZE];
    if (tid < WARP_SIZE) {
        buf_iw[tid] = 1;
    }
    ggml_cuda_pdl_sync();
    __syncthreads();

    int KV_max_sj = (ne30 - 1) * FATTN_KQ_STRIDE;
    for (; KV_max_sj >= 0; KV_max_sj -= FATTN_KQ_STRIDE) {
        int all_inf = 1;

#pragma unroll
        for (int j = 0; j < ncols1; ++j) {
            const float2 tmp = __half22float2(mask[j*s31 + KV_max_sj/2 + tid]);
            all_inf = all_inf && int(isinf(tmp.x)) && int(isinf(tmp.y));
        }

        all_inf = warp_reduce_all(all_inf);
        if (tid % WARP_SIZE == 0) {
            buf_iw[tid / WARP_SIZE] = all_inf;
        }
        __syncthreads();
        all_inf = buf_iw[tid % WARP_SIZE];
        __syncthreads();
        all_inf = warp_reduce_all(all_inf);

        if (!all_inf) {
            break;
        }
    }

    // If the break in the loop was not triggered, KV_max_sj is now -FATTN_KQ_STRIDE.
    // If the break was triggered it's the lower edge of the tile with the first non-masked values.
    // In either case, walk back the decrementation by FATTN_KQ_STRIDE.
    KV_max_sj += FATTN_KQ_STRIDE;

    if (threadIdx.x != 0) {
        return;
    }

    KV_max[sequence*ne31 + jt] = KV_max_sj;
}

template <int ncols1>
void launch_fattn_mask_to_KV_max(const ggml_cuda_kernel_launch_params & params, const half2 * mask, int * KV_max, int iter_k, int64_t s31, uint3 ne33, int64_t s33) {
    ggml_cuda_kernel_launch(flash_attn_mask_to_KV_max<ncols1>, params, mask, KV_max, iter_k, s31, ne33, s33);
}

#define DECL_FATTN_MASK(ncols1) \
    template void launch_fattn_mask_to_KV_max<ncols1>(const ggml_cuda_kernel_launch_params &, const half2 *, int *, int, int64_t, uint3, int64_t)

DECL_FATTN_MASK(1);
DECL_FATTN_MASK(2);
DECL_FATTN_MASK(4);
DECL_FATTN_MASK(8);
DECL_FATTN_MASK(16);
DECL_FATTN_MASK(32);
DECL_FATTN_MASK(64);

#undef DECL_FATTN_MASK

template<int D> // D == head size
__launch_bounds__(D, 1)
static __global__ void flash_attn_combine_results(
        const float  * VKQ_parts_ptr,
        const float2 * VKQ_meta_ptr,
        float * dst_ptr,
        const int parallel_blocks) {
    ggml_cuda_pdl_lc();
    const float  * GGML_CUDA_RESTRICT VKQ_parts = VKQ_parts_ptr;
    const float2 * GGML_CUDA_RESTRICT VKQ_meta  = VKQ_meta_ptr;
    float        * GGML_CUDA_RESTRICT dst       = dst_ptr;
    // Dimension 0: threadIdx.x
    // Dimension 1: blockIdx.x
    // Dimension 2: blockIdx.y
    // Dimension 3: blockIdx.z
    // Memory layout is permuted with [0, 2, 1, 3]

    const int ne01 = gridDim.x;
    const int ne02 = gridDim.y;

    const int col      = blockIdx.x;
    const int head     = blockIdx.y;
    const int sequence = blockIdx.z;

    const int j_dst_unrolled = (sequence*ne01 + col)*ne02 + head;

    VKQ_parts += j_dst_unrolled * parallel_blocks*D;
    VKQ_meta  += j_dst_unrolled * parallel_blocks;
    dst       += j_dst_unrolled *                 D;

    const int tid = threadIdx.x;
    __builtin_assume(tid < D);

    extern __shared__ float2 meta[];
    ggml_cuda_pdl_sync();
    for (int i = tid; i < 2*parallel_blocks; i += D) {
        ((float *) meta)[i] = ((const float *)VKQ_meta) [i];
    }

    __syncthreads();

    float kqmax = meta[0].x;
    for (int l = 1; l < parallel_blocks; ++l) {
        kqmax = max(kqmax, meta[l].x);
    }

    float VKQ_numerator   = 0.0f;
    float VKQ_denominator = 0.0f;
#if defined(GCN) || defined(CDNA)
    // compute the scales once in shared memory, the unrolled loop then needs few registers and keeps the occupancy
    __syncthreads();
    for (int l = tid; l < parallel_blocks; l += D) {
        meta[l].x = expf(meta[l].x - kqmax);
    }
    __syncthreads();
#pragma unroll 4
    for (int l = 0; l < parallel_blocks; ++l) {
        VKQ_denominator += meta[l].x * meta[l].y;
    }
#pragma unroll 8
    for (int l = 0; l < parallel_blocks; ++l) {
        VKQ_numerator += meta[l].x * VKQ_parts[(int64_t) l*D + tid];
    }
#else
#ifdef GGML_USE_HIP
#pragma unroll 8
#endif // GGML_USE_HIP
    for (int l = 0; l < parallel_blocks; ++l) {
        const float KQ_max_scale = expf(meta[l].x - kqmax);

        VKQ_numerator   += KQ_max_scale * VKQ_parts[l*D + tid];
        VKQ_denominator += KQ_max_scale * meta[l].y;
    }
#endif // defined(GCN) || defined(CDNA)

    dst[tid] = fattn_normalize(VKQ_numerator, VKQ_denominator);
}

template <int DV>
void launch_fattn_combine_results(const ggml_cuda_kernel_launch_params & params, const float * parts, const float2 * meta, float * dst, int parallel_blocks) {
    ggml_cuda_kernel_launch(flash_attn_combine_results<DV>, params, parts, meta, dst, parallel_blocks);
}

#define DECL_FATTN_COMBINE(DV) \
    template void launch_fattn_combine_results<DV>(const ggml_cuda_kernel_launch_params &, const float *, const float2 *, float *, int)

DECL_FATTN_COMBINE(40);
DECL_FATTN_COMBINE(64);
DECL_FATTN_COMBINE(72);
DECL_FATTN_COMBINE(80);
DECL_FATTN_COMBINE(96);
DECL_FATTN_COMBINE(112);
DECL_FATTN_COMBINE(128);
DECL_FATTN_COMBINE(256);
DECL_FATTN_COMBINE(512);

#undef DECL_FATTN_COMBINE

#if !defined(GGML_USE_MUSA)

// columns per thread and pass of flash_attn_mask_to_sparse_indices, fewer for 8 queries to limit the registers for the loads
static constexpr __host__ __device__ int flash_attn_mask_to_sparse_indices_cpt(const int ncols1) {
    return ncols1 == 1 ? 64 : 16;
}

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
// coalesced loads of 8 columns, a thread then compacts cpt contiguous columns
// aligned: ne30, s31, s33 are multiples of 8 and the mask is 16 byte aligned, else the 8 columns are loaded one by one
template <int ncols1, bool oob, bool aligned, int nthreads>
__launch_bounds__(nthreads, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = nthreads/warp_size;
    constexpr int cpt       = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    constexpr int nload     = cpt/8;
    using sel_t = std::conditional_t<nload == 8, uint64_t, std::conditional_t<nload == 4, uint32_t, uint16_t>>;
    static_assert(nload == 8 || nload == 4 || nload == 2, "bad nload");

    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_counts[nwarps];
    // one byte per 8 columns: bit e is set if column 8*c + e is selected
    __shared__ __align__(8) uint8_t sel_lds[nthreads*nload];

    int row_count = 0;
    for (int i0 = 0; i0 < ne30; i0 += nthreads*cpt) {
        // -inf has all exponent bits set, as does any other non-finite value
        int4 tmp[ncols1][nload];
#pragma unroll
        for (int q = 0; q < ncols1; ++q) {
#pragma unroll
            for (int l = 0; l < nload; ++l) {
                const int i = i0 + 8*(l*nthreads + tid);
                tmp[q][l] = make_int4(0x7c007c00, 0x7c007c00, 0x7c007c00, 0x7c007c00);
                if (oob && q >= q1 - q0) {
                    continue;
                }
                if constexpr (aligned) {
                    if (i < ne30) {
                        ggml_cuda_memcpy_1<16>(&tmp[q][l], mask + q*s31 + i);
                    }
                } else {
                    __align__(16) half h[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        h[e] = i + e < ne30 ? mask[q*s31 + i + e] : __ushort_as_half(0x7c00);
                    }
                    ggml_cuda_memcpy_1<16>(&tmp[q][l], h);
                }
            }
        }
#pragma unroll
        for (int l = 0; l < nload; ++l) {
            uint32_t sel_l = 0;
#pragma unroll
            for (int q = 0; q < ncols1; ++q) {
                const int w[4] = {tmp[q][l].x, tmp[q][l].y, tmp[q][l].z, tmp[q][l].w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sel_l |= uint32_t((w[k] & 0x00007c00) != 0x00007c00) << (2*k + 0);
                    sel_l |= uint32_t((w[k] & 0x7c000000) != 0x7c000000) << (2*k + 1);
                }
            }
            sel_lds[l*nthreads + tid] = sel_l;
        }
        __syncthreads();

        const int i_t = i0 + tid*cpt;
        sel_t sel_bits;
        memcpy(&sel_bits, sel_lds + tid*nload, sizeof(sel_bits));
        uint64_t sel = sel_bits;

        const int cnt  = __popcll(sel);
        const int incl = warp_prefix_inclusive_sum<int, warp_size>(cnt);
        if (lane == warp_size - 1) {
            warp_counts[warp] = incl;
        }
        __syncthreads();

        int dst   = row_count + incl - cnt;
        int total = 0;
#pragma unroll
        for (int w = 0; w < nwarps; ++w) {
            const int c = warp_counts[w];
            dst   += w < warp ? c : 0;
            total += c;
        }
        while (sel != 0 && dst < n_kv_max) {
            indices[dst++] = i_t + __ffsll((unsigned long long) sel) - 1;
            sel &= sel - 1;
        }
        row_count += total;
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += nthreads) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}

template <bool aligned, int nthreads>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, dim3(nthreads, 1, 1), 0, stream);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false, aligned, nthreads> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true,  aligned, nthreads> :
                                             flash_attn_mask_to_sparse_indices<8, false, aligned, nthreads>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
}

template <bool aligned>
static void launch_mask_to_sparse_indices(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, const int32_t n_queries, const int32_t ncols1, const int32_t n_kv_max,
        const int64_t s31, const int64_t s33, const dim3 blocks_num, cudaStream_t stream) {
    // the smallest block that scans the row in one pass
    const int64_t cpt = flash_attn_mask_to_sparse_indices_cpt(ncols1);
    if (mask->ne[0] <= 256*cpt) {
        launch_mask_to_sparse_indices<aligned, 256>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else if (mask->ne[0] <= 512*cpt) {
        launch_mask_to_sparse_indices<aligned, 512>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<aligned, 1024>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);

    if (mask->ne[0] % 8 == 0 && s31 % 8 == 0 && s33 % 8 == 0 && (uintptr_t) mask->data % 16 == 0) {
        launch_mask_to_sparse_indices<true>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    } else {
        launch_mask_to_sparse_indices<false>(mask, indices, counts, n_queries, ncols1, n_kv_max, s31, s33, blocks_num, stream);
    }
#endif // !defined(GGML_USE_MUSA)
}

#ifdef GGML_USE_HIP
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // the sparse tile variants are compiled without logit softcap, see ggml_cuda_flash_attn_ext_tile_may_use_sparse
    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // CDNA and RDNA: the cost of the sparse kernel grows with the number of gathered rows nq*n_kv_max,
    // the break even depends on the fraction of selected positions n_kv_max/n_kv. Tuned on gfx908, gfx1100 and gfx1201.
    const int64_t n_gather = Q->ne[1]*int64_t(n_kv_max);
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (4*int64_t(n_kv_max) > n_kv) {
            return 2*n_gather <= n_kv;
        }
        return n_gather <= (8*int64_t(n_kv_max) > n_kv ? 4 : 8)*n_kv;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) {
        if (2*int64_t(n_kv_max) > n_kv) {
            return false;
        }
        return 4*int64_t(n_kv_max) > n_kv ? n_gather <= 4*n_kv : true;
    }
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        if (2*int64_t(n_kv_max) > n_kv) {
            return false;
        }
        if (4*int64_t(n_kv_max) > n_kv) {
            return n_gather <= n_kv;
        }
        return 8*int64_t(n_kv_max) > n_kv ? n_gather <= 2*n_kv : true;
    }

    if (GGML_CUDA_CC_IS_GCN(cc)) {
        // Sparse compaction is not beneficial when the selected positions exceed 25% of the KV cache.
        if (n_kv_max > n_kv/4) {
            return false;
        }

        const int gqa_ratio = Q->ne[2] / K->ne[2];

        if (DKQ == 72 && DV == 72) {
            return n_kv >= 8192;
        }
        if (DKQ == 80 && DV == 80) {
            return n_kv >= 16384;
        }
        if (DKQ == 96 && DV == 96) {
            return n_kv >= 16384;
        }
        if (DKQ == 112 && DV == 112) {
            return n_kv >= 16384;
        }
        if (DKQ == 128 && DV == 128) {
            return n_kv >= 8192;
        }
        if (DKQ == 192 && DV == 128) {
            return n_kv >= 16384;
        }
        if (DKQ == 256 && DV == 256) {
            if (gqa_ratio == 2) {
                return (n_kv_max <= DKQ && n_kv >= 16384) ||
                       (n_kv >= 32768 && (Q->ne[1] == 1 || n_kv_max <= 2*DKQ));
            }
            return n_kv >= 4096 && (Q->ne[1] == 1 || n_kv_max < n_kv/8);
        }
        if (DKQ == 320 && DV == 256) {
            return n_kv >= 65536 && gqa_ratio >= 64;
        }
        if (DKQ == 512 && DV == 512) {
            return n_kv >= 16384 && gqa_ratio >= 16;
        }
        if (DKQ == 576 && DV == 512) {
            return n_kv >= 32768 && gqa_ratio >= 32;
        }
    }

    return false;
}
#endif // GGML_USE_HIP

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) && dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);
#endif // !defined(GGML_USE_MUSA)
}

// Keep the selector's compiled-case check in lockstep with the launcher.
static int ggml_cuda_fattn_mma_ncols(const int cc, const int DKQ, const int ncols2, const int64_t ne1) {
    if (ncols2 <= 8 && turing_mma_available(cc) && ne1 <= 8/ncols2) {
        return 8;
    }
    if (ncols2 <= 16 && ne1 <= 16/ncols2) {
        return 16;
    }
    if (ne1 <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        return 32;
    }
    return 64;
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    const int ncols = ggml_cuda_fattn_mma_ncols(cc, DKQ, ncols2, Q->ne[1]);

    if constexpr (ncols2 <= 8) {
        if (ncols == 8) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (!volta_mma_available(cc) && Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (ncols == 32) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

static constexpr int ggml_cuda_flash_attn_ext_mma_f16_ncols2_max(const int dkq) {
    switch (dkq) {
        case  40: return  1;
        case  72: return  1;
        case  96: return  2;
        case 112: return  1;
        case 192: return 16;
        case 320: return 32;
        case 576: return 16;
        default:  return  8;
    }
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    // Quantized K/V, including Turbo, use dequantizing tile loaders; the 16-byte stride check below is for plain tensors.
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head, an indexed bias is read per Q head (grouping it is slower on RDNA3)
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0 &&
        !(ggml_flash_attn_ext_bias_is_indexed(dst) && GGML_CUDA_CC_IS_RDNA3(cc));
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }
    // on Ampere and newer the bias bins of grouped Q heads are staged in shared memory with 16 byte copies
    if (ggml_flash_attn_ext_bias_is_indexed(dst) && cp_async_available(cc) && ((uintptr_t) dst->src[7]->data) % 16 != 0) {
        use_gqa_opt = false;
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    const int ncols2_max = ggml_cuda_flash_attn_ext_mma_f16_ncols2_max(int(Q->ne[0]));

    // On Volta and RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask:
    int ncols2 = 1;
    if (cc == GGML_CUDA_CC_VOLTA || (amd_wmma_available(cc) && gqa_ratio % 2 == 0)) {
        while (gqa_ratio % (2*ncols2) == 0 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
    } else {
        while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
    }
    if (Q->ne[0] == 80 && ncols2 == 2) { // Gap in the compiled ncols2 values.
        return 1;
    }
    return ncols2;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    switch (ncols2) {
        case 8:
            if constexpr (DKQ == 64 || DKQ == 80 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 4:
            if constexpr (DKQ == 64 || DKQ == 80 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 2:
            if constexpr (DKQ == 64 || DKQ == 96 || DKQ == 128 || DKQ == 256 || DKQ == 512) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        case 1:
            if constexpr (DKQ <= 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        default:
            GGML_ABORT("fatal error");
    }
}

// ---------------------------------------------------------------------------
// turbo4 fused MMA decode dispatch (mirrors the f16 switch helpers, type-parametric).
// Only reached from the fused gate in ggml_cuda_flash_attn_ext (turbo KV decode, Q->ne[1] <= 4, turing MMA; which
// pairs at which head dims: turbo56_matched and turbo234_matched there).
//
// The reachable (ncols1, ncols2) set for Q->ne[1] in {1..4} with GQA-packing is exactly
// {(1,8),(2,8),(4,8),(2,4),(4,4),(4,2),(8,1)} - the 7 compiled instances per D (no (8,1) at 512). Each ncols2
// has an explicit dispatcher so ONLY those pairs are instantiated (an unguarded ncols1=8/ncols2
// fallthrough would also instantiate uncompiled cases like (8,4) -> link error).

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_turbo_dispatch_ncols1_8(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0]; // ncols2 == 8: (1,8),(2,8),(4,8)
    if (Q->ne[1] <= 1) { ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 1, 8, type_K, type_V>(ctx, dst); return; }
    if (Q->ne[1] <= 2) { ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 2, 8, type_K, type_V>(ctx, dst); return; }
    ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 4, 8, type_K, type_V>(ctx, dst); // Q->ne[1] in {3,4}
}
template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_turbo_dispatch_ncols1_4(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0]; // ncols2 == 4: (2,4),(4,4)
    if (Q->ne[1] <= 2) { ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 2, 4, type_K, type_V>(ctx, dst); return; }
    ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 4, 4, type_K, type_V>(ctx, dst); // Q->ne[1] in {3,4}
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_turbo_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Mirror the f16 use_gqa_opt computation. Quantized tensors are skipped in the nb%16 loop.
    // A mask with a head dimension is not shared by the Q heads of a K/V head.
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    if (use_gqa_opt && gqa_ratio > 4) {                                  // ncols2 = 8
        ggml_cuda_flash_attn_ext_mma_turbo_dispatch_ncols1_8<DKQ, DV, type_K, type_V>(ctx, dst);
        return;
    }
    if (use_gqa_opt && gqa_ratio > 2) {                                  // ncols2 = 4
        ggml_cuda_flash_attn_ext_mma_turbo_dispatch_ncols1_4<DKQ, DV, type_K, type_V>(ctx, dst);
        return;
    }
    if (use_gqa_opt && gqa_ratio > 1) {                                  // ncols2 = 2 -> (4,2)
        ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 4, 2, type_K, type_V>(ctx, dst);
        return;
    }
    if constexpr (DKQ <= 256) {
        ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 8, 1, type_K, type_V>(ctx, dst); // ncols2 = 1 -> (8,1)
    } else {
        GGML_ABORT("fatal error"); // supports_op needs GQA > 1 at head dim 512
    }
}

// Fused turbo MMA decode for a K/V pair with a turbo5_0 / turbo6_0 side: maps the runtime K/V types onto the
// compiled instances. The gate in ggml_cuda_flash_attn_ext calls this only for a pair that
// ggml_cuda_fattn_mma_turbo56_pair_compiled accepts.
template <int D, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_turbo56_pair(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if constexpr (ggml_cuda_fattn_mma_turbo56_pair_compiled(type_K, type_V)) {
        ggml_cuda_flash_attn_ext_mma_turbo_switch_ncols2<D, D, type_K, type_V>(ctx, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

template <int D, ggml_type type_K>
static void ggml_cuda_flash_attn_ext_mma_turbo56_v(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->src[2]->type) {
        case GGML_TYPE_TURBO2_0: ggml_cuda_flash_attn_ext_mma_turbo56_pair<D, type_K, GGML_TYPE_TURBO2_0>(ctx, dst); break;
        case GGML_TYPE_TURBO3_0: ggml_cuda_flash_attn_ext_mma_turbo56_pair<D, type_K, GGML_TYPE_TURBO3_0>(ctx, dst); break;
        case GGML_TYPE_TURBO4_0: ggml_cuda_flash_attn_ext_mma_turbo56_pair<D, type_K, GGML_TYPE_TURBO4_0>(ctx, dst); break;
        case GGML_TYPE_TURBO5_0: ggml_cuda_flash_attn_ext_mma_turbo56_pair<D, type_K, GGML_TYPE_TURBO5_0>(ctx, dst); break;
        case GGML_TYPE_TURBO6_0: ggml_cuda_flash_attn_ext_mma_turbo56_pair<D, type_K, GGML_TYPE_TURBO6_0>(ctx, dst); break;
        default: GGML_ABORT("fatal error");
    }
}

template <int D>
static void ggml_cuda_flash_attn_ext_mma_turbo56(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->src[1]->type) {
        case GGML_TYPE_TURBO2_0: ggml_cuda_flash_attn_ext_mma_turbo56_v<D, GGML_TYPE_TURBO2_0>(ctx, dst); break;
        case GGML_TYPE_TURBO3_0: ggml_cuda_flash_attn_ext_mma_turbo56_v<D, GGML_TYPE_TURBO3_0>(ctx, dst); break;
        case GGML_TYPE_TURBO4_0: ggml_cuda_flash_attn_ext_mma_turbo56_v<D, GGML_TYPE_TURBO4_0>(ctx, dst); break;
        case GGML_TYPE_TURBO5_0: ggml_cuda_flash_attn_ext_mma_turbo56_v<D, GGML_TYPE_TURBO5_0>(ctx, dst); break;
        case GGML_TYPE_TURBO6_0: ggml_cuda_flash_attn_ext_mma_turbo56_v<D, GGML_TYPE_TURBO6_0>(ctx, dst); break;
        default: GGML_ABORT("fatal error");
    }
}

// Env latch for the fused turbo MMA decode path. DEFAULT ON.
//
// The MMA path is correctness-validated (coherent output, KLD == VEC baseline 0.008396)
// and faster than VEC at every depth (beats rival "buun"), BUT it is NOT bit/token-identical
// to the VEC reference: MMA and VEC accumulate the P·V (VKQ) reduction in f16 with different
// reduction trees (tensor-core fragment order vs per-thread VEC order), so a near-tie greedy
// token can flip (~1 in ~25 tokens on a hard tie). This is the same irreducible f16-order
// difference that exists between the base f16-MMA and f16-VEC kernels — not a regression — but
// it fails strict token-identity. GGML_TURBO_MMA_FUSED=0 returns to the generic dispatch (VEC for 1-token steps at D 128/256).
static bool ggml_cuda_turbo_mma_fused() {
    static const bool v = []{
        const char * s = getenv("GGML_TURBO_MMA_FUSED");
        return !(s && s[0] == '0');  // default ON (faster GQA-packed MMA, quality-neutral); GGML_TURBO_MMA_FUSED=0 = VEC kill-switch
    }();
    return v;
}

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40, type_K, type_V>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64, type_K, type_V>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72, type_K, type_V>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80, type_K, type_V>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96, type_K, type_V>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112, type_K, type_V>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16, type_K, type_V>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8, type_K, type_V>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32, type_K, type_V>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512, type_K, type_V>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4, type_K, type_V>(ctx, dst);
            }
        } break;
        case 640: {
            // Padded turbo KV cache for GLM-4.7 Flash (K head_dim=576 zero-padded to 640).
            // D=640 shared memory (Q storage = ncols*(DKQ/2+4)*4) exceeds hardware limit at ncols1>=4.
            // Cap at ncols1=2 (ncols=32): Q=32*324*4=41KB + KV≈37KB = ~78KB total.
            GGML_ASSERT(V->ne[0] == 512);
            if (Q->ne[1] <= 1) {
                ggml_cuda_flash_attn_ext_mma_f16_case<640, 512, 1, 16>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_case<640, 512, 2, 16>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if ((head_size == 0 || head_size == (D)) &&                                                                                 \
            type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                                                \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

// turbo5_0/turbo6_0 blocks hold 128 values, so those pairs have no head dim 64 instance.
#define FATTN_VEC_CASES_NO_D64(type_K_case, type_V_case) \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled.
// head_size == 0 matches any head size, so this also answers whether a K/V pair is supported.
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    // TurboQuant KV cache types.
    FATTN_VEC_CASES_ALL_D(TURBO2_0, F16)
    FATTN_VEC_CASES_ALL_D(TURBO2_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(TURBO2_0, TURBO2_0)
    FATTN_VEC_CASES_ALL_D(TURBO2_0, TURBO3_0)
    FATTN_VEC_CASES_ALL_D(TURBO2_0, TURBO4_0)
    FATTN_VEC_CASES_NO_D64(TURBO2_0, TURBO5_0)
    FATTN_VEC_CASES_NO_D64(TURBO2_0, TURBO6_0)

    FATTN_VEC_CASES_ALL_D(TURBO3_0, F16)
    FATTN_VEC_CASES_ALL_D(TURBO3_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(TURBO3_0, TURBO2_0)
    FATTN_VEC_CASES_ALL_D(TURBO3_0, TURBO3_0)
    FATTN_VEC_CASES_ALL_D(TURBO3_0, TURBO4_0)
    FATTN_VEC_CASES_NO_D64(TURBO3_0, TURBO5_0)
    FATTN_VEC_CASES_NO_D64(TURBO3_0, TURBO6_0)

    FATTN_VEC_CASES_ALL_D(TURBO4_0, F16)
    FATTN_VEC_CASES_ALL_D(TURBO4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(TURBO4_0, TURBO2_0)
    FATTN_VEC_CASES_ALL_D(TURBO4_0, TURBO3_0)
    FATTN_VEC_CASES_ALL_D(TURBO4_0, TURBO4_0)
    FATTN_VEC_CASES_NO_D64(TURBO4_0, TURBO5_0)
    FATTN_VEC_CASES_NO_D64(TURBO4_0, TURBO6_0)

    FATTN_VEC_CASES_NO_D64(TURBO5_0, F16)
    FATTN_VEC_CASES_NO_D64(TURBO5_0, Q8_0)
    FATTN_VEC_CASES_NO_D64(TURBO5_0, TURBO2_0)
    FATTN_VEC_CASES_NO_D64(TURBO5_0, TURBO3_0)
    FATTN_VEC_CASES_NO_D64(TURBO5_0, TURBO4_0)
    FATTN_VEC_CASES_NO_D64(TURBO5_0, TURBO5_0)
    FATTN_VEC_CASES_NO_D64(TURBO5_0, TURBO6_0)

    FATTN_VEC_CASES_NO_D64(TURBO6_0, F16)
    FATTN_VEC_CASES_NO_D64(TURBO6_0, Q8_0)
    FATTN_VEC_CASES_NO_D64(TURBO6_0, TURBO2_0)
    FATTN_VEC_CASES_NO_D64(TURBO6_0, TURBO3_0)
    FATTN_VEC_CASES_NO_D64(TURBO6_0, TURBO4_0)
    FATTN_VEC_CASES_NO_D64(TURBO6_0, TURBO5_0)
    FATTN_VEC_CASES_NO_D64(TURBO6_0, TURBO6_0)

    // TurboQuant V cache with a non-turbo K cache.
    // The auto-asymmetric cache mode upgrades K to q8_0 while V stays turbo,
    // so these pairs need a compiled vector kernel instance as well.
    FATTN_VEC_CASES_ALL_D(F16,  TURBO2_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, TURBO2_0)
    FATTN_VEC_CASES_ALL_D(F16,  TURBO3_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, TURBO3_0)
    FATTN_VEC_CASES_ALL_D(F16,  TURBO4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, TURBO4_0)
    FATTN_VEC_CASES_NO_D64(F16,  TURBO5_0)
    FATTN_VEC_CASES_NO_D64(Q8_0, TURBO5_0)
    FATTN_VEC_CASES_NO_D64(F16,  TURBO6_0)
    FATTN_VEC_CASES_NO_D64(Q8_0, TURBO6_0)

    return nullptr;
}

// A K/V pair has a compiled vector kernel instance, independent of the head size.
static bool ggml_cuda_fattn_vec_pair_supported(const ggml_type type_K, const ggml_type type_V) {
    return ggml_cuda_get_fattn_vec_case(0, type_K, type_V) != nullptr;
}

#define FATTN_VEC_CASE_D512(type_K, type_V)                                                                          \
    {                                                                                                                \
        const bool type_K_okay = K->type == (type_K) || (K->type == GGML_TYPE_F32 && (type_K) == GGML_TYPE_F16);   \
        const bool type_V_okay = V->type == (type_V) || (V->type == GGML_TYPE_F32 && (type_V) == GGML_TYPE_F16);   \
        if (Q->ne[0] == 512 && type_K_okay && type_V_okay) {                                                        \
            ggml_cuda_flash_attn_ext_vec_case_d512<type_K, type_V>(ctx, dst);                                       \
            return;                                                                                                  \
        }                                                                                                            \
    }                                                                                                                \

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

#ifdef GGML_USE_HIP
    // D=512 decode (ncols=1) VEC path: K=q8_0 + common V types.
#if GGML_CUDA_FA_Q8_0_F16
    FATTN_VEC_CASE_D512(GGML_TYPE_Q8_0, GGML_TYPE_F16)
#endif
#if GGML_CUDA_FA_Q8_0_Q8_0
    FATTN_VEC_CASE_D512(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
#endif
#if GGML_CUDA_FA_Q8_0_BF16
    FATTN_VEC_CASE_D512(GGML_TYPE_Q8_0, GGML_TYPE_BF16)
#endif
#if GGML_CUDA_FA_Q8_0_TURBO2_0
    FATTN_VEC_CASE_D512(GGML_TYPE_Q8_0, GGML_TYPE_TURBO2_0)
#endif
#if GGML_CUDA_FA_Q8_0_TURBO3_0
    FATTN_VEC_CASE_D512(GGML_TYPE_Q8_0, GGML_TYPE_TURBO3_0)
#endif
#if GGML_CUDA_FA_Q8_0_TURBO4_0
    FATTN_VEC_CASE_D512(GGML_TYPE_Q8_0, GGML_TYPE_TURBO4_0)
#endif
#endif // GGML_USE_HIP

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        // The f16 fallback needs a generic f16 dequantizer for the types that are not f16 already.
        // The turbo KV types have none, so they must have a compiled vector kernel instance.
        const bool k_needs_f16 = K->type != GGML_TYPE_F16 && ggml_get_to_fp16_cuda(K->type) == nullptr;
        const bool v_needs_f16 = V->type != GGML_TYPE_F16 && ggml_get_to_fp16_cuda(V->type) == nullptr;
        if (k_needs_f16 || v_needs_f16) {
            GGML_ABORT("fatal error: no FlashAttention vector kernel compiled for K/V types %s-%s",
                ggml_type_name(K->type), ggml_type_name(V->type));
        }
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        case GGML_TYPE_TURBO2_0:
        case GGML_TYPE_TURBO3_0:
        case GGML_TYPE_TURBO4_0:
            // turbo KV types; head-dim geometry is validated separately in
            // ggml_cuda_get_best_fattn_kernel (multiples of 64 only)
            return true;
        case GGML_TYPE_TURBO6_0:
        case GGML_TYPE_TURBO5_0:
            // turbo6/turbo5 KV types; their blocks hold 128 values, so the head dim must be a
            // multiple of 128 (checked in ggml_cuda_get_best_fattn_kernel)
            return true;
        default:
            return false;
    }
}

// TurboQuant KV cache types.
static bool ggml_cuda_fattn_turbo_type(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_TURBO2_0:
        case GGML_TYPE_TURBO3_0:
        case GGML_TYPE_TURBO4_0:
        case GGML_TYPE_TURBO5_0:
        case GGML_TYPE_TURBO6_0:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_pick_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));

    if (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 640:
#ifdef GGML_USE_HIP
            // The D=640 tile kernel exceeds HIP's local memory limit and is not compiled:
            // at ncols=32 the fp16 path needs 67584 B against a 65536 B limit. D=576 needs
            // 63488 B at the same config and is compiled, so it is handled above.
            return BEST_FATTN_KERNEL_NONE;
#endif
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (ggml_cuda_fattn_turbo_type(K->type) || ggml_cuda_fattn_turbo_type(V->type)) {
        // The turbo KV types have no generic f16 dequantizer, so the exact pair needs a
        // compiled vector kernel instance.
        if (!ggml_cuda_fattn_vec_pair_supported(K->type, V->type)) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }
    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // turbo VEC/MMA kernels are instantiated for head dims that are multiples of 64
    {
        auto is_turbo = [](ggml_type t) {
            return t == GGML_TYPE_TURBO2_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO4_0;
        };
        if ((is_turbo(K->type) && K->ne[0] % 64 != 0) ||
            (is_turbo(V->type) && V->ne[0] % 64 != 0)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // turbo5_0/turbo6_0 pack 128 values per block. VEC instances exist for head dims 128 and 256 only. On CUDA at
        // head dim 512 (Gemma 4 global layers), decode on Turing+ uses the fused MMA-turbo kernel for the turbo pairs
        // with instances (ggml_cuda_fattn_mma_turbo56_pair_compiled, gate in ggml_cuda_flash_attn_ext); everything
        // else converts K/V to f16 first and runs the generic MMA-f16 kernel (or the tile kernel at 128/256).
        auto is_turbo56 = [](ggml_type t) {
            return t == GGML_TYPE_TURBO5_0 || t == GGML_TYPE_TURBO6_0;
        };
        // Head dim 512 needs Turing+ MMA: at D=512 the Volta MMA-f16 switch only handles GQA ratios that are a multiple of 4.
        auto turbo56_head_size_ok = [cc](int64_t ne0) {
#ifdef GGML_USE_HIP
            GGML_UNUSED(cc);
            return ne0 == 128 || ne0 == 256;
#else
            return ne0 == 128 || ne0 == 256 || (ne0 == 512 && turing_mma_available(cc));
#endif
        };
        // Only enable 512-wide turbo5/6 V for matching K and V widths.
        if ((is_turbo56(K->type) && !turbo56_head_size_ok(K->ne[0])) ||
            (is_turbo56(V->type) && ((V->ne[0] == 512 && K->ne[0] != 512) || !turbo56_head_size_ok(V->ne[0])))) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }
    const bool bias_indexed = ggml_flash_attn_ext_bias_is_indexed(dst);
    if (bias_indexed) {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        // before Turing and on AMD the mma kernel does not read K/V through kv_rows
        if (kv_rows && !turing_mma_available(cc)) {
            return BEST_FATTN_KERNEL_TILE;
        }
        // tensor cores are only faster for sufficiently large matrices, from 64 columns, grouped Q heads count as columns
        if (volta_mma_available(cc) || turing_mma_available(cc)) {
            return Q->ne[1]*ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst) >= 64 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_TILE;
        }
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // the MMA kernel for DKQ=576 (MLA) reads V from the K data, a separate V needs the tile kernel,
    // which has only the ncols2 = 4 and 16 variants for DKQ=576 and does not read K/V through kv_rows
    if (K->ne[0] == 576 && !V_is_K_view) {
        return kv_rows || gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;
    }

    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // On RDNA4 and RDNA3 the tile kernel is used for q4_0 and q8_0 K/V with GQA and few Q columns, its configs were tuned on RDNA4.
    if ((GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) && ggml_cuda_flash_attn_ext_tile_shall_use_quant(cc, dst)) {
        return BEST_FATTN_KERNEL_TILE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
#ifdef GGML_USE_HIP
    // D=512 VEC is decode-only (ncols=1) with K=q8_0; turbo K types are register-unsafe at D=512.
    const bool d512_v_supported = V->type == GGML_TYPE_F16 || V->type == GGML_TYPE_Q8_0 ||
        V->type == GGML_TYPE_BF16 || V->type == GGML_TYPE_TURBO2_0 ||
        V->type == GGML_TYPE_TURBO3_0 || V->type == GGML_TYPE_TURBO4_0;
    const bool d512_vec_safe = Q->ne[0] == 512 && Q->ne[1] == 1 &&
        K->type == GGML_TYPE_Q8_0 && d512_v_supported;
    const bool can_use_vector_kernel = !bias_indexed && (Q->ne[0] <= 256 || d512_vec_safe)
                                    && Q->ne[0] % 64 == 0
                                    && Q->ne[0] != 192
                                    && K->ne[1] % FATTN_KQ_STRIDE == 0;
#else
    const bool can_use_vector_kernel = !bias_indexed && Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;
#endif

#ifdef GGML_USE_HIP
    // Prefer inline-dequant VEC for small quantized-KV batches. D=512 is limited
    // to the decode-only q8_0 K instances above; larger batches use TILE/MMA.
    if ((ggml_is_quantized(K->type) || ggml_is_quantized(V->type)) && can_use_vector_kernel && Q->ne[1] <= 8) {
        return BEST_FATTN_KERNEL_VEC;
    }
#endif // GGML_USE_HIP

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);

            // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4, a quantized K/V needs a row converter
            const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                (!quantized || (ggml_get_to_fp16_rows_cuda(K->type) && ggml_get_to_fp16_rows_cuda(V->type))) &&
                ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
            if (!quantized) {
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else if (!sparse_decode) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    // the tile kernel for DKQ=576 only has the ncols2 = 4 and 16 variants
    const best_fattn_kernel tile_kernel = Q->ne[0] == 576 && gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (Q->ne[0] == 512 && gqa_ratio % 2 != 0) {
            return BEST_FATTN_KERNEL_NONE; // At D=512 neither the tile nor the Volta MMA-f16 kernel has a case for an odd GQA ratio.
        }
        if (can_use_vector_kernel && Q->ne[1] * ncols2 <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * ncols2 <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        if (Q->ne[0] == 512 && gqa_ratio % 4 != 0) {
            return BEST_FATTN_KERNEL_TILE; // The Volta MMA-f16 switch has no D=512 case for GQA ratios that are not a multiple of 4.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // TQ: RDNA4 fast path for TurboQuant cache types - prefer VEC for quantized K/V at small q-cols
    if (amd_wmma_available(cc) && GGML_CUDA_CC_IS_RDNA4(cc) && gqa_opt_applies && Q->ne[0] <= 128 && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel) {
            if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                if (Q->ne[1] == 1) {
                    if (!gqa_opt_applies) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            } else {
                if (Q->ne[1] <= 2) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        }
        int gqa_ratio_eff_rdna4 = 1;
        const int ncols2_max_rdna4 = (Q->ne[0] == 576 || Q->ne[0] == 640) ? 16 : 8;
        while (gqa_ratio % (2*gqa_ratio_eff_rdna4) == 0 && gqa_ratio_eff_rdna4 < ncols2_max_rdna4) {
            gqa_ratio_eff_rdna4 *= 2;
        }
        if (Q->ne[1] * gqa_ratio_eff_rdna4 <= 8) {
            return BEST_FATTN_KERNEL_TILE;
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }
#ifdef GGML_USE_HIP
    // the sparse tile kernel needs ncols2 > 1, it also handles quantized K/V by converting them to f16
    // the conversion of all of K/V is slower than the vector kernel at small batch sizes unless the GQA ratio is large,
    // K/V are contiguous (fast conversion) and, on RDNA, the context is long
    const bool quantized_kv = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);
    const bool fast_convert = ggml_is_contiguously_allocated(K) && ggml_is_contiguously_allocated(V) &&
        (!GGML_CUDA_CC_IS_RDNA(cc) || n_kv >= 8192);
    if (tile_kernel != BEST_FATTN_KERNEL_NONE &&
            gqa_opt_applies && gqa_ratio % 2 == 0 && (!quantized_kv || Q->ne[1] > 2 || (gqa_ratio >= 12 && fast_convert)) &&
            ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, Q->ne[0], V->ne[0])) {
        return BEST_FATTN_KERNEL_TILE;
    }
#endif // GGML_USE_HIP

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * ncols2 > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * ncols2 > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * ncols2 > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * ncols2 > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * ncols2 > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return tile_kernel;
}

// Whether the kernel family picked above has device code for this op: the same predicates as the kernel guards, and
// for MMA on AMD WMMA the (ncols1, ncols2) instance the launcher will pick (#251).
static bool ggml_cuda_fattn_kernel_has_code(const best_fattn_kernel kernel, const int cc, const ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    float logit_softcap = 0.0f;
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    const bool use_logit_softcap = logit_softcap != 0.0f;

    switch (kernel) {
        case BEST_FATTN_KERNEL_MMA_F16: {
            if (use_logit_softcap && !ggml_cuda_fattn_softcap_has_code(K->ne[0])) {
                return false;
            }
            if (amd_wmma_available(cc)) {
                const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);
                const int ncols  = ggml_cuda_fattn_mma_ncols(cc, K->ne[0], ncols2, Q->ne[1]);
                return ggml_cuda_fattn_amd_wmma_has_code(K->ne[0], ncols/ncols2, ncols2);
            }
            return true;
        }
        case BEST_FATTN_KERNEL_TILE:
            return !use_logit_softcap || ggml_cuda_fattn_softcap_has_code(V->ne[0]);
        case BEST_FATTN_KERNEL_VEC:
            return !use_logit_softcap || ggml_cuda_fattn_softcap_has_code(K->ne[0]);
        default:
            return true;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
    const best_fattn_kernel kernel = ggml_cuda_pick_fattn_kernel(device, dst);
    if (kernel == BEST_FATTN_KERNEL_NONE) {
        return kernel;
    }

    const int cc = ggml_cuda_info().devices[device].cc;
    if (ggml_cuda_fattn_kernel_has_code(kernel, cc, dst)) {
        return kernel;
    }

    // An AMD WMMA shape without an instance falls back to the tile kernel, which the selection above already uses for
    // these head sizes at smaller batches. Anything else, e.g. a logit softcap at a head size no kernel compiles, is
    // declined, so supports_op routes the op elsewhere instead of launching a kernel with no code.
    if (kernel == BEST_FATTN_KERNEL_MMA_F16 && amd_wmma_available(cc) &&
            ggml_cuda_fattn_kernel_has_code(BEST_FATTN_KERNEL_TILE, cc, dst)) {
        return BEST_FATTN_KERNEL_TILE;
    }
    return BEST_FATTN_KERNEL_NONE;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_UNUSED(device);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
            need_f16_K = !ggml_cuda_flash_attn_ext_tile_can_use_quant(ggml_cuda_info().devices[device].cc, dst);
            need_f16_V = need_f16_K;
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);

    // Fused turbo MMA decode gate (DEFAULT ON, see ggml_cuda_turbo_mma_fused; GGML_TURBO_MMA_FUSED=0 disables).
    // Routes turbo KV decode (Q->ne[1] <= 4, Turing+ MMA) for the pairs and head dims in turbo56_matched and
    // turbo234_matched onto the GQA-packed MMA path (KV read once per head-group instead of per query head). Q is
    // ALREADY graph-rotated (src/llama-graph.cpp) and the FA output is inverse-rotated there, so this
    // path does NO inline FWHT and NO src swap. GGML_TURBO_MMA_FUSED=0 falls straight through
    // to the generic dispatch (kill-switch): VEC only for the smallest steps at D 128/256, else f16 conversion + MMA-f16.
    {
        const ggml_tensor * Q = dst->src[0];
        const ggml_tensor * K = dst->src[1];
        const ggml_tensor * V = dst->src[2];
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        // A turbo5_0 / turbo6_0 side with a turbo partner, at head dims 128, 256 and 512 (512 on CUDA only): the pairs in fattn-mma-turbo.cuh.
        // turbo6/turbo6 single-token decode at 512 stays on the f16 conversion.
#if defined(GGML_USE_HIP)
        constexpr bool turbo56_d512 = false;
#else
        constexpr bool turbo56_d512 = true;
#endif // defined(GGML_USE_HIP)
        const bool turbo56_matched = ggml_cuda_fattn_mma_turbo56_pair_compiled(K->type, V->type) &&
            (Q->ne[0] == 128 || Q->ne[0] == 256 || (Q->ne[0] == 512 && turbo56_d512)) &&
            !(Q->ne[0] == 512 && Q->ne[1] == 1 && K->type == GGML_TYPE_TURBO6_0 && V->type == GGML_TYPE_TURBO6_0);
        // turbo4/turbo4 and turbo3/turbo3 at head dims 128 and 256, turbo2/turbo2 at 128 only. turbo2 + head dim 256
        // intentionally has NO fused case (routes to VEC): at 2-bit KV the fused path's GQA-pack saving is tiny
        // while the dequant/no-pipeline overhead is unchanged, so it is neutral on high-BW GPUs and regresses
        // ~1-2.5% on bandwidth-limited ones (tester @everson: Gemma-12B / RTX 5060 Ti). VEC == baseline there.
        // turbo2 + hd128 keeps fused (a +6.6..+69% depth win on dense models).
        const bool turbo234_matched = K->type == V->type &&
            (((K->type == GGML_TYPE_TURBO4_0 || K->type == GGML_TYPE_TURBO3_0) && (Q->ne[0] == 128 || Q->ne[0] == 256)) ||
             (K->type == GGML_TYPE_TURBO2_0 && Q->ne[0] == 128));
        // The fused Turbo launcher reads K/V directly and does not implement indexed bias or kv_rows gathers.
        if (ggml_cuda_turbo_mma_fused() && dst->src[5] == nullptr && !ggml_flash_attn_ext_bias_is_indexed(dst)
                && (turbo56_matched || turbo234_matched)
                && Q->ne[1] <= 4 && V->ne[0] == Q->ne[0] && turing_mma_available(cc)) {
            if (turbo56_matched) {
                switch (Q->ne[0]) {
                    case 128: ggml_cuda_flash_attn_ext_mma_turbo56<128>(ctx, dst); return;
                    case 256: ggml_cuda_flash_attn_ext_mma_turbo56<256>(ctx, dst); return;
#if !defined(GGML_USE_HIP)
                    case 512: ggml_cuda_flash_attn_ext_mma_turbo56<512>(ctx, dst); return;
#endif // !defined(GGML_USE_HIP)
                    default:  GGML_ABORT("fatal error");
                }
            }
            if (Q->ne[0] == 128) {
                switch (K->type) {
                    case GGML_TYPE_TURBO4_0: ggml_cuda_flash_attn_ext_mma_turbo_switch_ncols2<128, 128, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0>(ctx, dst); return;
                    case GGML_TYPE_TURBO3_0: ggml_cuda_flash_attn_ext_mma_turbo_switch_ncols2<128, 128, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0>(ctx, dst); return;
                    case GGML_TYPE_TURBO2_0: ggml_cuda_flash_attn_ext_mma_turbo_switch_ncols2<128, 128, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0>(ctx, dst); return;
                    default: GGML_ABORT("fatal error");
                }
            }
            switch (K->type) {
                case GGML_TYPE_TURBO4_0: ggml_cuda_flash_attn_ext_mma_turbo_switch_ncols2<256, 256, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0>(ctx, dst); return;
                case GGML_TYPE_TURBO3_0: ggml_cuda_flash_attn_ext_mma_turbo_switch_ncols2<256, 256, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0>(ctx, dst); return;
                default: GGML_ABORT("fatal error"); // turbo2 + head dim 256 is not matched above
            }
        }
    }

    switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}
