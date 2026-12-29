// TurboQuant InnerQ calibration under CUDA graphs: one SET_ROWS graph is computed without a
// synchronize in between, so that the calibration target is crossed on a graph replay.
// Checked: the count of the finalized calibration and the published scale.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int     GROUP      = 128; // WHT group of turbo4, one InnerQ channel per column of a group
constexpr int64_t N_HEADS    = 8;
constexpr int64_t WIDTH      = GROUP*N_HEADS;
constexpr int64_t ROWS       = 1024;
constexpr int     PER_CALL   = int(ROWS*N_HEADS); // groups that one compute adds to the count
constexpr int     N_CALLS    = 10;
constexpr int     N_CALIB    = 6;                 // computes until the target is crossed
constexpr int     TARGET     = (N_CALIB - 1)*PER_CALL + 1;
constexpr float   STRENGTH   = 0.5f;              // default of TURBO_INNERQ_STRENGTH

int n_finalized     = 0;
int finalized_count = -1;
int n_captured      = 0;

void log_callback(ggml_log_level level, const char * text, void *) {
    const char * fin = std::strstr(text, "InnerQ finalized (");
    if (fin != nullptr) {
        n_finalized++;
        finalized_count = std::atoi(fin + std::strlen("InnerQ finalized ("));
    }
    if (std::strstr(text, "CUDA graph warmup complete") != nullptr) {
        n_captured++;
    }
    if (level != GGML_LOG_LEVEL_DEBUG) {
        std::fputs(text, stderr);
    }
}

typedef const float * (*innerq_scale_inv_fn)(void);

// scale_inv of turbo_innerq_finalize for the sums sq[] over count groups
std::vector<float> expected_scale_inv(const std::vector<double> & sq, const int count) {
    std::vector<float> rms(GROUP);
    float mean_rms = 0.0f;
    for (int j = 0; j < GROUP; j++) {
        rms[j] = std::sqrt(float(sq[j])/float(count));
        mean_rms += rms[j];
    }
    mean_rms /= float(GROUP);
    std::vector<float> scale_inv(GROUP);
    for (int j = 0; j < GROUP; j++) {
        const float ratio = rms[j] > 1e-10f ? mean_rms/rms[j] : 1.0f;
        float s = std::pow(ratio, STRENGTH);
        s = s < 0.5f ? 0.5f : s > 2.0f ? 2.0f : s;
        scale_inv[j] = 1.0f/s;
    }
    return scale_inv;
}

} // namespace

int main() {
    const std::string target = std::to_string(TARGET);
#ifdef _WIN32
    _putenv_s("TURBO_INNERQ", target.c_str());
    _putenv_s("TURBO_INNERQ_STRENGTH", "");
#else
    setenv("TURBO_INNERQ", target.c_str(), 1);
    unsetenv("TURBO_INNERQ_STRENGTH");
#endif

    // the first device of a backend that calibrates InnerQ (CUDA, HIP), found through the
    // registry: this also works with backends that are loaded at run time
    ggml_backend_load_all();
    ggml_backend_dev_t  dev           = nullptr;
    innerq_scale_inv_fn get_scale_inv = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && dev == nullptr; i++) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_dev_get(i));
        get_scale_inv = (innerq_scale_inv_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_turbo_innerq_scale_inv");
        if (get_scale_inv != nullptr) {
            dev = ggml_backend_dev_get(i);
        }
    }
    if (dev == nullptr) {
        std::printf("no CUDA or HIP device: skipped\n");
        return 77;
    }
    std::printf("device: %s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
    ggml_log_set(log_callback, nullptr);

    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    GGML_ASSERT(backend);

    constexpr size_t N_TENSORS = 16;
    const size_t context_bytes = ggml_tensor_overhead()*N_TENSORS + ggml_graph_overhead_custom(N_TENSORS, false);
    const ggml_init_params params{context_bytes, nullptr, true};
    ggml_context_ptr cache_ctx(ggml_init(params));
    ggml_context_ptr compute_ctx(ggml_init(params));
    GGML_ASSERT(cache_ctx && compute_ctx);

    // values *= gain in the graph: every compute stores other channel ratios, without a host
    // write in between, so the expected scale depends on which computes were counted
    ggml_tensor * cache   = ggml_new_tensor_2d(cache_ctx.get(), GGML_TYPE_TURBO4_0, WIDTH, ROWS);
    ggml_tensor * values  = ggml_new_tensor_2d(compute_ctx.get(), GGML_TYPE_F32, WIDTH, ROWS);
    ggml_tensor * gain    = ggml_new_tensor_1d(compute_ctx.get(), GGML_TYPE_F32, WIDTH);
    ggml_tensor * indices = ggml_new_tensor_1d(compute_ctx.get(), GGML_TYPE_I64, ROWS);
    ggml_tensor * scaled  = ggml_mul_inplace(compute_ctx.get(), values, gain);
    ggml_tensor * updated = ggml_set_rows(compute_ctx.get(), cache, scaled, indices);

    ggml_backend_buffer_ptr cache_buffer(ggml_backend_alloc_ctx_tensors(cache_ctx.get(), backend.get()));
    ggml_backend_buffer_ptr compute_buffer(ggml_backend_alloc_ctx_tensors(compute_ctx.get(), backend.get()));
    GGML_ASSERT(cache_buffer && compute_buffer);
    ggml_backend_buffer_clear(cache_buffer.get(), 0);

    std::vector<float>   v(WIDTH*ROWS);
    std::vector<float>   g(WIDTH);
    std::vector<int64_t> rows(ROWS);
    for (int64_t c = 0; c < WIDTH; c++) {
        g[c] = 1.0f + 0.04f*float((c*37) % GROUP)/float(GROUP);
    }
    for (int64_t r = 0; r < ROWS; r++) {
        rows[r] = r;
        for (int64_t c = 0; c < WIDTH; c++) {
            const float amp = 0.4f + 1.6f*float(c % GROUP)/float(GROUP - 1);
            v[r*WIDTH + c] = amp*std::sin(0.37f*float(r) + 0.11f*float(c) + 0.5f);
        }
    }
    ggml_backend_tensor_set(values, v.data(), 0, v.size()*sizeof(float));
    ggml_backend_tensor_set(gain, g.data(), 0, g.size()*sizeof(float));
    ggml_backend_tensor_set(indices, rows.data(), 0, rows.size()*sizeof(int64_t));

    ggml_cgraph * graph = ggml_new_graph_custom(compute_ctx.get(), N_TENSORS, false);
    ggml_build_forward_expand(graph, updated);
    if (!ggml_backend_supports_op(backend.get(), updated) || !ggml_backend_supports_op(backend.get(), scaled)) {
        std::printf("turbo4 SET_ROWS is not supported by this device: skipped\n");
        return 77;
    }

    // compute 1 runs directly, 2 captures the CUDA graph, 3.. replay it. No synchronize in
    // between: the calibration check has to wait for the launched work by itself.
    for (int i = 0; i < N_CALLS; i++) {
        GGML_ASSERT(ggml_backend_graph_compute_async(backend.get(), graph) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_synchronize(backend.get());

    // the sums of the first N_CALIB computes, the later ones run after the calibration
    std::vector<double> sq(GROUP, 0.0);
    for (int i = 0; i < N_CALIB; i++) {
        for (int64_t r = 0; r < ROWS; r++) {
            for (int64_t c = 0; c < WIDTH; c++) {
                float & x = v[r*WIDTH + c];
                x *= g[c];
                sq[c % GROUP] += double(x)*double(x);
            }
        }
    }
    const int                count_expected = N_CALIB*PER_CALL;
    const std::vector<float> scale_expected = expected_scale_inv(sq, count_expected);

    int failures = 0;
    auto check = [&](const bool ok, const char * what) {
        std::printf("%-58s %s\n", what, ok ? "OK" : "FAIL");
        failures += !ok;
    };

    std::printf("CUDA graph captures: %d, target %d, %d groups per compute\n", n_captured, TARGET, PER_CALL);
    check(n_finalized == 1, "calibration finalized once");
    std::printf("finalized count: %d, expected %d\n", finalized_count, count_expected);
    check(finalized_count == count_expected, "count is that of the computes before the target");

    const float * scale = get_scale_inv();
    check(scale != nullptr, "scale is published");
    if (scale != nullptr) {
        double max_rel = 0.0;
        float  lo = scale[0], hi = scale[0];
        for (int j = 0; j < GROUP; j++) {
            max_rel = std::fmax(max_rel, std::fabs(double(scale[j]) - double(scale_expected[j]))/double(scale_expected[j]));
            lo = std::fmin(lo, scale[j]);
            hi = std::fmax(hi, scale[j]);
        }
        std::printf("scale_inv %.4f .. %.4f, max relative difference to the expected scale %.2e\n", lo, hi, max_rel);
        check(max_rel <= 1e-4, "scale is that of complete sums");
        check(hi/lo > 1.5f, "scale is not flat");
    }

    if (failures > 0) {
        std::printf("%d checks failed\n", failures);
        return 1;
    }
    if (n_captured == 0) {
        std::printf("no CUDA graph was captured (GGML_CUDA_DISABLE_GRAPHS, or a build without graphs):\n"
                    "the checks above ran on the direct path only, reported as skipped\n");
        return 77;
    }
    return 0;
}
