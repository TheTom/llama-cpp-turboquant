// A pending-token replay must reconstruct the same recurrent state as a full run.
// This carries forward the invariant from test-gdn-ingredient-replay.cpp after
// ggml_gated_delta_net_ext replaced the ingredient output with direct replay.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using floats = std::vector<float>;

static uint64_t rng_state = 0x1234567890abcdefULL;

static float random_float(float lo, float hi) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    const float u = float((rng_state >> 33) & 0xffffff) / float(0x1000000);
    return lo + u * (hi - lo);
}

static floats slice(const floats & src, int width, int first, int count) {
    return floats(src.begin() + first * width, src.begin() + (first + count) * width);
}

static float max_abs(const floats & lhs, const floats & rhs) {
    if (lhs.size() != rhs.size()) {
        return INFINITY;
    }
    float result = 0.0f;
    for (size_t i = 0; i < lhs.size(); ++i) {
        result = std::max(result, std::fabs(lhs[i] - rhs[i]));
    }
    return result;
}

static floats run_gdn(ggml_backend_t backend, int S, int H, int T,
        const floats & q, const floats & k, const floats & v, const floats & g, const floats & beta, const floats & state,
        const floats * pend_k = nullptr, const floats * pend_v = nullptr, const floats * pend_gb = nullptr,
        int n_pend = 0, int n_rep = 0, bool keep = false) {
    ggml_init_params params = { 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        return {};
    }

    ggml_tensor * tq     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, 1);
    ggml_tensor * tk     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, 1);
    ggml_tensor * tv     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, 1);
    ggml_tensor * tg     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, 1);
    ggml_tensor * tbeta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, 1);
    ggml_tensor * tstate = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, 1);
    ggml_tensor * tpk = nullptr, * tpv = nullptr, * tpgb = nullptr, * tnrep = nullptr;
    if (pend_k) {
        tpk   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, n_pend, 1);
        tpv   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, n_pend, 1);
        tpgb  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, 2 * n_pend, 1);
        tnrep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    }
    ggml_tensor * out = ggml_gated_delta_net_ext(ctx, tq, tk, tv, tg, tbeta, tstate, tpk, tpv, tpgb, tnrep, keep);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(backend));
    if (!buffer) {
        ggml_free(ctx);
        return {};
    }
    ggml_backend_tensor_set(tq,     q.data(),     0, q.size()     * sizeof(float));
    ggml_backend_tensor_set(tk,     k.data(),     0, k.size()     * sizeof(float));
    ggml_backend_tensor_set(tv,     v.data(),     0, v.size()     * sizeof(float));
    ggml_backend_tensor_set(tg,     g.data(),     0, g.size()     * sizeof(float));
    ggml_backend_tensor_set(tbeta,  beta.data(),  0, beta.size()  * sizeof(float));
    ggml_backend_tensor_set(tstate, state.data(), 0, state.size() * sizeof(float));
    if (tpk) {
        ggml_backend_tensor_set(tpk,   pend_k->data(),  0, pend_k->size()  * sizeof(float));
        ggml_backend_tensor_set(tpv,   pend_v->data(),  0, pend_v->size()  * sizeof(float));
        ggml_backend_tensor_set(tpgb,  pend_gb->data(), 0, pend_gb->size() * sizeof(float));
        ggml_backend_tensor_set(tnrep, &n_rep,          0, sizeof(n_rep));
    }

    floats result;
    if (ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS) {
        result.resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return result;
}

int main() {
    constexpr int S = 16, H = 4, N = 6, c = 2, r = 5;
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend) {
        fprintf(stderr, "FAIL: could not initialize the CPU backend\n");
        return 1;
    }

    floats q(S * H * N), k(S * H * N), v(S * H * N), g(H * N), beta(H * N), state(S * S * H);
    for (float & x : q)     x = random_float(-1.0f, 1.0f);
    for (float & x : k)     x = random_float(-0.25f, 0.25f);
    for (float & x : v)     x = random_float(-0.3f, 0.3f);
    for (float & x : g)     x = random_float(-0.1f, -0.001f);
    for (float & x : beta)  x = random_float(0.0f, 1.0f);
    for (float & x : state) x = random_float(-0.1f, 0.1f);

    const auto direct = [&](int count) {
        return run_gdn(backend, S, H, count, slice(q, S * H, 0, count), slice(k, S * H, 0, count),
                slice(v, S * H, 0, count), slice(g, H, 0, count), slice(beta, H, 0, count), state);
    };
    const floats out_c = direct(c);
    const floats out_r = direct(r);
    const floats out_N = direct(N);
    const size_t state_size = S * S * H;
    const auto state_after = [&](const floats & out, int count) {
        return out.size() == size_t(S * H * count) + state_size
            ? floats(out.begin() + S * H * count, out.end()) : floats();
    };
    const floats checkpoint = state_after(out_c, c);
    const floats state_r    = state_after(out_r, r);
    const floats state_N    = state_after(out_N, N);
    if (checkpoint.size() != state_size || state_r.size() != state_size || state_N.size() != state_size) {
        fprintf(stderr, "FAIL: direct gated-delta-net run did not return a state\n");
        ggml_backend_free(backend);
        return 1;
    }

    const int n_pend = r - c;
    const floats pk = slice(k, S * H, c, n_pend);
    const floats pv = slice(v, S * H, c, n_pend);
    floats pgb(2 * n_pend * H);
    std::copy_n(g.begin() + c * H, n_pend * H, pgb.begin());
    std::copy_n(beta.begin() + c * H, n_pend * H, pgb.begin() + n_pend * H);
    const floats q_new = slice(q, S * H, r, 1), k_new = slice(k, S * H, r, 1), v_new = slice(v, S * H, r, 1);
    const floats g_new = slice(g, H, r, 1), beta_new = slice(beta, H, r, 1);
    const auto replay = [&](int n_rep, bool keep) {
        return run_gdn(backend, S, H, 1, q_new, k_new, v_new, g_new, beta_new, checkpoint,
                &pk, &pv, &pgb, n_pend, n_rep, keep);
    };
    const floats out_keep = replay(n_pend, true);
    const floats out_final = replay(n_pend, false);
    const floats out_zero = replay(0, true);
    ggml_backend_free(backend);

    const float err_keep = max_abs(state_after(out_keep, 1), state_r);
    const float err_final = max_abs(state_after(out_final, 1), state_N);
    const float err_zero = max_abs(state_after(out_zero, 1), checkpoint);
    const float err_attn = out_final.size() == out_N.size() - S * H * (N - 1)
        ? max_abs(slice(out_final, S * H, 0, 1), slice(out_N, S * H, N - 1, 1)) : INFINITY;
    printf("GDN replay vs full run: keep=%.3e final=%.3e zero=%.3e attention=%.3e\n",
            err_keep, err_final, err_zero, err_attn);
    if (err_keep > 1e-5f || err_final > 1e-5f || err_zero > 1e-5f || err_attn > 1e-5f) {
        fprintf(stderr, "FAIL: pending-token replay changed the recurrent state or attention\n");
        return 1;
    }
    return 0;
}
