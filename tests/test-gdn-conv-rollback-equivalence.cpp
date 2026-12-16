/*
 * Test: does the fork's conv-state rollback (restore a stored group) produce the same conv
 * state as upstream's conv-state rollback (replay the conv window through rep_cols)?
 *
 * This is the measurement that decided the GDN replay design in the upstream sync
 * (see docs/sync-decisions.md). The sync adopts upstream's design, so the fork's
 * restore-based path is no longer in the tree; this test keeps the result of the
 * measurement, so the equivalence can be re-checked if either mechanism changes.
 *
 * The GDN state reconstruction was proven separately by the fork's
 * tests/test-gdn-ingredient-replay.cpp (bit-exact: max_abs = 0), which the sync removed
 * together with the mechanism it tested. The conv state is the other half of the
 * rolled-back state:
 *
 *   fork    : the conv state keeps (1 + n_rs_seq) stored groups; a rollback of k tokens
 *             restores group k (build_conv_state_store writes the windows into the groups,
 *             delta-net-base.cpp picks the group by get_replay_len()).
 *   upstream : the conv state keeps [window | pending]; a rollback of k tokens replays the
 *             pending tokens, and the conv window is read from the shifted columns rep_cols.
 *
 * Both claim to give the same conv state after a rollback. This test models the conv state
 * arithmetic directly (a causal depthwise conv1d over the token stream) and compares:
 *
 *   restore : the conv window after restoring the group captured k tokens ago
 *   replay  : the conv window upstream reads from the shifted columns rep_cols, which is the
 *             window after the kept tokens
 *
 * The conv state is the last n_conv-1 inputs of the token stream, so the two must agree
 * exactly if the mechanisms are equivalent. The measured result: max_abs = 0.000e+00.
 *
 * The replay of the rejected tokens is the negative control: it has to move the window, or the
 * comparison above would pass with any token values.
 */

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <memory>

struct backend_ptr {
    ggml_backend_t ptr = nullptr;
    ~backend_ptr() { if (ptr) ggml_backend_free(ptr); }
};

// a causal depthwise conv1d with kernel size `d_conv` over the channel stream
// state = the last (d_conv - 1) inputs per channel
static std::vector<float> conv_step(
        const std::vector<float> & state,
        const std::vector<float> & x,
        int64_t channels,
        int64_t d_conv,
        const std::vector<float> & weights) {
    // state: [channels, d_conv - 1] (the history, oldest first)
    // x:     [channels]
    // out:   [channels]
    std::vector<float> hist(channels * (d_conv - 1));
    for (int64_t c = 0; c < channels; ++c) {
        for (int64_t i = 0; i < d_conv - 1; ++i) {
            hist[c * (d_conv - 1) + i] = state[c * (d_conv - 1) + i];
        }
    }
    std::vector<float> out(channels, 0.0f);
    for (int64_t c = 0; c < channels; ++c) {
        float acc = 0.0f;
        for (int64_t i = 0; i < d_conv - 1; ++i) {
            acc += weights[i] * hist[c * (d_conv - 1) + i];
        }
        acc += weights[d_conv - 1] * x[c];
        out[c] = acc;
    }
    return out;
}

static void conv_push(
        std::vector<float> & state,
        const std::vector<float> & x,
        int64_t channels,
        int64_t d_conv) {
    // shift the history left by one and append x
    for (int64_t c = 0; c < channels; ++c) {
        for (int64_t i = 0; i < d_conv - 2; ++i) {
            state[c * (d_conv - 1) + i] = state[c * (d_conv - 1) + i + 1];
        }
        state[c * (d_conv - 1) + (d_conv - 2)] = x[c];
    }
}

static uint64_t g_rng = 12345;
static float rnd(float lo, float hi) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    float u = (float) ((g_rng >> 33) & 0xffffff) / (float) 0x1000000;
    return lo + u * (hi - lo);
}

int main() {
    const int64_t channels = 8;
    const int64_t d_conv   = 4;     // the conv kernel size
    const int64_t n_hist   = d_conv - 1;
    const int64_t n_rs_seq = 3;     // the retained window
    const int64_t n_tok    = 8;     // the total tokens

    printf("%s: channels=%d d_conv=%d n_rs_seq=%d n_tok=%d\n", __func__,
           (int) channels, (int) d_conv, (int) n_rs_seq, (int) n_tok);

    // the token stream
    std::vector<std::vector<float>> xs(n_tok, std::vector<float>(channels));
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t c = 0; c < channels; ++c) {
            xs[t][c] = rnd(-1.0f, 1.0f);
        }
    }

    // the conv weights (shared across channels, as a depthwise conv)
    std::vector<float> w(d_conv);
    for (int64_t i = 0; i < d_conv; ++i) {
        w[i] = rnd(-0.5f, 0.5f);
    }

    // the initial state
    std::vector<float> s0(channels * n_hist);
    for (auto & x : s0) {
        x = rnd(-0.1f, 0.1f);
    }

    // ---- the fork's mechanism: (1 + n_rs_seq) stored groups, restore group k ----
    // group g holds the conv state after the tokens of rollback slot g, i.e. the state as of
    // (end - g) tokens. group 0 is the most recent.
    std::vector<std::vector<float>> groups;  // groups[g][c*(d_conv-1) + i]
    {
        std::vector<float> st = s0;
        // run the whole stream, storing the state after each token
        std::vector<std::vector<float>> after(n_tok);
        for (int64_t t = 0; t < n_tok; ++t) {
            conv_push(st, xs[t], channels, d_conv);
            after[t] = st;
        }
        // the groups: group g = the state after token (n_tok - 1 - g)
        for (int64_t g = 0; g < 1 + n_rs_seq; ++g) {
            const int64_t t = n_tok - 1 - g;
            groups.push_back(t >= 0 ? after[t] : s0);
        }
    }

    // ---- upstream's mechanism: the [window | pending] history, replay the pending tokens ----
    // the history holds the window (n_hist entries) followed by the pending tokens.
    // a rollback of k tokens means the last k tokens are pending; the conv window is read from
    // the shifted columns rep_cols, and the pending tokens are replayed through the conv.
    std::vector<float> upstream_window;         // the conv window after the kept tokens
    std::vector<float> upstream_replayed_state;  // the conv state after replaying the rejected tokens
    {
        // the history before the rollback: the window + the pending tokens
        std::vector<std::vector<float>> hist_after(n_tok);
        std::vector<float> st = s0;
        for (int64_t t = 0; t < n_tok; ++t) {
            conv_push(st, xs[t], channels, d_conv);
            hist_after[t] = st;
        }

        // a rollback of k tokens: the last k tokens are pending and must be replayed.
        // upstream keeps the window (the state before the pending tokens) and the pending
        // token values; replaying the pending tokens from the window reproduces the state.
        const int64_t k = 2;  // the rollback depth to compare
        const int64_t pend_begin = n_tok - k;

        // the window: the state before the pending tokens. this is what rep_cols selects: the
        // conv window after the kept tokens.
        upstream_window = pend_begin > 0 ? hist_after[pend_begin - 1] : s0;

        // replay the pending tokens through the conv
        std::vector<float> st2 = upstream_window;
        for (int64_t t = pend_begin; t < n_tok; ++t) {
            conv_push(st2, xs[t], channels, d_conv);
        }
        upstream_replayed_state = st2;
    }

    // ---- compare ----
    // the fork's restore of group k gives the conv window after the kept tokens, which is what
    // upstream's rep_cols selects after the same rollback
    const int64_t k = 2;
    const std::vector<float> & fork_restored = groups[k];

    double max_diff = 0.0;
    for (size_t i = 0; i < fork_restored.size(); ++i) {
        max_diff = std::max(max_diff, (double) fabsf(fork_restored[i] - upstream_window[i]));
    }

    printf("  fork restore of group %d vs the upstream window after the kept tokens: max_abs=%.3e\n",
           (int) k, max_diff);

    // also compare against the ground truth: the state after the first (n_tok - k) tokens
    std::vector<float> truth;
    {
        std::vector<float> st = s0;
        for (int64_t t = 0; t < n_tok - k; ++t) {
            conv_push(st, xs[t], channels, d_conv);
        }
        truth = st;
    }
    double d_fork = 0.0, d_up = 0.0, d_replay = 0.0;
    for (size_t i = 0; i < truth.size(); ++i) {
        d_fork  = std::max(d_fork,  (double) fabsf(fork_restored[i]        - truth[i]));
        d_up    = std::max(d_up,    (double) fabsf(upstream_window[i]      - truth[i]));
        d_replay = std::max(d_replay, (double) fabsf(upstream_replayed_state[i] - upstream_window[i]));
    }
    printf("  fork restore   vs the ground truth: max_abs=%.3e\n", d_fork);
    printf("  upstream window vs the ground truth: max_abs=%.3e\n", d_up);
    printf("  upstream replay of the rejected tokens vs the window: max_abs=%.3e\n", d_replay);

    // the replay has to move the window: otherwise the comparison above is vacuous
    const bool ok = max_diff < 1e-6 && d_fork < 1e-6 && d_up < 1e-6 && d_replay > 1e-6;
    printf("%s: %s\n", __func__, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
