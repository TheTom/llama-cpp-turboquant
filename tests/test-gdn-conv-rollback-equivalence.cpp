// Compare the fork's stored convolution windows with the release's [window | pending]
// layout. This is an arithmetic test. It does not execute the model or a GPU kernel.
// See llama_memory_recurrent::seq_rm, llm_graph_input_rs and build_conv_state_replay.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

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

    // An eligible ubatch has 2 to n_rs_seq + 1 tokens. Store the preceding
    // window and all pending tokens with channels contiguous within each column.
    int cases = 0;
    for (int64_t pending = 2; pending <= n_rs_seq + 1; ++pending) {
        const int64_t begin = n_tok - pending;
        std::vector<float> history(channels * (n_hist + pending));
        for (int64_t col = 0; col < n_hist + pending; ++col) {
            const auto & token = xs[begin - n_hist + col];
            std::copy(token.begin(), token.end(), history.begin() + col * channels);
        }

        for (int64_t removed = 0; removed < pending; ++removed) {
            const int64_t kept = pending - removed;
            std::vector<float> replay(channels * n_hist);
            for (int64_t col = 0; col < n_hist; ++col) {
                const int64_t rep_col = kept + col;
                for (int64_t c = 0; c < channels; ++c) {
                    replay[c * n_hist + col] = history[rep_col * channels + c];
                }
            }

            std::vector<float> truth = s0;
            for (int64_t t = 0; t < n_tok - removed; ++t) {
                conv_push(truth, xs[t], channels, d_conv);
            }
            // A constant stream would let an erroneous replay of the rejected suffix pass.
            if (removed > 0 && truth == groups[0]) {
                fprintf(stderr, "rollback fixture has indistinguishable windows\n");
                return 1;
            }
            if (groups[removed] != truth || replay != truth) {
                fprintf(stderr, "window mismatch for %lld pending and %lld removed\n",
                        (long long) pending, (long long) removed);
                return 1;
            }
            ++cases;
        }
    }
    printf("PASS: %d rollback windows matched exactly\n", cases);
    return 0;
}
