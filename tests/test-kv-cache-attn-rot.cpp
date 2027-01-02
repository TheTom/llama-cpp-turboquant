#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-arch.h"
#include "llama-cpp.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache.h"
#include "llama-model-saver.h"
#include "llama-model.h"
#include "testing.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32)
static void set_env_var(const char * name, const char * value) {
    _putenv_s(name, value ? value : "");
}
#else
static void set_env_var(const char * name, const char * value) {
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
}
#endif

struct scoped_rot_env {
    struct saved_var {
        const char * name;
        bool had_value = false;
        std::string value;
    };

    saved_var vars[4] = {
        { "LLAMA_ATTN_ROT_DISABLE",    false, "" },
        { "LLAMA_ATTN_ROT_K_OVERRIDE", false, "" },
        { "LLAMA_ATTN_ROT_V_OVERRIDE", false, "" },
        { "LLAMA_ATTN_ROT_K_NROT",     false, "" },
    };

    scoped_rot_env() {
        for (auto & v : vars) {
            const char * cur = std::getenv(v.name);
            if (cur) {
                v.had_value = true;
                v.value = cur;
            }
            set_env_var(v.name, nullptr);
        }
    }

    ~scoped_rot_env() {
        for (const auto & v : vars) {
            set_env_var(v.name, v.had_value ? v.value.c_str() : nullptr);
        }
    }
};

static std::unique_ptr<llama_model> make_dummy_model(uint32_t head_k, uint32_t head_v) {
    llama_model_params mparams = llama_model_default_params();
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, mparams));
    model->arch = LLM_ARCH_LLAMA;
    model->hparams.no_alloc = true;
    model->hparams.n_layer_all = 2;
    model->hparams.n_layer_nextn = 0;
    model->hparams.n_embd = head_k * 2;
    model->hparams.n_embd_head_k_full = head_k;
    model->hparams.n_embd_head_v_full = head_v;
    model->hparams.n_embd_head_k_swa = head_k;
    model->hparams.n_embd_head_v_swa = head_v;
    model->hparams.n_head_arr.fill(2);
    model->hparams.n_head_kv_arr.fill(2);
    model->hparams.swa_type = LLAMA_SWA_TYPE_NONE;
    model->hparams.n_swa = 0;
    model->hparams.n_rot_full = head_k;
    model->hparams.n_rot_swa = head_k;
    model->hparams.n_ctx_train = 128;
    return model;
}

static void check_k_rot_tensor(testing & t, const char * label, const llama_kv_cache & kv, int64_t expected_nrot) {
    ggml_init_params gparams = {
        /* .mem_size   = */ 4 * ggml_tensor_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context_ptr ctx { ggml_init(gparams) };
    ggml_tensor * k_rot = kv.build_input_k_rot(ctx.get());
    if (expected_nrot < 0) {
        t.assert_true(label, k_rot == nullptr);
    } else {
        t.assert_true(label, k_rot != nullptr && k_rot->ne[0] == expected_nrot && k_rot->ne[1] == expected_nrot);
    }
}

struct rot_env_case {
    const char * label;
    const char * env_disable;
    const char * env_k_override;
    const char * env_v_override;
    const char * env_k_nrot;
};

static const rot_env_case k_indexer_cases[] = {
    { "default",                           nullptr, nullptr, nullptr, nullptr },
    { "DISABLE=1",                         "1",     nullptr, nullptr, nullptr },
    { "K_OVERRIDE=1",                      nullptr, "1",     nullptr, nullptr },
    { "NROT=64",                           nullptr, nullptr, nullptr, "64"    },
    { "K_OVERRIDE=1+NROT=64",              nullptr, "1",     nullptr, "64"    },
    { "DISABLE=1+K_OV=1+V_OV=1+NROT=64",   "1",     "1",     "1",     "64"    },
};

static std::unique_ptr<llama_model> make_dummy_deepseek32_model(uint32_t indexer_head_size) {
    llama_model_params mparams = llama_model_default_params();
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_DEEPSEEK32, mparams));
    model->arch = LLM_ARCH_DEEPSEEK32;
    model->hparams.no_alloc = true;
    model->hparams.n_layer_all = 2;
    model->hparams.n_layer_nextn = 0;
    model->hparams.n_embd = 128;
    model->hparams.n_embd_head_k_full = 576;
    model->hparams.n_embd_head_v_full = 512;
    model->hparams.n_embd_head_k_swa = 576;
    model->hparams.n_embd_head_v_swa = 512;
    model->hparams.n_embd_head_k_mla_impl = 192;
    model->hparams.n_embd_head_v_mla_impl = 128;
    model->hparams.indexer_head_size = indexer_head_size;
    model->hparams.indexer_n_head = 1;
    model->hparams.indexer_top_k = 8;
    model->hparams.n_head_arr.fill(1);
    model->hparams.n_head_kv_arr.fill(1);
    model->hparams.swa_type = LLAMA_SWA_TYPE_NONE;
    model->hparams.n_swa = 0;
    model->hparams.n_rot_full = 64;
    model->hparams.n_rot_swa = 64;
    model->hparams.n_ctx_train = 128;
    return model;
}

static void fill_random_tensor(ggml_tensor * tensor, void * userdata) {
    size_t seed = *(const size_t *) userdata;
    seed ^= std::hash<std::string>{}(tensor->name);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dis(0.0f, 1.0e-2f);

    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(ne);
        for (int64_t i = 0; i < ne; ++i) {
            tmp[i] = dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(ne);
        for (int64_t i = 0; i < ne; ++i) {
            tmp[i] = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unexpected synthetic tensor type");
    }
}

static gguf_context_ptr make_synthetic_deepseek32_gguf(uint32_t indexer_head_size) {
    gguf_context_ptr ret(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_DEEPSEEK32, ret.get());
    const uint32_t n_ctx   = 128;
    const uint32_t n_vocab = 128;
    const uint32_t n_embd  = 128;
    const uint32_t n_head  = 1;
    const uint32_t n_ff    = 192;
    const uint32_t n_layer = 2;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,         llm_arch_name(LLM_ARCH_DEEPSEEK32));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                   n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,               n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,             n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,                  n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT,    uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,          n_ff);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,         n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,      n_head);
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,         uint32_t(576));
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,       uint32_t(512));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,         uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,     uint32_t(192));
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,   uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,        uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,       uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, indexer_head_size);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(8));
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,   n_ff);
    ms.add_kv(LLM_KV_EXPERT_COUNT,                 uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,            uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,          uint32_t(1));
    ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,           uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,           1.0f);
    ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,            uint32_t(1));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,              "no_vocab");
    return ret;
}

static bool silent_progress(float, void *) {
    return true;
}

int main() {
    testing t;

    t.test("q4_0/q4_0 default enables full-head K rotation only", [](testing & t) {
        const auto p = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                256, 256, 256, 256, false,
                nullptr, nullptr, nullptr, nullptr);

        t.assert_true("rot_k enabled by default for q4_0/q4_0", p.rot_k);
        t.assert_true("rot_v stays disabled by default", !p.rot_v);
        t.assert_equal(int32_t(0), p.k_nrot);
        t.assert_equal(int32_t(64),  llama_kv_cache_resolve_attn_rot_k_nrot(0, 64));
        t.assert_equal(int32_t(128), llama_kv_cache_resolve_attn_rot_k_nrot(0, 128));
        t.assert_equal(int32_t(256), llama_kv_cache_resolve_attn_rot_k_nrot(0, 256));
        t.assert_equal(int32_t(128), llama_kv_cache_resolve_attn_rot_k_nrot(0, 384));
        t.assert_equal(int32_t(512), llama_kv_cache_resolve_attn_rot_k_nrot(0, 512));
    });

    t.test("default vs explicit K override and NROT handling", [](testing & t) {
        // K_OVERRIDE=0 does not turn off the q4_0/q4_0 default.
        const auto ov0 = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                256, 256, 256, 256, false,
                nullptr, "0", nullptr, nullptr);
        t.assert_true("K_OVERRIDE=0 keeps default q4_0/q4_0 K rot on", ov0.rot_k);
        t.assert_equal(int32_t(0), ov0.k_nrot);

        // Explicit K_OVERRIDE=1 without NROT preserves the 64-wide default.
        const auto ov1 = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                256, 256, 256, 256, false,
                nullptr, "1", nullptr, nullptr);
        t.assert_true("K_OVERRIDE=1 enables K rot", ov1.rot_k);
        t.assert_equal(int32_t(64), ov1.k_nrot);
        t.assert_equal(int32_t(64), llama_kv_cache_resolve_attn_rot_k_nrot(ov1.k_nrot, 256));

        // Explicit K_OVERRIDE=1 with NROT=0 selects full-head rotation.
        const auto ov1_nrot0 = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                256, 256, 256, 256, false,
                nullptr, "1", nullptr, "0");
        t.assert_true("K_OVERRIDE=1 + NROT=0 enables K rot", ov1_nrot0.rot_k);
        t.assert_equal(int32_t(0), ov1_nrot0.k_nrot);

        // Explicit NROT=64 overrides the default q4_0/q4_0 width.
        const auto nrot64 = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                256, 256, 256, 256, false,
                nullptr, nullptr, nullptr, "64");
        t.assert_true("default q4_0/q4_0 + NROT=64 keeps K rot on", nrot64.rot_k);
        t.assert_equal(int32_t(64), nrot64.k_nrot);

        // Empty NROT env var is treated as unset.
        const auto nrot_empty = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                256, 256, 256, 256, false,
                nullptr, nullptr, nullptr, "");
        t.assert_true("empty NROT keeps q4_0/q4_0 K rot on", nrot_empty.rot_k);
        t.assert_equal(int32_t(0), nrot_empty.k_nrot);

        // V_OVERRIDE=1 works independently without changing K default width.
        const auto v_ov1 = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                256, 256, 256, 256, false,
                nullptr, nullptr, "1", nullptr);
        t.assert_true("V_OVERRIDE=1 keeps K rot on", v_ov1.rot_k);
        t.assert_true("V_OVERRIDE=1 enables V rot", v_ov1.rot_v);
        t.assert_equal(int32_t(0), v_ov1.k_nrot);
    });

    t.test("global disable suppresses optional rotation while preserving required indexer", [](testing & t) {
        const auto d_default = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                256, 256, 256, 256, false,
                "1", nullptr, nullptr, nullptr);
        t.assert_true("DISABLE=1 turns off q4_0/q4_0 default K rot", !d_default.rot_k && !d_default.rot_v);

        const auto d_override = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                256, 256, 256, 256, false,
                "1", "1", "1", "0");
        t.assert_true("DISABLE=1 blocks explicit K/V overrides", !d_override.rot_k && !d_override.rot_v);

        for (const auto & [tk, tv] : std::vector<std::pair<ggml_type, ggml_type>>{
                { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 },
                { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } }) {
            for (const auto & c : k_indexer_cases) {
                const auto p = llama_kv_cache_resolve_attn_rot_policy(
                        nullptr, tk, tv,
                        128, 128, 128, 128, true,
                        c.env_disable, c.env_k_override, c.env_v_override, c.env_k_nrot);
                const std::string prefix = std::string(ggml_type_name(tk)) + "/" + ggml_type_name(tv) + " indexer " + c.label;
                t.assert_true(prefix + " keeps rot_k=true, rot_v=false", p.rot_k && !p.rot_v);
                t.assert_equal(int32_t(0), p.k_nrot);
                t.assert_equal(int32_t(128), llama_kv_cache_resolve_attn_rot_k_nrot(p.k_nrot, 128));
            }
        }

        const auto d_zero = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                256, 256, 256, 256, false,
                "0", nullptr, nullptr, nullptr);
        t.assert_true("DISABLE=0 keeps q4_0/q4_0 default K rot on", d_zero.rot_k);
        t.assert_equal(int32_t(0), d_zero.k_nrot);
    });

    t.test("q4 default applies to stored V caches, not K-only caches", [](testing & t) {
        const auto k_only = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                128, 0, 128, 128, false,
                nullptr, nullptr, nullptr, nullptr);
        t.assert_true("K-only q4 cache stays default off", !k_only.rot_k && !k_only.rot_v);

        const auto varying_v = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                256, -1, 256, 256, false,
                nullptr, nullptr, nullptr, nullptr);
        t.assert_true("real V cache with mixed head widths keeps q4 default", varying_v.rot_k && !varying_v.rot_v);
        t.assert_equal(int32_t(0), varying_v.k_nrot);

        const auto forced = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                128, 0, 128, 128, false,
                nullptr, "1", nullptr, nullptr);
        t.assert_true("K-only explicit K override remains available", forced.rot_k && !forced.rot_v);
        t.assert_equal(int32_t(64), forced.k_nrot);

        const auto required = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                128, 0, 128, 128, true,
                "1", nullptr, nullptr, nullptr);
        t.assert_true("required K-only indexer survives DISABLE", required.rot_k && !required.rot_v);
        t.assert_equal(int32_t(0), required.k_nrot);

        const llama_kv_cache_attn_rot_policy parent_on = { true, false, 0 };
        const auto shared = llama_kv_cache_resolve_attn_rot_policy(
                &parent_on, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                128, 0, 128, 128, false,
                "1", nullptr, nullptr, nullptr);
        t.assert_true("shared K-only cache inherits parent policy", shared.rot_k && !shared.rot_v);
        t.assert_equal(int32_t(0), shared.k_nrot);
    });

    t.test("non-q4_0, mixed pairs, and head-size guards stay off by default", [](testing & t) {
        const std::pair<ggml_type, ggml_type> default_off_pairs[] = {
            { GGML_TYPE_Q8_0,   GGML_TYPE_Q8_0   },
            { GGML_TYPE_Q4_1,   GGML_TYPE_Q4_1   },
            { GGML_TYPE_Q5_0,   GGML_TYPE_Q5_0   },
            { GGML_TYPE_Q5_1,   GGML_TYPE_Q5_1   },
            { GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL },
            { GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0 },
            { GGML_TYPE_Q4_0,   GGML_TYPE_TURBO4_0 },
            { GGML_TYPE_Q4_0,   GGML_TYPE_F16    },
            { GGML_TYPE_F16,    GGML_TYPE_Q4_0   },
            { GGML_TYPE_F16,    GGML_TYPE_F16    },
        };
        for (const auto & [tk, tv] : default_off_pairs) {
            const auto p = llama_kv_cache_resolve_attn_rot_policy(
                    nullptr, tk, tv,
                    256, 256, 256, 256, false,
                    nullptr, nullptr, nullptr, nullptr);
            t.assert_true(
                    std::string(ggml_type_name(tk)) + "/" + ggml_type_name(tv) + " stays default off",
                    !p.rot_k && !p.rot_v);
        }

        // Explicit K_OVERRIDE=1 on q8_0/q8_0 keeps nrot=64 default.
        const auto q8_ov = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                256, 256, 256, 256, false,
                nullptr, "1", nullptr, nullptr);
        t.assert_true("q8_0/q8_0 K_OVERRIDE=1 enables K rot", q8_ov.rot_k && !q8_ov.rot_v);
        t.assert_equal(int32_t(64), q8_ov.k_nrot);

        // DeepSeek indexer stays on with full-head width (nrot=0).
        const auto ds_idx = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                128, 128, 128, 128, true,
                nullptr, nullptr, nullptr, nullptr);
        t.assert_true("DeepSeek indexer K rot stays on", ds_idx.rot_k && !ds_idx.rot_v);
        t.assert_equal(int32_t(0), ds_idx.k_nrot);

        // Head-size guards preserved for q4_0/q4_0.
        const auto head96 = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                96, 96, 96, 96, false,
                nullptr, nullptr, nullptr, nullptr);
        t.assert_true("head_dim=96 stays off", !head96.rot_k && !head96.rot_v);

        const auto hetero = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                -1, 256, 256, 256, false,
                nullptr, nullptr, nullptr, nullptr);
        t.assert_true("heterogeneous head_dim (-1) stays off", !hetero.rot_k && !hetero.rot_v);

        const auto empty_k = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                0, 256, 256, 256, false,
                nullptr, nullptr, nullptr, nullptr);
        t.assert_true("n_embd_head_k_all=0 stays off", !empty_k.rot_k && !empty_k.rot_v);
    });

    t.test("policy resolver inherits parent policy for shared MTP caches", [](testing & t) {
        const llama_kv_cache_attn_rot_policy parent_on = { true, false, 0 };
        const auto child_from_on = llama_kv_cache_resolve_attn_rot_policy(
                &parent_on, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                256, 256, 256, 256, false,
                "1", "1", "1", "64");
        t.assert_true("child inherits rot_k=true, rot_v=false", child_from_on.rot_k && !child_from_on.rot_v);
        t.assert_equal(int32_t(0), child_from_on.k_nrot);

        const llama_kv_cache_attn_rot_policy parent_off = { false, false, 64 };
        const auto child_from_off = llama_kv_cache_resolve_attn_rot_policy(
                &parent_off, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                256, 256, 256, 256, false,
                nullptr, "1", "1", "0");
        t.assert_true("child inherits rot_k=false, rot_v=false", !child_from_off.rot_k && !child_from_off.rot_v);
        t.assert_equal(int32_t(64), child_from_off.k_nrot);
    });

    t.test("llama_kv_cache constructor wiring and MTP shared cache inheritance", [](testing & t) {
        std::unique_ptr<llama_model> model_ptr = make_dummy_model(256, 256);
        const llama_model & model = *model_ptr;
        auto share_layer0 = [](int32_t) -> int32_t { return 0; };

        // 1. Default q4_0/q4_0 parent -> full 256x256 K rotation.
        {
            scoped_rot_env env;
            llama_kv_cache parent(
                    model, model.hparams, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                    /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                    /*kv_size=*/64, /*n_seq_max=*/1, /*n_pad=*/1,
                    /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, /*mem_other=*/nullptr,
                    nullptr, nullptr, nullptr);
            check_k_rot_tensor(t, "default q4_0/q4_0 builds 256x256 k_rot", parent, 256);

            // Child under conflicting env vars & types must inherit parent's policy and width.
            set_env_var("LLAMA_ATTN_ROT_DISABLE", "1");
            set_env_var("LLAMA_ATTN_ROT_K_NROT", "64");
            llama_kv_cache child(
                    model, model.hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                    /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                    /*kv_size=*/64, /*n_seq_max=*/1, /*n_pad=*/1,
                    /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, /*mem_other=*/&parent,
                    nullptr, nullptr, share_layer0);
            check_k_rot_tensor(t, "shared MTP child inherits 256x256 k_rot", child, 256);
        }

        // 2. K_OVERRIDE=0 keeps default q4_0/q4_0 on at 256x256.
        {
            scoped_rot_env env;
            set_env_var("LLAMA_ATTN_ROT_K_OVERRIDE", "0");
            llama_kv_cache kv(
                    model, model.hparams, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                    /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                    /*kv_size=*/64, /*n_seq_max=*/1, /*n_pad=*/1,
                    /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, /*mem_other=*/nullptr,
                    nullptr, nullptr, nullptr);
            check_k_rot_tensor(t, "K_OVERRIDE=0 keeps 256x256 k_rot on", kv, 256);
        }

        // 3. Explicit K_OVERRIDE=1 (NROT unset) uses 64x64, and child inherits 64x64.
        {
            scoped_rot_env env;
            set_env_var("LLAMA_ATTN_ROT_K_OVERRIDE", "1");
            llama_kv_cache parent(
                    model, model.hparams, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                    /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                    /*kv_size=*/64, /*n_seq_max=*/1, /*n_pad=*/1,
                    /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, /*mem_other=*/nullptr,
                    nullptr, nullptr, nullptr);
            check_k_rot_tensor(t, "explicit K_OVERRIDE=1 builds 64x64 k_rot", parent, 64);

            set_env_var("LLAMA_ATTN_ROT_K_OVERRIDE", nullptr);
            set_env_var("LLAMA_ATTN_ROT_K_NROT", "0");
            llama_kv_cache child(
                    model, model.hparams, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                    /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                    /*kv_size=*/64, /*n_seq_max=*/1, /*n_pad=*/1,
                    /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, /*mem_other=*/&parent,
                    nullptr, nullptr, share_layer0);
            check_k_rot_tensor(t, "shared MTP child inherits 64x64 k_rot", child, 64);
        }

        // 4. Global disable turns K rotation off cleanly, and child inherits off.
        {
            scoped_rot_env env;
            set_env_var("LLAMA_ATTN_ROT_DISABLE", "1");
            llama_kv_cache parent(
                    model, model.hparams, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                    /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                    /*kv_size=*/64, /*n_seq_max=*/1, /*n_pad=*/1,
                    /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, /*mem_other=*/nullptr,
                    nullptr, nullptr, nullptr);
            check_k_rot_tensor(t, "DISABLE=1 disables q4_0/q4_0 k_rot", parent, -1);

            set_env_var("LLAMA_ATTN_ROT_DISABLE", nullptr);
            set_env_var("LLAMA_ATTN_ROT_K_OVERRIDE", "1");
            llama_kv_cache child(
                    model, model.hparams, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                    /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                    /*kv_size=*/64, /*n_seq_max=*/1, /*n_pad=*/1,
                    /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, /*mem_other=*/&parent,
                    nullptr, nullptr, share_layer0);
            check_k_rot_tensor(t, "shared MTP child inherits disabled k_rot", child, -1);
        }

        // 5. Mixed q4_0/turbo4 and q8_0/q8_0 remain default off.
        {
            scoped_rot_env env;
            llama_kv_cache mixed(
                    model, model.hparams, GGML_TYPE_Q4_0, GGML_TYPE_TURBO4_0,
                    /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                    /*kv_size=*/64, /*n_seq_max=*/1, /*n_pad=*/1,
                    /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, /*mem_other=*/nullptr,
                    nullptr, nullptr, nullptr);
            check_k_rot_tensor(t, "mixed q4_0/turbo4 stays off by default", mixed, -1);

            llama_kv_cache q8(
                    model, model.hparams, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                    /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                    /*kv_size=*/64, /*n_seq_max=*/1, /*n_pad=*/1,
                    /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, /*mem_other=*/nullptr,
                    nullptr, nullptr, nullptr);
            check_k_rot_tensor(t, "q8_0/q8_0 stays off by default", q8, -1);
        }

        // 6. Non-indexer NROT=64 builds 64x64 k_rot.
        {
            scoped_rot_env env;
            set_env_var("LLAMA_ATTN_ROT_K_NROT", "64");
            llama_kv_cache kv(
                    model, model.hparams, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                    /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                    /*kv_size=*/64, /*n_seq_max=*/1, /*n_pad=*/1,
                    /*n_swa=*/0, LLAMA_SWA_TYPE_NONE, /*mem_other=*/nullptr,
                    nullptr, nullptr, nullptr);
            check_k_rot_tensor(t, "non-indexer q4_0/q4_0 + NROT=64 builds 64x64 k_rot", kv, 64);
        }
    });

    t.test("DeepSeek32 DSA indexer retains full-head 128x128 k_rot across q4_0/q8_0 modes", [](testing & t) {
        std::unique_ptr<llama_model> model_ptr = make_dummy_deepseek32_model(128);
        const llama_model & model = *model_ptr;

        for (const auto & [tk, tv] : std::vector<std::pair<ggml_type, ggml_type>>{
                { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 },
                { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } }) {
            for (const auto & c : k_indexer_cases) {
                scoped_rot_env env;
                set_env_var("LLAMA_ATTN_ROT_DISABLE",    c.env_disable);
                set_env_var("LLAMA_ATTN_ROT_K_OVERRIDE", c.env_k_override);
                set_env_var("LLAMA_ATTN_ROT_V_OVERRIDE", c.env_v_override);
                set_env_var("LLAMA_ATTN_ROT_K_NROT",     c.env_k_nrot);

                llama_kv_cache_dsa dsa(
                        model, tk, tv,
                        /*v_trans=*/false, /*offload=*/false, /*unified=*/true,
                        /*kv_size=*/64, /*n_seq_max=*/1, /*n_pad=*/1,
                        /*n_swa=*/0, LLAMA_SWA_TYPE_NONE,
                        nullptr, nullptr, nullptr);

                const std::string prefix = std::string(ggml_type_name(tk)) + "/" + ggml_type_name(tv) + " " + c.label;
                check_k_rot_tensor(t, (prefix + " lid k_rot is 128x128").c_str(), *dsa.get_lid(), 128);

                const bool disable_on = c.env_disable != nullptr && std::atoi(c.env_disable) != 0;
                const bool k_ov_on    = c.env_k_override != nullptr && std::atoi(c.env_k_override) != 0;
                const int64_t expected_mla =
                    (!disable_on && k_ov_on) ? 64 : -1;
                check_k_rot_tensor(t, (prefix + " mla k_rot matches non-indexer policy").c_str(), *dsa.get_mla(), expected_mla);
            }
        }
    });

    t.test("synthetic DeepSeek32 reserve and forward pass across q4_0/q8_0 modes", [](testing & t) {
        gguf_context_ptr gguf_ctx = make_synthetic_deepseek32_gguf(128);
        std::vector<ggml_backend_dev_t> cpu_only = { nullptr };
        llama_model_params mparams = llama_model_default_params();
        mparams.progress_callback = silent_progress;
        mparams.devices = cpu_only.data();
        mparams.n_gpu_layers = 0;
        size_t seed = 42;
        llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), fill_random_tensor, &seed, mparams));
        t.assert_true("synthetic deepseek32 model initialized", model != nullptr);
        if (!model) {
            return;
        }

        const std::vector<llama_token> tokens = { 1, 2, 3, 4 };
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        for (const auto & [tk, tv] : std::vector<std::pair<ggml_type, ggml_type>>{
                { GGML_TYPE_Q4_0, GGML_TYPE_Q4_0 },
                { GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 } }) {
            for (const auto & c : k_indexer_cases) {
                scoped_rot_env env;
                set_env_var("LLAMA_ATTN_ROT_DISABLE",    c.env_disable);
                set_env_var("LLAMA_ATTN_ROT_K_OVERRIDE", c.env_k_override);
                set_env_var("LLAMA_ATTN_ROT_V_OVERRIDE", c.env_v_override);
                set_env_var("LLAMA_ATTN_ROT_K_NROT",     c.env_k_nrot);

                llama_context_params cparams = llama_context_default_params();
                cparams.n_ctx = 64;
                cparams.n_batch = 16;
                cparams.n_ubatch = 16;
                cparams.n_threads = 4;
                cparams.n_threads_batch = 4;
                cparams.type_k = tk;
                cparams.type_v = tv;
                cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

                const std::string prefix = std::string(ggml_type_name(tk)) + "/" + ggml_type_name(tv) + " " + c.label;
                llama_context_ptr lctx(llama_init_from_model(model.get(), cparams));
                t.assert_true(prefix + " graph reserve succeeded", lctx != nullptr);
                if (!lctx) {
                    continue;
                }

                llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
                for (uint32_t pos = 0; pos < tokens.size(); ++pos) {
                    common_batch_add(batch, tokens[pos], (llama_pos) pos, { 0 }, pos + 1 == tokens.size());
                }
                const int rc = llama_decode(lctx.get(), batch);
                t.assert_equal(0, rc);

                bool all_finite = true;
                if (rc == 0) {
                    const float * logits = llama_get_logits_ith(lctx.get(), (int32_t) tokens.size() - 1);
                    for (uint32_t j = 0; j < n_vocab; ++j) {
                        if (!std::isfinite(logits[j])) {
                            all_finite = false;
                            break;
                        }
                    }
                } else {
                    all_finite = false;
                }
                t.assert_true(prefix + " logits finite", all_finite);
                llama_batch_free(batch);
            }
        }
    });

    return t.summary();
}
