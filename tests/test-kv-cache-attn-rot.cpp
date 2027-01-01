#include "ggml.h"
#include "llama-kv-cache.h"
#include "llama-model.h"
#include "testing.h"

#include <cstdlib>
#include <memory>
#include <string>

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

    t.test("global disable turns off default, overrides, and indexer", [](testing & t) {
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

        const auto d_indexer = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                128, 128, 128, 128, true,
                "1", nullptr, nullptr, nullptr);
        t.assert_true("DISABLE=1 blocks DeepSeek indexer K rot", !d_indexer.rot_k && !d_indexer.rot_v);

        const auto d_zero = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0,
                256, 256, 256, 256, false,
                "0", nullptr, nullptr, nullptr);
        t.assert_true("DISABLE=0 keeps q4_0/q4_0 default K rot on", d_zero.rot_k);
        t.assert_equal(int32_t(0), d_zero.k_nrot);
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

        // DeepSeek indexer stays on with nrot=64 default.
        const auto ds_idx = llama_kv_cache_resolve_attn_rot_policy(
                nullptr, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0,
                128, 128, 128, 128, true,
                nullptr, nullptr, nullptr, nullptr);
        t.assert_true("DeepSeek indexer K rot stays on", ds_idx.rot_k && !ds_idx.rot_v);
        t.assert_equal(int32_t(64), ds_idx.k_nrot);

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
    });

    return t.summary();
}
