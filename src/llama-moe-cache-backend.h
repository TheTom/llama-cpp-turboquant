#pragma once

// The fork's backend-layer MoE expert cache.
//
// The experts of the host-resident MoE layers stay in host memory. The cache keeps the
// hot ones in a device pool and the CPU backend dispatches the cache hits to the GPU,
// see docs/backend/MOE-CACHE.md.
//
// This is the fork's alternative to upstream's llama-layer cache in llama-moe-cache.h.
// The two are mutually exclusive: upstream's cache copies the experts into a device
// buffer, this one keeps them in host memory.
//
// The file is separate from llama-context.cpp so that the upstream changes to that
// file do not touch the fork's cache.

#include "ggml-backend.h"

#include "llama.h"

#include <cstddef>
#include <vector>

struct llama_model;

// resolve the mode of the backend-layer MoE cache:
// GGML_MOE_CACHE_MODE_OFF when the cache is not eligible for the model
int llama_moe_cache_backend_mode(const llama_model & model,
                                 llama_moe_cache_mode  mode,
                                 size_t                budget_mib,
                                 const std::vector<ggml_backend_t> & backends);

// the name of a backend-layer MoE cache mode, for the log line
const char * llama_moe_cache_backend_mode_name(llama_moe_cache_mode mode);
