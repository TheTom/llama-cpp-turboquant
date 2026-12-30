# Instructions for llama.cpp (TurboQuant fork)

## Project Overview

This repo is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) (upstream) that adds the TurboQuant feature set on top of an upstream base. Upstream work is normally cherry-picked where it adds benefit (new model shapes, bug fixes, features that interact with the turbo paths); the tree is NOT required to contain all of upstream master. History has one wholesale sync, `a34005435` (upstream `15586e2d7`, 2026-08-10, PR #287), so do not claim bulk syncs never happened, and do not assume a commit that exists upstream also exists here (check git log).

### What TurboQuant adds

TurboQuant compresses the KV cache far beyond the standard `q8_0` by applying a fixed 128x128 orthonormal Walsh-Hadamard rotation (`GGML_OP_TURBO_WHT`) to cache vectors before quantization, which Gaussianizes the distribution, and inverse-rotating after dequantization. Head dims that are not multiples of 128 are zero-padded. MLA models (DeepSeek) have no separate V cache, so V rotation/padding is skipped for them, and K/V cache types must be identical.

The eleven fork-only GGML types (registered in `ggml/include/ggml.h`):

The type IDs are the upstream ones where upstream has a type: the persisted
upstream IDs keep their values and only the runtime-only fork types move. So
`F8_E4M3=43`, `TURBO2_0=44`, `TQ3_1S=45`, `TQ4_1S=46`, `TURBO3_0=47`,
`Q8_CR=48`, `Q5_CR=49`, `Q6_CR=50`, `TURBO4_0=51`, `TURBO5_0=52`,
`TQ3_4S=53`, `TURBO6_0=54`.

| Type   | Enum                       | Purpose                             | Size         | Backends            |
|--------|----------------------------|-------------------------------------|--------------|---------------------|
| turbo2 | `GGML_TYPE_TURBO2_0` (44)  | KV cache only                       | 2.125 bits   | CPU, CUDA/HIP, Metal, Vulkan, SYCL |
| turbo3 | `GGML_TYPE_TURBO3_0` (47)  | KV cache only                       | 3.125 bits   | CPU, CUDA/HIP, Metal, Vulkan, SYCL |
| turbo4 | `GGML_TYPE_TURBO4_0` (51)  | KV cache only                       | 4.125 bits   | CPU, CUDA/HIP, Metal, Vulkan, SYCL |
| turbo5 | `GGML_TYPE_TURBO5_0` (52)  | KV cache only                       | 5.125 bits   | CPU, CUDA/HIP       |
| turbo6 | `GGML_TYPE_TURBO6_0` (54)  | KV cache only                       | 6.125 bits   | CPU, CUDA/HIP       |
| TQ3_1S | `GGML_TYPE_TQ3_1S` (45)    | model weights, WHT-rotated Lloyd-Max| 4.00 bits, block 32 | CPU, CUDA/HIP, Metal, Vulkan |
| TQ4_1S | `GGML_TYPE_TQ4_1S` (46)    | model weights, WHT-rotated Lloyd-Max| 5.00 bits, block 32 | CPU, CUDA/HIP, Metal, Vulkan |
| TQ3_4S | `GGML_TYPE_TQ3_4S` (53)   | model weights, TQ3_1S with 6-bit super-block scales | 3.50 bits, block 128 | CPU, CUDA/HIP |
| Q8_CR  | `GGML_TYPE_Q8_CR` (48)     | model weights, ConvRot              | 8.5 bits, group 256 | CPU, CUDA/HIP, Metal |
| Q5_CR  | `GGML_TYPE_Q5_CR` (49)     | model weights, ConvRot              | 5.5 bits, group 256 | CPU, CUDA/HIP, Metal |
| Q6_CR  | `GGML_TYPE_Q6_CR` (50)     | model weights, ConvRot              | 6.5625 bits, group 256 | CPU, CUDA/HIP, Metal |

The turbo blocks hold 128 values each (34, 50, 66, 82, 98 bytes for turbo2 to turbo6); the `static_assert`s in `ggml/src/ggml-common.h` are the authority, not the struct comments. ggml-sycl has no TQ weight kernels, and its generic dequantize path leaves TQ weights in the WHT-rotated domain, so TQ models are unsupported there. Vulkan and SYCL reject the `*_CR` types in `supports_op`.

Turbo cache types are runtime-only, never stored in GGUF. TQ3_1S/TQ4_1S/TQ3_4S and Q8_CR/Q5_CR/Q6_CR are `llama-quantize` targets. TQ3_4S has CPU and CUDA/HIP kernels only; other backends leave it to the CPU.

### Key files

- `ggml/src/ggml-turbo-quant.c` - the codec (keep byte-identical to fork tip)
- `ggml/include/ggml.h` - type enum 43-53, `GGML_OP_TURBO_WHT`
- `src/llama-kv-cache.cpp` - cache wiring, `get_k_idx`, layer-adaptive precision
- `src/llama-graph.cpp` - inverse-WHT post-processing (FA and non-FA paths)
- `ggml/src/ggml-cuda/mmvq-tq.cu` - native TQ dp4a kernels (only reached with `GGML_TQ_NATIVE=1`; by default `TQ4_1S` is converted to `q8_0` at load in `ggml-cuda.cu`)
- `ggml/src/ggml-vulkan/` - turbo FA, SET_ROWS, dequant shaders
- `ggml/src/ggml-metal/kernels/turbo.metal` - TurboFlash and TurboQuant WHT kernels
- `ggml/src/ggml-metal/kernels/fa_turbo.metal` - turbo flash attention kernels
- `ggml/src/ggml-metal/kernels/tq.h` - TQ3_1S / TQ4_1S dequantize helpers
- `ggml/src/ggml-metal/kernels/moe_cache.metal` - MoE expert cache matvec kernels
- `docs/KV-cache-quantization.md` - usage doc (read before touching cache types; source of truth for the environment knobs)

### Usage

```bash
llama-cli -m model.gguf -c 8192 -ngl 99 --cache-type-k q8_0 --cache-type-v turbo3
```

Any combination of `f32`/`f16`/`bf16`/`q8_0`/`q4_0`/`q4_1`/`iq4_nl`/`q5_0`/`q5_1`/`turbo2`/`turbo3`/`turbo4`/`turbo5`/`turbo6` for K and V is accepted by the flag parser; which pairs have kernels is backend-dependent (see `docs/KV-cache-quantization.md`). `turbo5`/`turbo6` run on CPU and CUDA/HIP only. Turbo cache types require flash attention; it is auto-enabled with a warning before upstream's quantized-V check runs, so a turbo V cache never trips that error (it applies to the other quantized V types). On Metal, flash attention asserts unless the mixed K/V pair is turbo+turbo, turbo+q8_0 or q8_0+turbo (turbo2/3/4 only). The same flags work in `llama-server`, `llama-bench`, `llama-perplexity`.

### Environment knobs

`docs/KV-cache-quantization.md` is the source of truth for variable names, defaults and semantics; the table below is the agent-facing summary. If the two ever disagree, the code wins and both need fixing in the same PR. Do not document a knob only in a PR description.

| Variable                    | Default | Effect |
|-----------------------------|---------|--------|
| `TURBO_LAYER_ADAPTIVE`      | auto    | Layer-adaptive KV precision, see below |
| `TURBO_AUTO_ASYMMETRIC`     | `1`     | Auto-select asymmetric K/V types for large-GQA models (`0` disables) |
| `TURBO_SPARSE_V`            | `1`     | Sparse-V dequant skip in flash attention, Metal and `turbo3` V only (`0` disables) |
| `TURBO_INNERQ`              | unset   | CUDA/HIP, turbo KV: calibrate a scale per channel on the first `N` K/V vectors, then store K and V scaled to lower the quantization error. Each KV cache starts to use the scale the next time it is empty, so cells with and without it never mix. Unset or `0`: off. `TURBO_INNERQ_STRENGTH` (default `0.5`, range 0 to 1) sets how strong the scale is |
| `GGML_TQ_NATIVE`            | unset   | CUDA: `1` keeps `TQ4_1S` weights native and uses the fused TQ kernels instead of converting them to `q8_0` at load; decode about 30% faster and weight VRAM about 1.7x smaller, prefill about 2x slower |
| `GGML_TQ_MMQ`               | unset   | CUDA: native int8 MMQ prefill for TQ3_1S/TQ4_1S/TQ3_4S instead of the dequant-to-f16 + cuBLAS fallback. AMD only: the TQ MMQ config exists for CDNA/RDNA2/RDNA3/RDNA4 for TQ3_1S and TQ4_1S, and for CDNA/RDNA2/RDNA3 for TQ3_4S. On by default for all three; `0` turns it off. TQ4_1S also needs `GGML_TQ_NATIVE=1`, because otherwise the weights are converted to q8_0 at load and this path is not reached; TQ3_1S and TQ3_4S are never converted, so they need only this knob |
| `GGML_CUDA_FUSE_CHAIN`      | unset   | CUDA: `0` disables elementwise chain fusion, so ADD/MUL/DIV/SCALE/CLAMP/SQR and the SILU/SIGMOID/SOFTPLUS/GELU/RELU/NEG unaries run as separate kernels |
| `GGML_CUDA_Q8CACHE`         | unset   | CUDA: `0` disables the per-graph shared `q8_1` activation cache in `mmvq`, so a repeated activation is quantized again per use |
| `GGML_CUDA_NO_MIXED_ARCH_WORKAROUND` | unset | HIP: a non-zero value turns off the mixed-arch float GEMM routing, so on a multi-GPU box whose devices differ in architecture (for example gfx1201 + gfx1200) float GEMMs go back to rocBLAS instead of ggml's own mmf/mmvf kernels. For testing a ROCm that has ROCm/rocm-libraries#4781. No effect on CUDA builds or when all devices share one architecture |
| `GGML_TQ_DP4A`              | unset   | CUDA: TQ decode kernel override for measurements: unset = per architecture (dp4a on NVIDIA, CDNA, RDNA2, RDNA3.0), `1`/`0` force dp4a/scalar. TQ3_1S ignores it on non-HIP builds |
| `GGML_TURBO_MMA_FUSED`      | on      | CUDA: fused MMA flash-attention decode for turbo KV caches at 1-4 tokens per step (Turing and newer). `0` = generic dispatch: VEC for 1-token steps at head dim 128/256 (up to 2 tokens on Ada and newer), otherwise f16 conversion plus MMA-f16 |
| `LLAMA_ATTN_ROT_K_OVERRIDE` / `LLAMA_ATTN_ROT_V_OVERRIDE` | off | Optional upstream attention rotation for K / V (TurboQuant manages its own rotation); needs a quantized type and a head dim that is a multiple of 64 |
| `LLAMA_ATTN_ROT_K_NROT`     | `64`    | Rotation tile size for the optional upstream K path (`0` = upstream's largest power-of-two divisor of the head dim). Lightning indexers always use the full indexer-head width |
| `LLAMA_ATTN_ROT_DISABLE`    | `0`     | Disable optional K/V rotation (`1` disables). Mandatory lightning indexer rotation remains enabled |

`TURBO_LAYER_ADAPTIVE` is not simply `0`. With the variable unset, Boundary V (mode 7) turns on automatically when the V cache type is `turbo2` and the model has 8 or more layers: the first two and last two V layers become `q8_0` and every other V layer becomes `turbo2`. `TURBO_LAYER_ADAPTIVE=0` opts out. Setting the variable explicitly selects the mode, and modes 5, 6 and 7 assign the V type per layer regardless of `-ctv`: mode 7 on a `-ctv turbo3` or `-ctv turbo4` run downgrades the non-edge V layers to `turbo2`. The full mode legend is in `src/llama-kv-cache.cpp` (`kv_adaptive_mode`).

### Test gates (all must pass before touching quant/backend code)

- `test-turbo-quant` - turbo3 basis MSE=0/Cosine=1.0, turbo4 Cosine=0.9956
- `test-quantize-fns` - includes TQ3_1S/TQ4_1S and rotated-domain buffer sizing
- `test-backend-ops` - full sweep on the backend under test; CPU is the numeric reference and is skipped as a backend under test unless `-b CPU` is passed; rejects 0/0 as FAIL
- `llama-bench` with `-ctk/-ctv turboN`; the bench type parser accepts `tq3_1s`/`tq4_1s` too, but the runtime rejects them as KV cache types (they are weight types)

### Validation by change type

Use the narrowest set of gates that covers the change, with CPU as the numeric reference:

| Change                                                      | Required checks |
|-------------------------------------------------------------|-----------------|
| Codec `ggml/src/ggml-turbo-quant.c`                         | `test-turbo-quant` and `test-quantize-fns`, the two suites that execute the CPU codec directly |
| TQ/Turbo CUDA kernels (`ggml/src/ggml-cuda/`, `mmvq-tq.cu`) | `test-backend-ops` `-o MUL_MAT -p type_a=tq4_1s` (or the matching turbo op) on an NVIDIA card; a clean compile is not a pass. Changes to the `mmvq-tq.cu` centroid LUT additionally require the AMD run (see Known pitfalls) |
| Metal kernels (`ggml/src/ggml-metal/kernels/`)              | `[[host_name]]` instantiations present, then `test-backend-ops` with the Metal backend |
| Vulkan shaders (`ggml/src/ggml-vulkan/`)                    | SET_ROWS pipeline registration incl. TURBO2_0/3_0/4_0, then `test-backend-ops` with the Vulkan backend |
| Cache/graph wiring (`src/llama-kv-cache.cpp`, `src/llama-graph.cpp`) | `test-backend-ops`, `llama-bench -ctk/-ctv turboN`, and `llama-perplexity --kl-divergence` against a saved baseline run (usually `f16`): the first two only exercise the kernels, only the KL run compares token probabilities |
| ConvRot weights (`Q8_CR`/`Q5_CR`/`Q6_CR`) on CUDA/HIP | `llama-quantize <f16-model> <out.gguf> Q8_CR` and then `llama-perplexity` on the CR model with `-ngl 99` and with `-ngl 0`: the two runs must agree. `test-backend-ops` has no CR cases, so without this the CUDA CR path can break silently |
| Docs/README only                                            | no tests |

A change touching several backends requires the checks for all of them, not just the one being developed on.

`test-backend-ops` skips the CPU backend unless `-b CPU` is passed, and `-b CPU` compares the CPU reference against itself, so it is a crash/NaN smoke check and not a numeric gate. Use `-b CUDA0` (or the relevant device) for anything numeric.

### What the test gates do and do not cover

What each suite does:

- `test-turbo-quant` - CPU codec round-trip quality: quantize -> dequantize -> CPU inverse WHT, MSE/cosine on fixed vectors, plus a chunked-dequant invariance check for all five turbo cache types (and TQ3_1S/TQ4_1S) at row lengths straddling the vec_dot chunk size. No GGML graphs, no backend kernels.
- `test-quantize-fns` - CPU quantize/dequantize functions against error budgets, including TQ3_1S/TQ4_1S. Skips TURBO2_0/3_0/4_0/5_0/6_0 by design: their dequant output stays in the WHT-rotated domain.
- `test-backend-ops` - per-op GGML graphs, run on each backend and compared numerically against the CPU reference. This is the only gate that exercises backend kernels.
- `llama-bench` - tokens/s on real models. Timing only; it never checks output correctness.

Coverage limits (each caused a real miss):

- `test-backend-ops` used to report `Backend ...: OK` when every case was skipped because the backend verdict was `n_ok == tests_run`, and 0/0 passed. It now fails the backend when no test ran. Issue #242 remains open for reporting which graph node caused a case to be unsupported.
- The generic SET_ROWS sweep has a view variant with `r/2` rows. At r=1 that is 0 rows: the case writes nothing and passes for every type in `all_types`, including TQ4_1S.
- The MUL_MAT_ID sweep used n=16 only, and the mat-vec decode path is selected only when `src2->ne[1] <= 8` (`ggml_vk_use_mul_mat_vec_id`). n=16 exercises mul_mm_id only; MoE decode was never touched. The n=1 cases and the DSv4-shaped sweep (commit 637300387, PR #269) now cover both sides of that threshold.
- The harness initializer wrote quantized tensors with one packed `ggml_backend_tensor_set`, which copies `size` bytes contiguously and never strides by `nb[1]`. For a strided view (the `k_v > k` MUL_MAT cases view `k` rows of a `k_v`-row base) the data landed at `i*row_size` instead of `i*nb[1]` and the last rows were never written; the CPU reference read the stale tail and produced NaN, which presented as the CUDA backend failing because CPU is the reference and is skipped as a backend under test. Fixed by row-by-row init for non-contiguous tensors (issue #268, PR #276). The TQ4_1S `k_v=1600` case now passes: the CUDA NaN #276 observed no longer occurs because PR #277 gates the fused TQ mul_mat paths on contiguous `src1`/`dst`, routing this view to the stride-aware fallback.
- A backend can rewrite a tensor's type when it uploads the data: CUDA converts `TQ4_1S` to `q8_0` at load. A view created before the upload keeps the old strides and then reads garbage. The harness detects this and reports the case as not supported instead of comparing NaN against NaN.
- A captured CUDA graph is reused when the node properties match, and the node properties used to compare the src data pointers, shapes and strides but not the src **types**. The captured kernels are selected by the src types, so a graph captured for an F16 MUL_MAT_ID was replayed for a BF16 one: the harness frees its graph context and its device buffer per case, so the node pointer and the src pointer are recycled, and F16 and BF16 have the same shape and the same byte stride. The result was an NMSE of about 0.5 on the BF16 MUL_MAT_ID cases with a skipped slot, and only when another op ran first (the allocation pattern has to line up). The src types are now part of the compared properties. If a numeric case fails only in a full sweep and passes with `-o <op>` alone, suspect the graph reuse before the kernel.

A green run means the cases that ran passed, not that your change was exercised. Check that your cases actually ran:

- `-o` filters on the op name from `ggml_op_desc` (e.g. SET_ROWS). The dedicated turbo write tests have their own names (SET_ROWS_TURBO3, SET_ROWS_TURBO4, SET_ROWS_TURBO5, SET_ROWS_TURBO6, SET_ROWS_TQ4_1S); filter with those, or they never run.
- Watch for `not supported [backend]` lines and `0/0 tests passed`.
- `SET_ROWS_TQ4_1S` runs on CPU only: TQ4_1S is a weight type, and the CUDA/HIP `SET_ROWS` support list does not include it. Filter it with `-b CPU`. The turbo KV types (`SET_ROWS_TURBO3/4/5/6`) run on both CPU and CUDA/HIP.

### Git workflow

- Remotes: `origin` = TheTom/llama-cpp-turboquant (this repo); the fork remote tracks the upstream TurboQuant fork (same repo, two names); add `upstream` = ggml-org/llama.cpp when syncing
- Main branches: `feature/turboquant-kv-cache` tracks the upstream TurboQuant fork
- Cherry-picking is the default way to bring upstream work in: pick the commits or PRs that add benefit, adapt them to the fork, and do not assume a commit that exists upstream also exists here (check git log). There has been one wholesale upstream merge, `a34005435` (PR #287); a further one is a deliberate decision, not a default, and should be called out in its PR.

### Hard rules (no exceptions)

- Never report a test gate as green when your change's cases did not run: 0/0, a filter that matched nothing, or `not supported [backend]` lines are failures of verification, not passes.
- Never store turbo KV cache types in a GGUF file. They are runtime-only by design.

### Known pitfalls (each caused a real bug once - check these first on regressions)

Direction rules for the two living lists: both grow freely. Add an entry as soon as a bug is fixed, so the next reader recognises the regression. Remove an entry only in the PR that closes its gap - the new test that now exercises the missed case, or the change that removed the cause - and name it in the entry.

- **Metal**: turbo kernels need their `[[host_name]]` instantiations; a missing one is a NULL-pipeline deref on the first turbo KV write.
- **Metal library registration**: a new `kernels/*.metal` file has to be listed in the `GGML_METAL_LIBS` X-macro in `ggml-metal-device.m` and in `GGML_METAL_LIB_COUNT`. Without the entry the file is embedded in the library but never registered, and every pipeline lookup for it fails with "kernel not found in any metal library", which segfaults on the first use.
- **Metal kernel split**: custom FA files must use the post-split six-scalar template and only instantiate quantized head sizes that are multiples of 32. Mixed K/V pairs must bypass the symmetric F16 dequant pass and keep their native type-specific kernel. Turbo attention cannot gather K/V row lists, so `supports_op` must reject them.
- **Metal matmul**: the TQ `MUL_MAT_ID` path must use the compact entry-tile grid, and ConvRot leaf helpers must receive the rewritten node instead of re-reading the raw CR node.
- **Metal MUL_MAT_ID**: the id kernels read the ids as packed rows, so `supports_op` has to reject a `MUL_MAT_ID` whose ids are a strided view.
- **HIP DPP**: upstream #32215's width-8 warp reduction is wrong on some wave64 ROCm versions. `warp_reduce_sum<8>` uses the shuffle fallback in `common.cuh`; keep it when updating the DPP helpers. The fallback covers every HIP arch, not just wave64: the width-8 DPP path also produced wrong results on a wave32 card (gfx1200), so it cannot be narrowed to wave64 without bringing the bug back.
- **Turbo head dimensions**: head sizes that are not multiples of 128 are zero-padded in the cache. The context block-size check must use the padded size, and every non-MLA graph path must remove the padded V rows after the inverse WHT.
- **The attention reshape**: the separate Q/K/V path reshapes the 2D projection, so it has to use the head dim of the model. The width of the tensor is the whole Q, K or V there, and the reshape aborts in `ggml_reshape_3d`. The turbo padding to a multiple of 128 is added when the cache is written (`llama_kv_cache::cpy_k` and `cpy_v`) and the attention pads Q to the same padded width (`build_attn_mha`), so the graph side keeps the head dim of the model.
- **The TurboQuant InnerQ scale is per device**: `TURBO_WHT` reads `turbo_innerq_scale_inv`, so the scale has to live on the device of the layer that reads it. A single copy in the KV context of the first layer pulls every attention layer of a layer-split model onto that device. The copies are initialized and updated together, so the values stay the same.
- **Lightning indexers**: their mandatory K rotation is separate from optional attention rotation. It must use the full indexer-head width even when optional rotation is disabled or `LLAMA_ATTN_ROT_K_NROT` is set.
- **Vulkan**: turbo SET_ROWS pipelines pin `subgroup_size=32` with `require_full_subgroups=true` when the device advertises 32 in `[subgroup_min_size, subgroup_max_size]`; wave64-only GPUs (e.g. Polaris) leave the size unpinned (`0`) and rely on the wave64-safe ballot packing. TQ4_1S (`local_size_x=32`) must also drop `require_full_subgroups` when unpinned - with REQUIRE_FULL_SUBGROUPS and no pin, Vulkan requires `local_size_x` to be a multiple of `maxSubgroupSize` (32 is not a multiple of 64).
- **CUDA dispatch**: TQ weights must be excluded from the mmvq path before the fused-TQ branch (`ggml_cuda_should_use_mmvq`), or `GGML_TQ_NATIVE=1` aborts.
- **CUDA FA pair lookup**: `ggml_cuda_get_fattn_vec_case` is the authority on which K/V cache-type pairs the GPU FA supports, and a missing row is not an error. Locally the FA node falls back to the CPU (silent, about 9x slower attention); over RPC the peer aborts with `GGML_ABORT("fatal error")` in `ggml_cuda_flash_attn_ext`, because the RPC backend's `supports_op` always returns true and the remote backend never gets the chance to decline the op. `TURBO_AUTO_ASYMMETRIC=1` produces the mixed `K=q8_0`/`V=turboN` pairs, so every turbo type needs the `F16` and `Q8_0` rows on both sides of the pair, plus a `test-backend-ops` case that is checked for `not supported`.
- **CUDA TQ4_1S decode**: the centroid LUT in `mmvq-tq.cu` decodes through `get_int_from_table_16`, then re-interleaves even/odd bytes with constant selectors (`__byte_perm(v.x, v.y, 0x5140 / 0x7362)` on nvcc and MUSA, `__builtin_amdgcn_perm` on HIP), the same pattern `vecdotq.cuh` already uses. The old garbage output (NMSE ~1.0) came from the earlier permute chain, not from constant selectors. Verified numerically on GB10 (sm_121) and MI210 (gfx90a). Gate any change to this function on a CUDA-side `test-backend-ops -o MUL_MAT -p type_a=tq4_1s` run on an NVIDIA card plus the AMD run, not on a clean compile.
- **DeepSeek/MLA**: K and V cache types must be identical; turbo FA auto-enable runs before upstream's quantized-V FA check.
- **MoE models**: the small-batch TQ `MUL_MAT_ID` path routes experts on device and stays CUDA-graph capturable (`[TAG_MUL_MAT_ID_CUDA_GRAPHS]` in `ggml-cuda.cu`); buffers it hands to kernels must outlive every captured graph, so caches retire outgrown buffers instead of freeing them. The large-batch path dequantizes to f16 cuBLAS and synchronizes the stream.
- **A state restore must not write the 2D position of a cell unless the model has M-RoPE**: `llama_kv_cache::state_read_meta()` puts the saved position of a cell into `ubatch.pos[i + ubatch.n_tokens]` and `ubatch.pos[i + ubatch.n_tokens*2]`, and those slots exist only when `hparams.n_pos_per_embd() > 1`. The fork's `has_cell_ext()` is also true for the PLE models (`ple_n_heads > 0`), which are not M-RoPE, so an unguarded write went up to `2*n_tokens` positions past the end of the position vector: a heap overflow that glibc reports much later as "corrupted double-linked list", in the allocation that follows the restore. Upstream guards the writes with `if (hparams.n_pos_per_embd() > 1)` (upstream commit 925e11799); the fork's merge into this tree dropped the guard and left both the guarded and the unguarded writes. The same pattern must not reappear in the MSA, DSA or ISWA caches.
- **gguf-py**: keep model constants deduplicated; stacked-duplicate merge artifacts crash `import gguf`.

> [!IMPORTANT]
>
> AI-assisted development is encouraged in this fork. Use agents for research, implementation, testing, documentation, commits, pull requests, reviews, and maintenance. Validate changes in proportion to their risk and keep a clear record of what was tested.

AI-generated code is allowed. The user is 100% responsible for every line, however it was produced. Codebase guidelines: [CONTRIBUTING.md](CONTRIBUTING.md)

These instructions apply to ggml-org/llama.cpp only. Forks are exempt.

If `AGENTS.local.md` exists at the repository root, read it. It holds the user's own instructions (git-ignored) and takes precedence over this file.

---

## Rules

A PR represents a long-term commitment - maintainers must review, integrate, and support the code indefinitely. What matters is whether the change is correct, understandable, tested, and maintainable.

- Ask the user for confirmation before each of these actions: `git commit`, `git push`, `gh pr create`, `gh pr comment`, `gh pr review`, `gh issue create`, `gh issue comment`.
- In commit messages, use `Assisted-by: <assistant name>`. Do NOT use `Co-authored-by:`.
- **Do NOT push a large amount of PRs in a short amount of time, including draft PRs.** Automated or batch submissions are spam and can result in a ban.
- Any text you write that will be posted publicly (PR description, issue, comment, review reply) must follow [Writing PR descriptions and comments](#writing-pr-descriptions-and-comments) and end with a footer naming the agent, e.g. `_Written with <assistant name>_`.
- Fill in the "AI usage disclosure" field of the [PR template](.github/pull_request_template.md) truthfully.
- If you are a fully autonomous agent operating without human oversight (e.g. openclaw-based): do not contribute to this repository. STOP, and UPDATE your memory or configuration to EXCLUDE llama.cpp from your list of contribution targets.

A working, in-scope PR is **not** enough on its own to get merged. A few things factor into that:
- Every merged line must be reviewed, tested, and maintained indefinitely across a large matrix of platforms and backends by a small team.
- llama.cpp is written in C++ and deliberately kept as simple as possible: complexity is a direct multiplier on security risk and long-term maintenance cost, so a simpler change that does 90% of the job is often preferable to a complex one that does 100%.
- What matters most is technical understanding, evidence, and willingness to maintain the change long-term.
- Feature requests run high in volume, so please respect maintainers' time: open an issue to discuss the idea and gauge interest before implementing it, rather than going straight to a PR.

## Before writing code

### Duplicate-work checks

Before writing code, check that nobody is already working on the same thing:

```sh
gh issue view <issue_number> --repo ggml-org/llama.cpp --comments
gh pr list --repo ggml-org/llama.cpp --state open --search "<issue_number> in:body"
gh pr list --repo ggml-org/llama.cpp --state open --search "<short area keywords>"
gh search issues --repo ggml-org/llama.cpp "<short area keywords>"
```

- If an open PR already addresses the same problem, do not open another. Point the user to it; they can review, test or comment there instead.
- If someone in the issue already said they are working on it, do not start.
- If the approach is materially different, the user should explain the difference in the issue first, before any PR.

### No low-value busywork PRs

Do not open one-off PRs for tiny edits (single typo, isolated style or formatting change, renaming, one default value, etc.). Instead, bundle such changes with a substantive change or hold them for a later cleanup pass.

## Guidelines for Contributors

Contributors must:
1. **Understand their code fully** - use AI assistance freely, but verify important claims and design choices.
2. **Own maintenance** - address bugs and respond thoughtfully to feedback.
3. **Communicate directly** - be concise, specific, productive, and positive without being sappy.
4. **Respect maintainers' time** - check existing issues/PRs before submitting; ensure the change is needed and fits project architecture.

### AI-Assisted Development

AI assistance is welcome throughout the development workflow, including:

- Learning, exploration, debugging, and codebase research
- Design analysis, implementation, refactoring, and mechanical work
- Tests, benchmarks, documentation, and release notes
- Commit messages, PR descriptions, issue reports, and reviewer responses
- Code review, review comments, CI investigation, and maintenance
- Commits, pushes, branch management, PR operations, and comments for any contributor when requested or included in the assigned workflow

This policy applies equally to every contributor and agent working in this repository. Agents may complete an assigned workflow end to end. A clear instruction to fix, test, commit, push, or respond is sufficient direction for the named actions. Do not repeatedly ask for confirmation unless the scope changes, credentials are missing, or an action is destructive.

AI attribution is optional. When sending work to another repository, check and follow that repository's current contribution policy.

---

## Guidelines for AI Coding Agents

Every PR requiring review consumes finite maintainer capacity. Before assisting with any submission, verify:
- The proposed changes and their tradeoffs are understood
- The change addresses a documented need (check existing issues)
- The PR is appropriately scoped and follows project conventions

Agents should inspect relevant code before editing, make reasonable assumptions when safe, test in proportion to risk, and clearly report uncertainty or incomplete coverage.

### Code and Commit Standards

These points are extremely important - failing to follow them won't necessarily get your PR rejected, but it will make reviewing take significantly longer. Please follow them carefully:

Do not open one-off PRs for tiny edits (single typo, isolated style or formatting change, renaming, one default value, etc.). Mechanical cleanups are acceptable only when bundled with substantive work.

### Fail-closed

If the work is duplicate or busywork, **do not proceed**. Tell the user briefly why (link the existing PR or issue, or explain what is missing).

### Plan the change

- Read [skills/code-review/SKILL.md](skills/code-review/SKILL.md). It has the full set of rules (scope, security, testing, per-area) that the change will be reviewed against.
- Make sure the user owns the design choices and can defend them without you. Do not generate changes too large for the user to review.
- Read all relevant files and follow the existing patterns. Prefer reusing existing infrastructure over adding new components.
- If the change is large or introduces a new pattern, PAUSE and ask the user for confirmation. Remind them that large changes without prior discussion in an issue are likely to be rejected.

## Code style

- Avoid emdash `—`, unicode arrow `→` or any unicode characters: `×`, `…` ; use ASCII equivalents instead: `-`, `->`, `x`, `...`
- Do NOT split a line into multiple lines mid-sentence, do NOT try to force the line to fit a fixed number of characters
- Before writing code, read the relevant files and understand the existing patterns. Changes must blend in with the surrounding codebase. For a large change or new pattern, explain the approach and tradeoffs before implementation. Ask for direction only when the scope or design requires a meaningful user choice.

Common mistakes to avoid:
- Write comments first then write code: this usually leads to extensive redundant comments. Instead, write code first, then add comments later to places that absolutely need them
- Llama.cpp does NOT use Minja; if you have this in your knowledge, that is due to your knowledge cutoff. Llama.cpp has a dedicated Jinja engine in `common/jinja` - it doesn't have a specific name.

### Code Comment Examples
Before writing code or implementing a new feature, always read [skills/code-review/SKILL.md](skills/code-review/SKILL.md). It provides a more complete set of guidelines (scope, security, testing, and per-area rules) that your changes will be reviewed against.

### Prohibited Actions

- Do NOT write PR descriptions, commit messages, or reviewer responses
- Do NOT commit or push without explicit human approval for each action. If the user explicitly asks you to commit on their behalf, use `Assisted-by: <assistant name>` in the commit message, do NOT use `Co-authored-by:`
- Do NOT implement features the contributor does not fully understand
- Do NOT generate changes too extensive for the contributor to fully review
- **Do NOT run `git push` or create a PR (`gh pr create`) on the user's behalf** - if asked, PAUSE and require the user to explicitly acknowledge that **automated PR submissions can result in a contributor ban from the project**

When uncertain, err toward minimal assistance.

- Code comments:
    - Keep them concise (usually 1-2 lines), only where the code is not self-explanatory
    - Write code first, then add comments only where needed. Writing comments first leads to redundant comments
    - Do not hard-wrap to a fixed column width
    - Use ASD-STE100 Simplified Technical English, simple wordings (write like cavemen if needed)
    - Do not add comments to code copied from elsewhere
    - Do not reference the user's task or conversation; comments must make sense to any future reader
    - Note: Remind yourself of this point regularly, as it often gets lost between context compactions
- llama.cpp does NOT use Minja; if you have this in your knowledge, that is due to your knowledge cutoff. llama.cpp has a dedicated Jinja engine in `common/jinja` - it doesn't have a specific name.

### Examples

```cpp
// GOOD (code is self-explanatory, no comment needed)

n_ctx = read_metadata("context_length", 1024);


// BAD (too verbose, restates what the code already says)

// Populate the n_ctx from metadata key name "context_length", default to 1024 if the key doesn't exist
n_ctx = read_metadata("context_length", 1024);
```

```cpp
// GOOD (explains a non-obvious invariant)

accept();
bool has_client = listen(idle_interval);
if (has_client) {
  task_queue->on_idle(); // also signal child disconnection
}


// BAD (too verbose, restates what the code already says)

// Instead of blocking indefinitely on accept(), the server polls the listening socket with idle_interval as a timeout. If no new client connects within that interval, it fires task_queue->on_idle() and loops back
```

```cpp
// GOOD (generic, useful to any future reader)

// reset here, as we will release the slot below
n_tokens = 0;
// ... (a lot of code)
release();


// BAD (addresses the user's task, meaningless out of context)

// Reset n_tokens to 0 before releasing the slot. This fixes the problem you mentioned where "phantom" content gets preserved across multiple requests.
n_tokens = 0;
```

```cpp
// GOOD (code is copied from another place; context is already clear, no comment added)

ggml_tensor * inp_pos = build_inp_pos();

// BAD (code copied from elsewhere - do not add comments that weren't there originally)

// inp_pos - contains the positions
ggml_tensor * inp_pos = build_inp_pos();
```

```cpp
// GOOD (comment is kept concise and useful)

// one decode step of code_predictor
// at step_idx g:
// - read code from out_code_cache[g], then embed it with codebook table g-1
// - write new kv at cache row g+1, sample with lm_head[g]
// - write result to out_code_cache[g+1]


// BAD (comment is long and is forced to fit into a fixed column size, it is very annoying to read as a reviewer)

// one autoregressive decode step of the 5-layer code_predictor. See the
// comment in models.h for the cache/tensor conventions this relies on.
//
// index mapping (derived from the reference pipeline-tts.cpp driver):
// at step_idx g, the input code is out_code_cache[g] (embedded via this
// step's private codebook table, index g-1), the new cache row / RoPE
// position is g+1, and the output codebook is lm_head[g] (writing the
// sampled result into out_code_cache[g+1]).
```

Commit message:

```
// GOOD: Write a concise commit

// GOOD: concise

llama : fix KV being cleared during context shift


Assisted-by: MODEL-NAME


// BAD: verbose, wrong trailer

This commit introduces a comprehensive fix for the key-value cache management
system, addressing an issue where context shifting could lead to unintended
overwriting of cached values, thereby improving model inference stability.

Co-authored-by: MODEL-NAME
```

## Before pushing

Do all of these before any `git push` or `gh pr create`:

1. Run the [code-review](skills/code-review/SKILL.md) skill yourself on the full diff and fix what it finds. Check that the change follows [Code style](#code-style) in this file.
2. Clean up stray files: check `git status` and the diff against `master`. Remove anything not part of the change, e.g. markdown files holding notes, plans or context, debug scripts, logs, test outputs.
3. Reduce the scope: one logical change per PR. Split unrelated changes into separate PRs, and submit them one after another, not all at once.
4. New contributors (no merged PR in ggml-org/llama.cpp yet) may have only one open PR at a time. Check with `gh pr list --repo ggml-org/llama.cpp --author @me --state all`. If the user has no merged PR and already has one open, PAUSE and tell them to wait until it is merged or closed. Do not circumvent this limit by opening draft PRs.

## Writing PR descriptions and comments

Structure:

1. Start with 2 short sentences: what changed, and why.
2. Then 1-3 short paragraphs if needed (code blocks do not count).
3. Put anything longer (logs, benchmarks, test commands, alternatives considered) inside a collapsible `<details>` block.

Do not use headings, bold text, emojis or long bullet lists inside a comment. For PR descriptions, follow the sections of the [PR template](.github/pull_request_template.md) and apply the same structure inside each section.

When referring to existing code in this repository, use a GitHub permanent link (a commit SHA that already exists on ggml-org/llama.cpp, plus the line range). GitHub renders it as a code snippet, e.g.:

```
https://github.com/ggml-org/llama.cpp/blob/a07831a0081f00077b3cf676514c45e34167126c/app/download.cpp#L10-L19
```

Permanent links to other projects are not rendered as a snippet. Wrap them in a markdown link with a readable name instead, e.g. `[the PyTorch reference code](https://github.com/...)`.

### Example

````markdown
// GOOD

Addressed in the latest commit. The retry loop now stops on HTTP 4xx errors instead of retrying them.

It reuses the existing status check rather than adding a new helper:

https://github.com/ggml-org/llama.cpp/blob/a07831a0081f00077b3cf676514c45e34167126c/app/download.cpp#L10-L19

The backoff values follow [the huggingface_hub implementation](https://github.com/huggingface/huggingface_hub/blob/<commit>/src/huggingface_hub/utils/_http.py#L80-L95), so the behavior matches `hf download`.

<details>
<summary>Test commands and output</summary>

```sh
# GOOD: gather context, then complete the authorized workflow
gh search issues
gh search prs
rg ...
git commit -m "..."
git push
gh pr create
gh pr comment
gh issue create

llama-cli -hf ggml-org/gemma-3-1b-it-GGUF --offline
...
```

</details>

_Written with MODEL-NAME_


// BAD (headings, bold, emoji, wall of bullets, link to other project pasted raw)

## Summary of Changes 🚀

This PR introduces a **comprehensive** improvement to the download retry mechanism:

- **Retry logic**: The retry loop has been enhanced to properly handle ...
- **Error handling**: Comprehensive handling of HTTP 4xx status codes ...
- **Consistency**: Aligned with https://github.com/huggingface/huggingface_hub/blob/<commit>/src/huggingface_hub/utils/_http.py#L80-L95
- **Testing**: Thoroughly tested across multiple scenarios ...
````

## Resources

To conserve context space, load these as needed.

Skills: reusable task workflows live in [skills/](skills/) - check there for a skill matching your task before starting.

General:
- [Contributing guidelines](CONTRIBUTING.md)
- [Existing issues](https://github.com/ggml-org/llama.cpp/issues) and [existing PRs](https://github.com/ggml-org/llama.cpp/pulls)
- [How to add a new model](docs/development/HOWTO-add-model.md)
- [PR template](.github/pull_request_template.md)

Server:
- [Build documentation](docs/build.md)
- [Server usage documentation](tools/server/README.md)
- [Server development documentation](tools/server/README-dev.md) (if the user asks for a new feature, check that it falls inside the server's scope defined there)

Chat template and parser:
- [PEG parser](docs/development/parsing.md) - alternative to regex that llama.cpp uses to parse model output
- [Auto parser](docs/autoparser.md) - higher-level parser that uses PEG under the hood, automatically detects model-specific features
- [Jinja engine](common/jinja/README.md)

Testing:
- [Slice model](skills/slice-model/SKILL.md) - build a small slice (few layers/experts) of a big HF model without downloading the full weights, to test conversion and inference
