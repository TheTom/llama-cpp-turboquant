# ROCm / HIP RDNA4 (`gfx1201`) Optimizations & `kv_rows` Changelog

สรุปการเปลี่ยนแปลงทั้งหมดบน branch **`rx9070xt-rocm-rdna4-opt`** เทียบกับฐานเดิม **`d236211`** (`rx9070xt-vulkan-dflash2-fix`) สำหรับ **AMD Radeon RX 9070 XT (RDNA4, `gfx1201`, 16 GB VRAM)** บน CachyOS Linux + ROCm 10.2

---

## 1. Environment

| รายการ | รายละเอียด |
|---|---|
| Base commit | `d236211` (`rx9070xt-vulkan-dflash2-fix`) |
| Current branch | `rx9070xt-rocm-rdna4-opt` |
| GPU | AMD Radeon RX 9070 XT (`gfx1201`, RDNA4, 16 GB VRAM, 640 GB/s) |
| CPU / RAM | AMD Ryzen 7 9800X3D (8c/16t), 32 GB DDR5 |
| OS | CachyOS Linux (kernel `7.4.0-4-cachyos`) |
| ROCm | ROCm 10.2 (`HIP 7.17.0`, AMD Clang 24) |

---

## 2. สิ่งที่แก้ต่างจาก Upstream (`d236211`)

### Commit `d143555` — `hip: optimize RDNA4 IQ2/IQ3/IQ4_XS few-row WMMA and MMVQ kernels`
แก้ประสิทธิภาพการคำนวณแบบ few-row (เหมาะกับ speculative decoding / DFlash2) และการ decode (`batch=1`) สำหรับ IQ quants ที่ครอบคลุม **94.9%** ของน้ำหนักโมเดล `Muse-Glimmer-1.5-30B-Ora-3.1bpw` (`IQ3_S` 43.0%, `IQ2_XS` 14.8%, `IQ3_XXS` 12.8%, `IQ2_S` 11.3%, `IQ2_XXS` 7.2%, `IQ4_XS` 5.8%):

- **`ggml/src/ggml-cuda/mmq-few.cu`** (`+398 / -10` บรรทัด)
  - เพิ่ม RDNA4 INT8 WMMA few-row kernels (`mul_mat_q_few_wmma`) รองรับ `IQ3_S`, `IQ2_XS`, `IQ3_XXS`, `IQ2_S`, `IQ2_XXS`, `IQ4_XS`
  - Level-2: cooperative `__shared__` (LDS) LUT staging (ใช้ `buf_sum_mmq_few_wmma` ซ้ำพร้อม double `__syncthreads()`)
  - Vectorized loads สำหรับ metadata / `qs` / `signs` (`get_int_b2`, `uint16_t`)
  - กำหนด `__launch_bounds__(MMQ_FEW_NWARPS*WARP_SIZE, 2)`
  - ตั้งค่า RDNA4 `min_ncols = 3` (`make_int2(3, 16)`) เพื่อกัน `pp2` regression จากการส่ง `batch=2` เข้า WMMA
  - Guard ฝั่ง NVIDIA สำหรับ 4 type ที่เป็น WMMA-only
- **`ggml/src/ggml-cuda/mmvq.cu`** (`+6` บรรทัด)
  - ปรับ `MMVQ_PARAMETERS_RDNA4` ใช้ `nwarps = 2` สำหรับ `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S` ที่ `ncols_dst == 1` เพื่อลด LUT contention

### Commit `2a34626` — `hip: enable Flash Attention over K/V rows (kv_rows) via vec and tile kernels`
ปลดล็อก **Flash Attention over K/V rows (`ggml_flash_attn_ext_rows` / `cparams.fused_kv_rows`)** บน AMD/ROCm เพื่อให้ Qwen4 (`qwen4exp`) และโมเดลที่ใช้ `kv_rows` ไม่ถูกปิดกลับเป็น disabled:

- **`ggml/src/ggml-cuda/fattn-tile.cuh`** (`+103 / -88` บรรทัด)
  - เพิ่ม compile-time `bool use_kv_rows` ส่งต่อครบทุกชั้น:
    `ggml_cuda_flash_attn_ext_tile_case` → `launch_fattn_tile_switch_ncols2` → `flash_attn_tile` → `flash_attn_tile_iter` → `flash_attn_tile_iter_KQ` → `flash_attn_load_tile` (`KV_indirection = use_kv_rows || use_sparse`)
  - แก้ `use_gqa_opt` ให้เช็ก `n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1]` แทน `K->ne[1]` โดยตรง
  - Wrap ด้วย `#ifndef GGML_USE_HIP` เพื่อไม่ให้ CUDA build instantiate path ที่ไม่จำเป็น และคง zero overhead เมื่อ `use_kv_rows == false`
- **`ggml/src/ggml-cuda/fattn.cu`** (`+9 / -4` บรรทัด)
  - เปิด `tile_rows_ok = GGML_CUDA_CC_IS_AMD(cc)` ใน `if (kv_rows)`
  - Quantized single-token decode (`Q->ne[1] == 1`) ใช้ `BEST_FATTN_KERNEL_VEC` อ่านในที่เดียว
  - Prefill / batch / DFlash2 ใช้ `BEST_FATTN_KERNEL_TILE` ร่วมกับ `to_fp16_rows`

---

## 3. ผล Benchmark ที่วัดจริง

### 3.1 `llama-bench` (`Muse-Glimmer-1.5-30B-Ora-3.1bpw-TH`, `-ngl 999 -fa 1 -ctk q8_0 -ctv q8_0`)

| Test | Stock ROCm (`d236211`) | Optimized (`rx9070xt-rocm-rdna4-opt`) | เปลี่ยนแปลง |
|---|---:|---:|---:|
| `pp2` | `68.76 t/s` | `68.99 t/s` | `+0.3%` |
| `pp4` | `102.34 t/s` | `120.16 t/s` | **`+17.4%`** |
| `pp5` | `118.14 t/s` | `148.50 t/s` | **`+25.7%`** |
| `pp8` | `158.80 t/s` | `236.86 t/s` | **`+49.2%`** |
| `pp16` | `348.98 t/s` | `440.99 t/s` | **`+26.4%`** |
| `tg64` | `37.74 t/s` | `38.11 t/s` | `+1.0%` |

### 3.2 `Muse-Glimmer` Coding (`eval_coding.json`, 5/5 PASS ทุกรอบ)

| Config | `avg_tok_s` | หมายเหตุ |
|---|---:|---|
| Windows Vulkan baseline (`n_max=4`) | `17.15 t/s` | ก่อนย้ายมา Linux ROCm |
| Linux ROCm stock (`n_max=4`) | `72.09 t/s` | ก่อน optimize |
| Linux ROCm Level-1 (`n_max=4`) | `88.37 t/s` | เปิด WMMA few-row |
| Linux ROCm Level-2 (`-TH`, `n_max=4/8/12/15`) | `87.38 / 107.60 / 117.63 / 120.85 t/s` | Cooperative LDS + vectorized loads |
| Linux ROCm Level-2 (`Before`, `n_max=15`, `--reasoning-effort low`) | **`150.10 t/s`** | เร็วขึ้น **8.75×** เทียบ Windows Vulkan |

### 3.3 `Muse-Glimmer` Thai 100-Prompt (`eval_100_rocm.json`)
(`--reasoning-effort low`, `temp=0.6`, `top_p=0.95`, `presence_penalty=1.5`, `max_tokens=2048`, DFlash2 `n_max=15`)

| โมเดล | Completed | `empty` | `leak_cases` | `cjk_final` | `avg_tok_s` |
|---|---:|---:|---:|---:|---:|
| Before (`Ora-3.1bpw`) | `100/100` | `0` | `3` | `6` | `38.73 t/s` |
| After (`Ora-3.1bpw-TH`) | `100/100` | `0` | **`1`** | **`1` (`-83.3%`)** | **`38.86 t/s`** |

### 3.4 `Muse-Glimmer` DFlash2 Sweep (10 Prompts, `--reasoning-effort low`, `max_tokens=1024`)

| `n_max` | `temp` | `presence_penalty` | `avg_tok_s` | `accept %` | `mean len` |
|---:|---:|---:|---:|---:|---:|
| 15 | 0.2 | 0.0 | **`41.73 t/s`** | `7.18%` | **`2.07`** |
| 15 | 0.0 | 0.0 | `41.61 t/s` | `7.03%` | `2.05` |
| 15 | 0.6 | 0.0 | `40.97 t/s` | `6.90%` | `2.03` |
| 4 | 0.0 | 0.0 | `40.42 t/s` | `22.19%` | `1.89` |
| 4 | 0.6 | 1.5 | `39.02 t/s` | `21.12%` | `1.85` |

### 3.5 `Qwen4-35B-A3B-TH-IQ3_XXS` ROCm + `kv_rows` + Hot MoE Cache + DFlash2
- `kv_rows`: **Active** (คำเตือน `Flash Attention over K/V rows not supported, set to disabled` หายไป)
- 10-prompt Thai (`--moe-cache-mib 9216 --moe-cache-cpu-share 0.0`, `per_layer_token_embd=CPU`, `LLAMA_MOE_PREFETCH=2`): **`51.70 t/s`** (`0/10` leak)
- 5-prompt Coding (`eval_coding_qwen4.json`, `n_max=3`, `kv_rows` active): **`89.77 t/s`** (peak `93.68 t/s`, 1/5 passed เนื่องจาก `max_tokens`/thinking ตัดก่อนจบฟังก์ชัน)
- Production 128K + `--mmproj` + `dflash2` (`--moe-cache-mib 7680`): ใช้ VRAM **`14,594 / 16,304 MiB`** (เหลือว่าง **`1,710 MiB`**) และรองรับ Token Usage Proxy (`input` / `cached` / `output` / `tok/s`) ทั้ง `stream=true` และ `stream=false`

---

## 4. Verification

- `test-backend-ops -b ROCm0 -o MUL_MAT`: **`362/362 PASS`**
- `test-backend-ops -b ROCm0 -o FLASH_ATTN_EXT`: **`5,309+` บรรทัด, `0 FAIL`** (รันตรวจก่อนหยุดเพื่อไปรัน live Qwen4 test)
- Live Qwen4 ROCm verification: `kv_rows` active, ไม่มีคำเตือน disabled, SSE + non-stream usage logging (`cached=466/487`) ทำงานครบ

---

## 5. วิธี Build และรันใช้งาน

### Build ROCm (`gfx1201`)
```bash
export PATH="/opt/rocm/bin:/opt/rocm/lib/llvm/bin:$PATH"
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
cmake -B build-rocm -G Ninja \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1201 \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build-rocm --target llama-server llama-cli llama-bench test-backend-ops -j $(nproc)
```

### รัน Qwen4-35B-A3B-TH (128K + Vision + DFlash2 + `kv_rows`)
```bash
export PATH="/opt/rocm/bin:$PATH"
export LLAMA_MOE_PREFETCH=2
export LLAMA_MOE_PREFETCH_MODE=host

./build-rocm/bin/llama-server \
  -m /models/qwen4-thai/ThinkingCap-Qwen4-35B-A3B-TH-IQ3_XXS-00001-of-00002.gguf \
  --mmproj /models/qwen4-thai/mmproj-ThinkingCap-Qwen4-35B-A3B-f16.gguf \
  -md /models/qwen4-thai/dflash2-Qwen4-35B-A3B-Q8_0.gguf \
  --host 127.0.0.1 --port 8081 \
  -c 131072 -np 1 -ngl 99 -ngld 99 -fa on --fit off \
  -b 2048 -ub 512 --cache-reuse 256 \
  -ctk q8_0 -ctv q8_0 \
  --moe-cache-mib 7680 --moe-cache-cpu-share 0.0 \
  -ot "per_layer_token_embd=CPU,blk\..*\.ffn_.*_exps=CPU" \
  --spec-type draft-dflash2 \
  --jinja --temp 0.6 --top-p 0.95 --presence-penalty 1.5 --no-warmup
```

### รัน Muse-Glimmer-1.5-30B-Ora-3.1bpw-TH (DFlash2)
```bash
./build-rocm/bin/llama-server \
  -m /models/muse-glimmer-thai/Muse-Glimmer-1.5-30B-Ora-3.1bpw-TH.gguf \
  -md /models/muse-glimmer-thai/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --host 127.0.0.1 --port 8081 \
  -ngl 999 -ngld 999 -fa on --fit off \
  -np 1 -c 16384 -b 1024 -ub 512 --cache-reuse 256 \
  -ctk q8_0 -ctv q8_0 \
  --spec-type draft-dflash --spec-draft-n-max 15 \
  --reasoning-effort low \
  --jinja --temp 0.6 --top-p 0.95 --presence-penalty 0.0 --no-warmup
```
