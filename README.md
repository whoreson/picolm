<p align="center">
  <img src="https://img.shields.io/badge/Language-C11-blue?style=flat-square" alt="C11">
  <img src="https://img.shields.io/badge/Binary_Size-~80KB-brightgreen?style=flat-square" alt="Binary Size">
  <img src="https://img.shields.io/badge/Runtime_RAM-45MB-orange?style=flat-square" alt="RAM">
  <img src="https://img.shields.io/badge/Dependencies-Zero-success?style=flat-square" alt="Zero Dependencies">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=flat-square" alt="MIT License">
  <img src="https://img.shields.io/badge/HTTP_Server-OpenAI_API-red?style=flat-square" alt="HTTP Server">
  <img src="https://img.shields.io/badge/Models-Qwen3%2CSmolLM%2CLlama-blue?style=flat-square" alt="Models">
</p>

<h1 align="center">PicoLM - But It's Actually Useful</h1>

![Almonds activation](almonds.png)

## For agentic use:

Check out the companion repo which provides a chat-completion endpoint:
https://github.com/whoreson/thelastjinja

## What's New

<table><tr><td><b>v1.0-rc4</b> ("Yura Kana")</td><td align="right"><img src="yura_kana.jpg" width="80" alt="Yura Kana"></td></tr></table>

Big enhancement of the GPU subsystems. For my lowly needs (SOLAR-10.7, llama-2 dense models, Qwen 3.6-27B on CUDA) I could finally switch away from braindead llama.cpp and its forks. Volta support has been contributed, and HIP also got (untested) enhancements. GBNF grammar support.

New model architectures
- DeepSeek V3 (deepseek2): full CPU forward pass with DoRA-style absorbed weights, MLA attention with KV compression, MoE with sigmoid router, token-tiled GEMM for absorb/vproj, flash-style blocked PFA prefill, split-KV decode attention, head-partitioned batched absorb/V, AVX2/AVX-512 vector expf for softmax.
- Amazon Ergo: full support for both antirez/ds4 and llama.cpp-converted GGUFs, batched prefill, batched expert routing, grouped routed-expert dispatch.
- Qwen4 (qwen4exp): CPU support for 35B-A3B (it's okay-ish for a 3B, but pretty much a waste of time and tokens) with batched prefill, HC mix/combine, ssm_prefill_layer integration.
- Granite/Ministral-3: architecture support + GPU attention-scale parity (PR#15).
- SenseNova-Loop v2: looped model. Simply wanted to see what it's all about. It's about... loops.

Quantization
- New formats: IQ1_M, IQ1_S with AVX2 GEMV and fused multi-column GEMM.
- IQ3_S: AVX2 vec_dot, SIMD decode-once R8 GEMM (r8t/r8v), enabled by default.
- IQ2_S: sign-expand fix, decode-once GEMM.
- IQ2_XXS: AVX-512 VNNI multi-column dot, vectorized group decode for R8 GEMM (AVX2 gather+shuffle).
- IQ3_XXS: AVX-512 VNNI multi-column dot (dpbusd/dpwssd), vec_dot_iq3_xxs_q8_k_cols fused multi-column, vectorized R8 group decode.
- R4/R8 interleaved: dequantize_row_ex for interleaved types, interleaved R4/R8 MoE GEMM fixes, float fallback for matmul_q8, row-aware addressing helpers.
- Multi-GEMM batch engine (bm): row-sliced table GEMMs for Q8_0/Q4_0/Q5_0/IQ4_NL/Q4_K, per-type runtime self-check, chunk-safety verification for every quant type, all quants chunk-safe.

GPU
- Volta (sm_70) tensor-core support: DP4A Q8_0 GEMM (V100 prefill 28 -> 156 tok/s), tensor-core Q8_0 prefill (156 -> 312 tok/s), tensor-core attention prefill (V100 2k 319 -> 954 tok/s), IQ6_K prefill (2.6 -> 790 tok/s), short-chunk optimizations (split-K matmul, HMMA for n_tokens>=2, 384-block decode splits).
- FA3 (FlashAttention-3) prefill: tensor-core P@V, 3.9x at 16k context, TQ3/TQ4 KV support, register-resident O, row-loop unrolled. All IQ* formats added to fp16 tensor-core GEMM (IQ1_S, IQ2_XXS/XS/S/K, IQ3_XXS/S/K, IQ4_XS/NL/K, IQ6_K).
- Decode GEMV: K-quant decode on GPUs without IMMA (warp-per-row Q4_K/Q5_K/Q6_K), Q2_K (SmolLM2 89 -> 247 tok/s), Q3_K (77 -> 220 tok/s), Q4_K (106 -> 209 tok/s), Q5_K/Q6_K, Q8_0 quantized GEMV, IQ6_K (12.9 -> 23.0 tok/s, ik_llama parity).
- Multi-tile Q5_K/Q6_K IMMA kernels (prefill re-read weights 27x), superblock-unrolled Q5_K, register-held xd and accumulators, fp16 tensor-core GEMM for Q5_K/Q6_K/Q8_0 prefill.
- Quantized KV (q8_0/q4_0) in Volta attention kernels, TQ3/TQ4 KV caches on GPU, FA3 supports TQ3/TQ4.
- GCN asm dp4a emulation for gfx900/909/90c + RDNA1, native IQ GEMV for gfx906 (HIP/MI50).
- -ngl CLI option for GPU layer offload (replaces PICOLM_NGL env var), NGL hybrid split safety.
- for low VRAM systems, -ngl 0 option streams each layer into VRAM for fast prefill.
- Restructured chunked SSM prefill (2 launches vs ~100), decode attention merge on one block per head, warp-per-key decode (V100 33 -> 51 tok/s).
- GPU dispatch logging for Vulkan, kv save on GPU, host-mirror watermark in backend, also doesn't eat the same system RAM for GPU KV cache anymore...

GBNF grammar constraint
- Complete rewrite: --grammar support, caller-owned scratch (no _Thread_local), portable timing (get_time_ms), dead state fails closed, OpenMP loop variable fixes, partial UTF-8 rejection fix, 4-byte UTF-8 support. Server honours grammar constraints on HTTP endpoints.

Server
- Rolling time-based checkpoint with tail eviction protection. You'll always have the most recent 2 checkpoints for rewinding, even during generation (based on elapsed time and not amount of tokens, as it should be), without fiddling with any options.
- Growable chat buffer (replaces unchecked strcat), KV cache mismatch debug helper, slot save/restore diagnostics, slot restore GPU KV upload for non-F16 caches.
- cache_prompt JSON field implementation, Qwen ChatML template for /v1/chat/completions.

CLI
- --prompt-file for prompts exceeding argv limits, --tokens bypasses tokenizer (works without -p), --benchmark-live per-layer timing during generation, --prefill-ubatch N for chunked CLI prefill.
- PICOLM_IGNORE_EOS / PICOLM_TOKPROF environment variables.
- -khad/-vhad refused with TQ3/TQ4 cache, -ctv q4_0 warning (it's shit), TQ3/TQ4 stride fix in checkpoint loading.

Sampler
- Unified parameter struct, repeat penalties, min_p sampling, top_k=0 no longer sorts full vocabulary.

Tools
- q4probe: logit/intermediate differencing against llama.cpp.
- cmp_engine.py: self-checking PicoLM-vs-ik logits comparison.
- mk_deepseek2_tiny.py: tiny-model oracle generator.
- qprobe: per-layer captures in batched prefill, GGUF arch name reporting.

Bug fixes
- HOTFIX: server never claims KV rows the forward pass never wrote (garbled tool calls fix).
- MoE SIMD overlap bug in scaling/reduction loops (CORRECTNESS, affects Qwen 3.x-4).
- SSM output projection reading wrong buffer (xb2_batch -> xb2_vd).
- GLM-5 KV cache save/restore for >4GB state blobs.
- Interleaved R4/R8 weights in matmul_q8 float fallback.
- ds2_build_kv_b heap overflow fix, dequantize_row_ex for R4/R8.
- GEMM_table nth clamp throttling small-batch prefill.
- Tokenizer silent truncation at embedded NUL bytes.
- 1-token prefill shortcut guard against partial NGL.
- GPU: clear m->gpu.active on CPU handover, stop mid-pipeline CPU escape from half-applied state, three SSM prefill kernels running at fraction of card, FA3 __half vs raw fp16 bits, w8 kernel silent launch failure, PROF_MAX_SLOTS undercounting.

## What all this is

The original PicoLM was a clever proof-of-concept: mmap a GGUF, stream layers through 45MB of RAM, call it a day. Noble effort, but it was missing basically everything you need to actually use an LLM. So [I](http://gabucino.hu) went in and added hundreds of commits across quantization acceleration, model support, HTTP server, GPU backends, and cross-platform fixes.

Since then, progress has been steady. The main goals are (beyond satisfying
curiosity on what Qwen-3.6-27B can and can't do):

- **First, portability.** The only good software is one that runs (and is tested) on everything from the last 50 years. PicoLM runs from 32-bit MS-DOS through Raspberry Pi, MIPS/OpenWRT, AMD ROCm (MI50 tested), Metal (if someone bothers), to RTX 4090 or DGX Spark.
- **Second, speed.** Compete with llama.cpp in as many areas as possible, achieve "self-hosting" of Qwen-3.6-27B with comparable speed. 100% emphasis on CPU and GPU optimizations. Reaching ik_llama.cpp speeds is impossible, of course, courtesy of 40k lines of matmul engine. Work needs to be done on prefill (prompt processing). As far as token generation is concerned, it's already there, and in some cases outpaces llama.cpp.
- **Third: model support.** Slopped and benchmaxxed 2023+ models aren't priorities, except Qwen 3.6-27B which is a first-tier model that PicoLM supports (both CPU and GPU, between Q1_0 and f16). Exceptions are made for small models like Gemma-3/4n and sorts, fitting the project profile. Fimbulvetr (SOLAR-10.7b finetune) is also tier 1, and Miqu-70B is known to work. Original Mistral Nemo is planned (needs tokenizer support), and DeepSeek V3-0325 is also on TODO, later versions not at all. Qwen MoE and SSM architecture in place, tested with Qwen 3.6-31B-A3B (which is a dumb model btw but whatever). And if someone finally leaks LaMDA...

PicoLM doesn't preload weights in RAM, therefore doesn't have a hard RAM requirement like llama.cpp. This has the disadvantage of not being able to reorder tensors to col-major, but this is the niche we're in. Support for transposing tensors on-disk (breaking file compatibility) is on the table. The `--prefault` option preloads all weights for faster first reply, when enough RAM is available.

In low-memory environments, to avoid weights needlessly being rotated round-robin to/from the RAM by the OS, PicoLM has a `--mem` option which does a `mlock()`/`VirtualLock()` on the most important weights (explicit MoE support too), keeping them in the RAM at all times, while only the rest is being streamed. Very measurable speed increase.

Per-layer activation heatmap, viewable over the built-in VNC server, with no speed loss. Looks cool. Also can enable/disable/reorder layers with the pointer, though the Basilisk probably won't be very approving of this. Think about the future, Eckhardt! More visualizations planned, even console ANSI.

## Who develops this

This was someone's Claude vibeslop originally, but I started to tinker with it and it grew. Now it's Qwen vibeslop. I'm Gabucino, member of the original MPlayer team from 25 years ago (which was very closely related to ffmpeg).

**What was added since the upstream baseline:**

| Category | Details |
|----------|---------|
| **Quantization** | Q8_0, Q4_K, Q4_0, Q4_1, Q2_K, Q3_K, Q5_K, Q6_K, Q8_K, Q4_0_8_8, Q4_0_4_8, Q4_0_4_4, Q1_0, Q2_0, F16, BF16, F32 |
| **SIMD: x86** | AVX-512/VNNI/AVX2/AVX/SSSE3/SSE (fp16x16, vec_dot, rmsnorm, RoPE, attention, all quants, SSM, sgemm) |
| **SIMD: ARM** | NEON (RoPE, FP16 HW convert, Q8_0/Q4_0/Q4_K/Q5_K/Q6_K/Q3_K/Q2_0/Q1_0 vec_dot, attention, SSM kernels), DotProd, i8mm (Q4_0_4_4, Q4_0_4_8, ARMv8.2+ SDOT) |
| **GPU** | CUDA/HIP IMMA Tensor Core GEMM (m16n8k32, W16 shared-memory staged), FA2 prefill, warp-group scalar attention, Split-K decode, device-native SSM/attention/RMSNorm/RoPE, all quants Q1_0..Q8_0, Metal SSM kernels |
| **Models** | Llama 1/2/3, GPT-2, Qwen2, Qwen3 (non-uniform head_dim), Qwen3.5/3.6 (SSM/Mamba hybrid), Gemma-3n (AltUp/Laurel) |
| **Scale** | Tested up to 70B parameters (miqu-70b) |
| **HTTP server** | OpenAI API (`/v1/completions`, `/v1/chat/completions`, `/v1/models`), llama.cpp-compatible (`/completion`, `/props`), `/tokenize`, `/detokenize`, `/health`, streaming, persistent model/KV cache |
| **Threading** | Persistent thread pool (gen-counter barrier), physical core auto-detect, big.LITTLE awareness, GQA grouped attention, tiled/blocked attention for prefill, batched GEMV |
| **Platform** | Linux (AVX-512/VNNI, ARM NEON, RISC-V), Windows 7-11 (SRWLOCK, MinGW, VirtualLock, `--mem`), Mac OS/X 10.4-10.6, MS-DOS, PPC/Altivec, Android, FreeBSD, OSF/1 Tru64, iPhoneOS |
| **KV cache** | F16, Q8_0, Q4_0, TQ4, TQ3, Walsh-Hadamard rotation (`-khad`/`-vhad`), persistent with prefix matching |
| **Misc** | 64KB FP16 lookup table, `--mem` mlock, `--prefault`, `--daemon`, `-pf` chat template, `--json` grammar, VNC visualization server, GGUF split-file loader, `sgemm` tiled GEMM |

**What it will never have**

- CMake
- Jinja
- CoC
- Rust
- JS
- 41%

---

```
                    +--------------------------------------------------+
   What goes        |         45 MB Runtime RAM                        |
   in RAM           |  +-----------+ +------------+ +---------------+  |
                    |  | Buffers   | | FP16 KV    | | Tokenizer     |  |
                    |  |  1.2 MB   | | Cache      | |   4.5 MB      |  |
                    |  |           | |  ~40 MB    | |               |  |
                    |  +-----------+ +------------+ +---------------+  |
                    +--------------------------------------------------+


                    +--------------------------------------------------+
   What stays       |             Model on Disk                        |
   on disk          |       (mmap - OS pages in layers                 |
   (via mmap)       |        as needed, ~1 at a time)                  |
                    +--------------------------------------------------+
```

## Past Releases

<table><tr><td><b>v1.0-rc3</b></td></tr></table>

PicoLM on standard attention models (llama 2 & Co., Mistral Nemo,
Fimbulvetr, you know, models with soul and of consequence) is <a
href="https://gabucino.hu/bench/v1.0-rc3/miqu-q4/">now faster on
CPU than ik_llama, on prefill, decode, and deep context attention itself</a> (!).
If you see another engine faster than this, let me know.

Mainline llama.cpp's sluggish tempo doesn't even apply, I usually don't even
measure it because it's just dismal and makes me feel vicarious
embarrassment. C++ bloatware developers are left in the dirt. (Qwen and
GLM still lags behind in prefill, but is world#1 in CPU decode.)

In 2 months of continuous development since rc2, I worked only on CPU
improvements (who can afford a GPU?..), although a last-minute CUDA fix by
DeepSeek (xie-xie) now finally enabled all other IMMA kernels besides Q8 and
Q6. But don't expect that much, the bit GPU enhancements will be done after
rc3.

Most of the development effort and time went into fast IQ* quantization
implementations and kernels. Some of the cope 1-bit and 2-bit tiers are only
barebones, don't embarrass yourself with those.

Recommended quantization levels for the best performance: Q8_0_R8, IQ6_K;
IQ4_NL and other mid-tier quants when needed.

PicoLM server is now feature-complete and bug-free even for agentic use.
The gigabytes of bugware string-parsing logic necessary for a
chat-completion endpoint will never be implemented in the server because it
simply does not belong here, a "thelastjinja" Python proxy was created which
supplements PicoLM and enables agentic work with any model: Qwen, GLM,
Spark. Development is performed by/on PicoLM itself.

New model architectures
- GLM-5 / GLM-5.3-Flash (glm5next): full CPU forward pass with mHC hyper-connections (Sinkhorn), KDA linear attention, absorbed NoPE-MLA and MoE (sigmoid+bias router, ungated shared expert). QWEN_PRETOK_GLM4 digit-grouping pretokenizer, GLM chat template.
- Spark-X2.5 (spark2_5): fused QKV, dual RoPE tables, head-wise sigmoid gate, GeGLU FFN, SWA; tokenizer matches llama.cpp byte-for-byte.
- GPTNeoX (Krake v2) and StableLM (Clio v1 Legacy): NovelAI's released models, somewhat falling into my purview. LayerNorm+bias, parallel residual, partial RoPE, GELU FFN.
- Qwen3.5/3.6: RoPE actually is NEOX-style half-split, not pairwise (IMROPE and NEOX produce the same rotation) -- a correctness fix for every Qwen3.5/3.6 release before this one.
- Generic recurrent-state checkpointing: --cache save/reload now covers MLA/KDA state, not only Qwen SSM.

GLM-5 performance (prefill and decode)
- Batched MoE dispatch (24 -> 2), expert-sorted batched prefill.
- Head-parallel KDA core and tail (150 -> 81 ms/token).
- Flash-style blocked MLA prefill (3.8x); MLA decode 19x faster at deep context; F16 shadow of the MLA latent cache (84 -> 52 ms at 7k context).
- Split-KV decode attention, MLA split-KV, int16 PV (vpdpwssd), batched dense-FFN prefill: all default-on now, each with an opt-out environment variable.

Quantization: i-quants and row-interleaved R4/R8 family
- New formats: IQ4_XS (type 23), IQ6_K (141), IQ4_K (139), IQ4_K_R4 (339), IQ3_K_R4 (338), Q4_K_R4 (212), IQ4_NL_R4 (220), Q6_K_R4, Q2_K_R4, Q8_K_R8, Q4_0_R8, IQ2_K, IQ3_K, IQ2_XXS/2_XS/1_S/3_S/2_S (standard GGUF IQ grid quants).
- sgemm split into per-type source files; "decode-once" R8 GEMM engine (AVX-512 VNNI + AVX2 + NEON): weight rows decoded once per column panel instead of per activation column, removing the LUT-decode bottleneck from long-context prefill.
- Row-aware addressing helpers (gguf_type_row_ptr etc.) after R4/R8 vec_dot silently read the wrong logical row for 3/4 (or 7/8) of all rows.
- IQ2_K/IQ3_K AVX2 decode-once rewrite; IQ2_XXS/XS/S AVX2 GEMV (8-35x); IQ6_K VNNI rewrite (1.5x); BF16 tiled GEMM for ARM NEON (there was none) + ARM bfdot activation panel.

Attention and SSM speed
- Tiled prefill attention: log2-domain softmax, lazy online-softmax rescale, AVX2/NEON vector exp2, tile/row-block skip, GQA-grouped task (4x fewer KV reads), quantized KV caches (q8_0/q4_0/tq3/tq4).
- SSM conv1d parallelized over channels (589 -> 324 ms), gated-norm parallelized over (token, v-head) (228 -> 15 ms, 14.7x), rolling conv1d history instead of per-token state shift.
- Vectorised GELU/SiLU: fixed a 3.5x scalar-activation bottleneck.
- AVX-512 RoPE cos/sin shuffle constant fix (wrong patterns).

Thread pool
- Spin-then-sleep barrier: 75x fewer context switches.
- Dynamic chunk claiming in matmul, nested-dispatch prevention, per-thread quant scratch, PICOLM_PIN thread affinity with cgroup-aware spin budget, narrow decode matmuls threaded (min_rows 256 -> 16), batched activation quantization once per matmul instead of once per work item.

GPU (CUDA, fixes only, HIP untested in this release but should work)
- Full IMMA kernel audit: Q4_0, Q4_1, Q2_K fixed; all 10 quant types now agree with the CPU bit-for-bit; every quant may use IMMA at decode (S=1).
- GPU/backend audit: Vulkan ignored rope_type; Metal and CUDA SSM assumed head_v_dim == d_state. GPT-2 CUDA garbage fixed (unuploaded attn_output handle). PICOLM_NGL partial offload now declines the pipeline instead of crashing; soft fallback to CPU when the GPU KV cache is declined (non-F16 cache).
- Per-layer CPU/GPU residual dumps under one switch (PICOLM_DBG_LAYER).

Server and CLI
- --steer L:N:DOSE neuron steering via ffn_down columns.
- --benchmark-live: per-layer timing during ordinary generation (works with --cache and real prompts, unlike --benchmark).
- --prefill-ubatch N: chunked CLI prefill with KV/SSM state preserved.
- --cache saves the full conversation including SSM checkpoints; GPU sync after --cache load.
- Server: growable heap recv buffer (was fixed 64 KB), stop-word text salvage (withheld tail flushed on EOS/length limit), GLM-5 checkpoint gating and off-by-one gen checkpoint fixes.

Platforms and build
- GitHub Actions CI: Linux x86 matrix + prefill smoke tests with cross-build output comparison (which I conveniently ignore ATM), Linux tests, macOS ARM64, Ubuntu ARM64 (NEON), Windows MinGW, Windows MSVC + MSVC SIMD-tier parity jobs.
- MSVC: full build (make msvc / msvc-gpu with SIMD autodetect), C11 atomics/pthread shim, PICOLM_VIZ enabled.
- WiiLinux PPC paired-singles intrinsics + big-endian GGUF corruption fix; Mac OS X Tiger (GCC 3.3) build; Termux aligned_alloc/pthread fixes; SVE mis-detection guard for clang -march=native on ARMv9.
- make help; 'all' is the default goal again.

Testing and tooling
- stories260K-stuffed.gguf (12 distinct tensor types, ~290 KB). ik_llama blatantly hangs on its own formats in this one, PicoLM runs it even in MS-DOS, cope
- stories260K-r4.gguf (7 interleaved types): every architecture in CI runs a test against real interleaved/quant-diverse models, plus a SIMD-vs-scalar differential check.
- Dummy-oracle model generator + end-to-end differential check (logit tolerance comparison against the reference).
- check-all + sanitizer targets; row-interleaved layout regression; test_quant orphaned suites revived.
- --list-tensors buffer sizing fix (silent truncation).

Visualization
- Reworked the theme: position-indexed activation grid, per-request reset with relative column indexing, rewind detection after ring wrap, bucket-specific scale calibration, auto-rederive when activations drift.

<table><tr><td><b>v1.0-rc2</b></td></tr></table>

- RoPE scaling: linear, YaRN, and LongRoPE methods. Pre-computed cos/sin tables modified per GGUF rope.scaling metadata (freq_scale, ext_factor, attn_factor, beta_fast/slow), enabling extended context beyond model defaults
- Sliding window attention (SWA), model-independent with unit tests
- Tokenizer rewritten: O(n^2) -> O(n log n) SPM via priority queue + hash table, UTF-8 fallback always splits on failed lookup
- IQ4_NL (GGUF type 20) full support: LUT-based non-linear 4-bit quantization with AVX512 VPERMD, AVX2 VPSHUFB, NEON vqtbl1q_u8 dequant, I8MM/AVX2/NEON int8 MAC matmul, Lloyd-Max 4-bit quantize
- Quantized tiled GEMM engine (C port of llama.cpp's TinyBLAS Q0): Q8_0/Q4_0/Q5_0 x Q8_0, AVX2 sign-trick+maddubs/dpbusd, AVX-512 VNNI, NEON I8MM/SDOT, dispatched from tensor.c matmul_batch at n_batch>=32
- NEON tiled GEMM for ARM Pi 4 (Cortex-A72, basic NEON only)
- AVX2/AVX1/SSSE3 SIMD paths for Q4_K tiled GEMM kernel
- NEON acceleration expanded: Q4_K, Q5_K, Q6_K, Q3_K, Q2_0, Q1_0 vec_dot and sgemm paths
- I8MM (ARM64) vec_dot for Q4_0, Q8_0, Q4_K using vmmlaq_s32; DotProd gemv for Q4_0_4_4/Q4_0_4_8 (1.3x vs Q4_0 on DGX Spark)
- Q4_0_4_4 (GGUF type 31, 4-row interleaved) and Q4_0_4_8 (type 32) full support with DotProd gemv and I8MM gemm
- Q6_0 (GGUF type 133) quantization support
- Q5_1 fast path via vec_dot_q5_1_q8_0 (NEON int8 MAC)
- Q4_K tiled GEMM kernel (AVX2, 1x4 tiles)
- BF16 GEMM kernels (bf16_f32 + bf16_bf16)
- Vulkan compute backend (preliminary, barely tested): push descriptors replacing descriptor rings, fused QKV/GU shaders with auto GCN1 detection, F16 KV-cache attention for prefill, batched RoPE, scoped barriers, KAVERI (PS4) compatibility
- GPT-2 GPU fully working on CUDA/HIP/Vulkan: fused QKV split, LayerNorm, GELU, activation quantization, KV cache fixes
- IQ4_NL GPU support: converted to Q8_0 at upload time for HIP compatibility
- Server: /slots/0 path for llama.cpp compatibility, return_progress for prefill progress, consolidated stop-word matching into stop_matcher_t, SIGPIPE guard, double-free fixes
- MSYS2 CUDA: hunger-msys-direct Makefile target for SSH builds with nvcc+cl.exe
- OSF/1 Tru64 UNIX (DEC Alpha) compilation support
- iPhoneOS 1 (ARMv6, LLVM-GCC 4.0.1) build and runtime support
- Big-endian BE swap: IQ4_NL support added, warning for unsupported tensor types
- Cross-platform packed struct macros (__PICO_PACKED) for MSVC/LLVM-GCC compatibility
- PICOLM_SGEMM=0 env var to disable tiled GEMM
- GPU: PICOLM_NO_IMMA flag to disable IMMA kernels, PICOLM_F32KV env var to guard F32KV attention
- CUDA/HIP: Q6_K native IMMA fully working (qh byte extraction, offset, high-nibble masking all fixed)
- CUDA/HIP: Q4_K IMMA dispatched but BROKEN for S>=16 (use PICOLM_NO_IMMA=1)
- Gemma-3n: KV cache reuse fixed for non-KV layers, SWA RoPE tables wired into layer loop
- gaussian_topk std: reverted to ddof=1 matching llama.cpp
- Server default --checkpoint-max to 3 in --server mode, --slot-save-path to .
- --benchmark-ctx honors thread count and truncates prompt
- Fix: stale .o files causing 0-token prompt, log warning on oversized prompt rejection in server
- Fix: HIP decode broken since GPU merge for O<256 or head_dim<16
- Fix: Q5_0 GEMM on AVX2/AVX-512 (wrong qh bit position + missing offset)
- Fix: Q4_0_8_8 LUT byte order + disabled broken GEMM with vec_dot fallback
- Fix: GPU tensor upload for SSM models (Qwen3.6)
- Fix: Vulkan RMSNorm push constant bug on RADV, descriptor set aliasing, quantize shader shared memory race
- Fix: PICOLM_NGL partial GPU offload correctness on Windows WDDM
- Fix: GPT-2 GPU prefill segfault, fused QKV split, LayerNorm Vulkan support
- Fix: Vulkan KAVERI multi-ubatch prefill corruption workaround, D2H/H2D hang
- Fix: Vulkan fused QKV/GU shader local_size_x and Q8 block stride bugs
- Fix: Vulkan KV cache D2H sync, coherent GPU inference, fence checks, ring wraparound
- Fix: Vulkan KV cache flush via backend-agnostic picolm_gpu_kv_flush_to_cpu()
- Fix: Vulkan activation quantization rounding matches CPU/CUDA/HIP
- Fix: Vulkan gracefully rejects unsupported quantization types on GPU
- Remove dead matmul_dual_batch path and orphaned tensor_prof.c
- Don't dump full help on unknown option

### v1.0-rc1 ("Yura Kana")

    GPU architecture rewrite: device-native pipeline replacing the old D2H/H2D
    matmul crutch. IMMA Tensor Core kernels for all quant types, FlashAttention-2
    tensor core prefill, warp-group scalar attention, Split-K decode attention,
    GPU-resident KV cache and output projection, device-native SSM batched kernels,
    FFN rewrite with 2.6x GPU speedup. GPT-2 and Gemma-3n model support completed.
    Cross-platform: MS-DOS (DJGPP), MSYS2 CUDA, Vulkan (pre-alpha).

    358 commits since beta2.

    GPU: Device-Native Pipeline Rewrite
      IMMA Tensor Core kernels: Q8_0, Q6_K, Q4_0, Q4_1, Q1_0 fully working
      IMMA K-quants (Q5_K, Q4_K, Q3_K, Q2_K): kernels implemented but buggy
        for S=64 prompts; use PICOLM_NO_IMMA=1 to fall back to Q8_0
      FlashAttention-2 tensor core prefill kernel (FA2_TILE_K=16)
      Warp-group scalar attention (new default, shared-memory staged IMMA W16
        gives +17% on small context)
      Split-K decode attention (flash-decoding pattern)
      GPU-resident KV cache (F32->F16 pack on store, F16 read on attention)
      GPU-resident output projection (no D2H for decode logits)
      Device-native RMSNorm, RoPE, elementwise ops (silu_mul, sigmoid_mul)
      Device-native SSM batched kernels: conv1d, l2norm, vecdot, gated_norm,
        head_permute, expert_mlp, recurrence (chunked), output projection
      GPU-pipelined prefill path (model_forward_prefill_gpu): fused
        RMSNorm+Quantize+QKV IMMA, two-tier batching
      FFN rewrite: Q8_0 tiled matmul, 2.6x faster on GPU
      MoE models: GPU tensor upload works on CUDA; HIP/ROCm falls back to
        CPU SSM matmul (not yet supported on HIP)
      Metal: SSM kernels and FFN fused into single command buffer

    Quantization: IMMA K-Quant Kernels and Fixes
      Q6_K IMMA: native upload + IMMA working (qh byte extraction, offset,
        high-nibble masking all fixed)
      Q3_K IMMA: native upload + IMMA working (hmask bit cycling 1<<(chunk*4+group),
        hmask pointer wb+sub*16 shared across chunks, dequant scale unpack fix)
      Q5_K IMMA: qh bit position fix (2*group+sub, not 2+2*group)
      Q2_K IMMA: min-correction separate sq0a/sq0b sums per activation half,
        dequant shift formula (group/2)*2
      Q4_K IMMA: dispatched but BROKEN for S>=16 (garbage output, per-tile
        values look correct but systematic error compounds across layers)
      Shfl broadcast fix: added gpuShflSync after gpuShflDownSync reduce for
        all K-quant IMMA kernels (threads 1-3 had partial sums)
      PICOLM_NO_IMMA env var: disables all IMMA kernels, falls back to Q8_0
      PICOLM_FORCE_F32_MATMUL: forces scalar path for all quant types
      Q4_0_4_4/Q4_0_4_8: ARM DotProd gemv (1.3x vs Q4_0 on DGX Spark)
      Q4_0_4_8 I8MM gemm: correct but 2x slower than DotProd (not used)

    Model Architecture: GPT-2 and Gemma-3n
      GPT-2: full architecture support with batched prefill and native tokenizer
        (3 bugs fixed: wrong output on x86 due to layout/sign issues)
      Gemma-3n: AltUp (alternate embeddings) and Laurel (low-rank attention
        enrichment) completed. SWA RoPE tables (freq_base=10000), per-layer
        SWA/global frequency selection. F32 GELU option (PICOLM_GELU_F32).
        KV cache reuse fixed for non-KV layers (SWA reuses last SWA, global
        reuses last global). Tokenization matches llama.cpp (16 tokens verified).
        No SWA support in GPU path yet.
      Qwen3.5/3.6: SSM hybrid fully working on GPU (8 attn + 24 SSM layers)
      MoE: expert_mlp GPU kernel, tensor upload works on CUDA only

    SIMD & CPU Performance
      NEON acceleration for Q4_0, Q4_K, Q5_K, Q6_K, Q3_K, Q2_0, Q1_0 vec_dot
      AVX2/AVX/SSSE3 SIMD paths for Q2_K and Q4_K
        Q4_K SSE3: 3.3x vs scalar
      AVX-512/VNNI: Q8_0 vec_dot, rmsnorm, softmax, rope, elemwise_mul,
        vec_add, attention V accumulation, quantize_row_q8_0
      sgemm tiled GEMM engine for F16/F32 matmuls
      Big.LITTLE thread awareness
      gaussian_topk std: reverted to ddof=1 (1/(n-1)) matching llama.cpp

    Platform & Build
      MS-DOS (DJGPP): -O2 on K6/2-450 (fastest), -ffast-math, DPMI memory diag
      MSYS2 CUDA: hunger-msys-direct Makefile target for SSH builds with
        nvcc+cl.exe (no .bat files, direct compilation from bash)
      Vulkan: K-quant support, elementwise shader, Q2_K/Q3_K dequant
      FreeBSD: full support
      Android, Raspberry Pi, PPC/Altivec: full support
      Auto-detect SIMD level, enable AVX2/AVX512 by default
      Makefile SIMD detection fixed for mingw

    KV Cache
      TurboQuant TQ4 KV cache (TQ3 does not work yet)
      Deterministic sign randomization for Walsh-Hadamard transform
      GQA full-row KV cache layout for quantized types
      Persistent KV cache with prefix matching

    Server & CLI
      --benchmark-ctx context scaling benchmark
      --gpu-diff kernel diff test
      --benchmark outputs to stdout, accepts optional iteration count
      --list-tensors works before model path
      --list-kv multiline output fix
      -pf option: auto-apply chat Gemma/ChatML/Alpaca template
      --prefault preload all weights for deterministic timing
      --mem mlock most important weights (MoE-aware)
      PICOLM_GPU_PATH env var for CUDA device selection
      VNC visualization server: live activation heatmap, layer skip/reorder
      GGUF split-file loader

### v1.0-beta2

    KV cache v4 with token sequences and streamed SSM I/O, Q2_K/Q6_K/Q3_K
    SIMD acceleration, Metal SSM kernels, Walsh-Hadamard KV cache rotation,
    and embedded VNC visualization server.

    132 commits since beta1.

    KV Cache v4: Persistence with Token Sequences and SSM
      Slot files now embed the token sequence alongside KV cache data,
        enabling full state save/restore without re-tokenizing the prompt
      Streamed SSM I/O: SSM state checkpoints saved/restored within slot files
      Server-side slot management with per-request isolation
      KV layer mapping for mixed SSM/attention models (ordinal tracking)
      kvcache_load() returns malloc'd token array for caller to free

    Quantization: Q2_K, Q6_K, Q3_K SIMD Fast Paths
      Q2_K: vec_dot_q2_K_q8_K with NEON SIMD (vmull_s8 + vpaddlq_s16)
        RPi 4: 2-5x speedup on cached layers, 200ms -> 109-170ms/layer
      Q6_K: vec_dot_q6_K_q8_K with AVX2/AVX/AVX-512 SIMD paths
        27B gen: 2.3 tok/s (was 0.3, now ~90% of Q8_0)
      Q3_K: vec_dot_q3_K_q8_K ported from llama.cpp (AVX2/AVX/scalar)
        Q3_K_S 27B gen: 2.7 tok/s (was 0.6, 4.5x speedup)
      Q5_K: vec_dot_q5_K_q8_K added, scale field bug fixed (dm vs d)
      Q4_0: GGUF nibble layout corrected (first/second-half pairing)
      Q4_0_8_8: parallelized batched matmul, closing 2x prefill gap on AVX2

    KV Cache: Walsh-Hadamard Rotation and Layout Refactor
      Walsh-Hadamard transform before quantization (-khad/-vhad flags)
      Reduces outlier impact on Q4_0 block scales, dot products preserved
      Q8_0 and Q4_0 KV cache quantization fixed (-ctk/-ctv options)
      GQA full-row KV cache layout for quantized types

    SSM: Correctness, Speed, GPU Support
      Batched SSM prefill is now the default (was --ssm-batched)
      --ssm-chunk-size N: configurable chunk size (was compile-time CS=64)
      AVX2, AVX1/FMA, and NEON SSM kernels for per-token + chunked recurrence
      Critical fix: veff/sq transpose bug in all SIMD SSM kernels
      Critical fix: dot product double-count in SSM kernels
      Qwen tokenizer fix: symbol runs kept together (backticks)

    Metal Backend: SSM Kernels and Performance
      SSM vecdot (alpha/beta) + DeltaNet recurrence kernels on GPU
      Multi-output GEMV for Q4_K/Q6_K matmuls
      FFN fused into single GPU command buffer
      GPU profiling (PICOLM_GPU_PROFILE=1)

    CUDA/HIP: Infrastructure and Fixes
      Q8_0xQ8_0 GPU matmul matching CPU path exactly
      F16/BF16 GPU support, Q4_K device dequant
      ROCm: auto-detect path/arch, guard WMMA for < 6.4
      Windows CUDA build target (make hunger)

    Server: Features and Critical Bug Fixes
      Stop word support on /v1/completions (two-phase: full match + partial prefix)
      Prefill cancellation on client disconnect (all endpoints, all layer types)
      KV cache corruption when prompt fully cached (2nd identical request)
      SSE [DONE] unterminated message, dangling model_name pointer (UAF)
      Final timing chunk missing content field (llama.vim crash)
      max_tokens accepted as alias for n_predict on /completion

    Build & Platform
      Auto-detect SIMD level, enable AVX2/AVX512 by default
      Makefile SIMD detection fixed for mingw
      -mf16c conditional on actual CPU F16C support
      SSSE3, AVX1 compatibility fixes (sumf declaration, fmadd fusion)

    VNC Visualization Server
      Live activation heatmap via embedded RFB 3.3 VNC protocol
      X axis = token index (time), Y axis = layer index
      Per-layer bucket-RMS of residual stream, normalized with adaptive color
      Dynamic layer skipping via mouse click, drag-and-drop layer permutation
      Wired into server mode; zero-cost when no client connected

    Tokenizer & Correctness
      Unescape all whitespace markers (U+2581, U+0100) in tokenizer_decode()
      V-cache OOB in tiled attention (GQA ratio 8, 513+ prompt tokens)
      fp16 SIMD tail overflow in tiled attention (ASan-catchable)
      Q2_K NEON double-consumption segfault fix

    Developer Tooling
      --benchmark mode: per-layer timing, ETA, and I/O stats
      --list-tensors works before model path, Q1_0/Q2_0 type names fixed

    Incoming Soon
      GBNF grammar support: full PEG parser replacing the JSON-only grammar.
        Arbitrary .gbnf files via --grammar flag, Unicode character classes,
        server-side grammar constraints on /v1/completions. ~1000-1500 lines.
      RoPE scaling: linear, YaRN, and longrope methods. Pre-computed cos/sin
        tables modified per the GGUF rope.scaling metadata (freq_scale,
        ext_factor, attn_factor, beta_fast/slow). Enables extended context.
      Gemma 3 Next (gemma3n): AltUp (alternate embeddings) and Laurel
        (low-rank attention enrichment) architecture. Per-layer token
        embeddings, sliding window attention patterns, Q/K norm, FFN post-norm.
      Refactored GPU acceleration

### v1.0-beta1

    SSM state checkpointing for Mamba-based models, Qwen3.6 special token
    handling, and the /slots monitoring endpoint.

    Ten commits since alpha2, adding support for state checkpointing in hybrid
    SSM/Transformer models, fixing Qwen3.6 tokenizer special token visibility,
    and porting to big-endian and legacy platforms.

    SSM State Checkpointing (Qwen3.5/3.6, Mamba models)
      Model-level API: model_ssm_snapshot_size(), model_ssm_state_save(),
        model_ssm_state_restore(), model_ssm_state_reset() in model.h/model.c.
        Captures and restores the full SSM state vector at any KV cache position.
      Server-side checkpoint management:
        Interval-based checkpoints during prefill (--checkpoint-every-nt, default 256)
        Interval-based checkpoints during generation (--checkpoint-every-nt-gen, default 64)
        Tail checkpoint (--checkpoint-tail-offset, default 5)
        End-of-prompt checkpoint (always, when enabled)
        Variance-based eviction when at capacity (minimizes gap variance)
      Integrated into prefix-match logic: on partial KV cache reuse, restores
        the closest SSM checkpoint and reprocesses the delta tokens. Without
        this, SSM models produce garbled output after cache reuse.
      CLI options: --checkpoint-max, --checkpoint-every-nt, --checkpoint-every-nt-gen,
        --checkpoint-tail-offset. Max defaults to 0 (disabled).
      Snapshot size: ~50 MB for Qwen3.5-4B, proportional to hidden_dim * n_ssm_states.

    Tokenizer: Special Token Visibility
      qwen_tokenize_decode2(): add add_special parameter. By default, BOS and
        EOS tokens produce empty output (hidden), but all other control and
        user-defined tokens (thinking tags, tool_call tags, FIM tokens, push/pop
        markers, etc.) are now printed with their raw vocab bytes. This allows
        client harnesses to detect and parse model-generated tag structure.
      Stop word matching fix: streaming /completion responses no longer leak
        the stop token's decoded content in the final SSE chunk when a stop
        word is matched.

    Server Endpoints
      GET /slots and GET /v1/slots: llama.cpp-compatible slot state endpoint.
        Returns a JSON array with one slot object (id=0) containing n_ctx,
        is_processing, params (defaults), and next_token state.

    Debugging
      PICOLM_DBG_TOKEN=1 env var: prints token ID and decoded text for every
        generated token to stderr. Useful for diagnosing tokenizer issues.

    Porting & Build
      Big-endian PPC support for GGUF model loading (byte-swap headers,
        tensor shapes, and GGUF scalar values)
      Altivec SIMD: PPC G4 support for rmsnorm and F16/F32 byte swap
      Mac OS X 10.6 Snow Leopard (Core 2 Duo, GCC 4.2.1) port
      GCC 15: eliminate all compilation warnings (AVX-512, fread, misc)

### v1.0-alpha2

    Q1_0 and Q2_0 extreme quantization support with full SIMD acceleration.

    Nine commits since alpha1, focusing on making the lowest-precision quant types
    (1-bit and 2-bit per weight) correct and fast across all supported architectures.

    Quantization: Q1_0 and Q2_0 (GGUF types 41/42)
      Q1_0 (128 values per 18-byte block, 1-bit sign + FP16 scale):
        AVX-512: VNNI via Q8_0 delegation
        AVX2: bytes_from_bits_32 bit expansion + maddubs_epi16 int8 MAC
        AVX/SSSE3: 128-bit pshufb bit expansion + maddubs
        NEON: table-based sign mask expansion + vpaddlq_s8
        Scalar: sign-flip accumulation
      Q2_0 (128 values per 34-byte block, 2-bit values + FP16 scale):
        AVX-512-VNNI: dpbusd unpack (2x gen speedup vs scalar)
        AVX2/AVX/SSSE3: scalar fallback (VNNI required for SIMD)
        NEON: vqtbl1q_u8 unpack + vmull_s8 wide multiply
        Scalar: shift-and-mask 2-bit unpack
      matmul() and matmul_dual_batch(): Q8_0 activation pre-quantization,
        matching the approach already used for Q4_0/Q4_K/Q8_0. This enables the
        int8 MAC kernels instead of scalar dequantize-per-element.
      vec_dot_q*_f32: inline Q8_0 delegation allows SSM alpha/beta paths to
        benefit from SIMD (AVX2 for Q1_0, VNNI for Q2_0).
      Benchmark (Qwen3.6-27B, AVX-512 host):
        Q2_0: 1.1 -> 2.2 tok/s gen (2x), 0.5 -> 1.2 tok/s prefill
        Q1_0: 2.0 -> 2.5 tok/s prefill, 1.8 -> 2.2 tok/s gen
        Memory: 230 MB (Q2_0) vs 3.1 GB (Q8_0)

    Bugfixes
      Q1_0 bit expansion: fixed AVX and SSSE3 paths that incorrectly used
        _mm_shufflelo_epi16 to extract bytes 2-3 of a 32-bit sign value
        (word indices 2-3 were always zero, corrupting sign masks for bits 16-31).

    CLI & Build
      Tokenization timing prints around tokenizer load and encode stages.
      PICOLM_EXIT_AFTER_TOKENIZE env var for benchmarking without forward pass.
      Windows: include <time.h> in _WIN32 block (fixes missing clock_t),
        add -lws2_32 to Makefile LDFLAGS (fixes server mode with MinGW/GCC).

### v1.0-alpha1

    From proof-of-concept to production inference engine. 143 commits, zero new
    dependencies.

    The original PicoLM was a clever demonstration: mmap a GGUF, stream one layer
    at a time, ~45MB RAM. It was missing everything needed for real-world use.
    This release adds the missing pieces across 143 commits, transforming it from
    a demo into a serious, multi-architecture inference engine that supports models
    up to 70B parameters, multiple model families (Llama, Qwen2/3, Qwen3.5/3.6 SSM),
    a full HTTP server, and SIMD acceleration on x86 and ARM.

    Quantization Support (was scalar-only, now fully accelerated)
      Q8_0:      AVX-512 (VNNI), AVX2, SSE4.1, NEON - pre-converted delta path, int8 MAC
      Q4_K:      AVX2, AVX, SSE2, NEON - multi-block scales, AVX-512 VNNI
      Q4_0:      AVX2, AVX, SSE2, NEON - activation quantization + int8 MAC
      Q4_1:      Scalar - full dequantize + vec_dot support
      Q4_0_8_8:  AVX2 - interleaved 8-row batched format
      Q4_0_4_4:  ARM DotProd - interleaved 4-row batched format (ARMv8.2+ SDOT)
      Q2_K-Q8_K: Scalar - K-quants via generic dequantize + vec_dot
      Q1_0/Q2_0: AVX2 (Q1_0), Scalar (Q2_0) - extreme quantization (1-2 bits/weight)
      F16/BF16:  AVX-512/AVX/NEON - full precision paths
      64KB FP16 lookup table replaces arithmetic fp16->fp32, ~4x faster on non-F16C

    Model Architecture Support
      Llama 1/2/3 (including all Qwen2 derivatives)
      Qwen3 (non-uniform head_dim, pairwise RoPE)
      Qwen3.5/3.6 (SSM/Mamba hybrid, interleaved Q+gate, v-head reordering,
        Gemma-style RMSNorm, rope_dim, MTP detection)
      Up to 70B parameters tested (miq-70b, Mistral-derived Llama architecture)
      MAX_LAYERS increased from 64 to 128

    SIMD & Performance
      AVX-512: VNNI integer MAC, fp16x16>fp32 conversion, vec_dot, rmsnorm, RoPE,
        attention Q*K and V-accumulation
      AVX2: Full Q8_0/Q4_K/Q4_0/Q4_0_8_8/Q1_0 int8 MAC paths
      AVX/SSE2: Q8_0/Q4_K paths, attention FMA
      ARM NEON: RoPE, FP16 HW conversion, Q8_0 int8 MAC, attention Q*K and V-accumulation
      ARM DotProd: Q4_0_4_4 interleaved format (vdotq_laneq_s32, ARMv8.2+)
      Persistent thread pool (generation-counter barrier, zero thread churn)
      Physical core count auto-detection (avoids hyperthreading overhead)
      Tiled/blocked attention for prefill (online softmax, F16 KV cache)
      Batched GEMV for prefill (activation quantization, per-token parallelization)
      GQA grouped attention (kv_mul heads share one KV scan)

    HTTP Server (OpenAI API Compatible)
      /v1/completions, /v1/chat/completions (OpenAI-compatible)
      /completion (llama.cpp-compatible, stop words, grammar, timings)
      /v1/models, /props, /health
      /tokenize, /detokenize
      Streaming responses with chunked transfer encoding
      Persistent model loading (model stays in memory across requests)
      KV cache reuse with prompt prefix matching (skip prefill on overlapping prompts)
        - SSM models: KV cache reuse supported but rewinding not yet (requires checkpointing)
      Client disconnect detection (abort prefill/generation on disconnect)
      --daemon mode, --prefault for deterministic prefill timing
      --mem option to mlock() layer weights in RAM

    Platform & Compatibility
      Linux: Full support, AVX-512/VNNI, ARM NEON, RISC-V
      Windows: SRWLOCK+CONDITION_VARIABLE thread pool, VirtualLock privilege acquisition,
        MinGW/ucrt64 support, --mem with working set quota
      Quantized KV cache: F16 (default), Q8_0 (53% of F16 memory), Q4_0 (34% of F16 memory)

    What's Not Here Yet
      GPU backend (HIP/CUDA infrastructure exists, not functional)
      SSM KV cache rewinding (checkpointing for Qwen3.5/3.6 mid-prompt truncation)
      Full batched GEMM kernels for AVX2 (currently uses GEMV)

## Inference Supported By

Hunger and A'rpi/MPlayer

## Patrons

a Lajos

## License

MIT License. See [LICENSE](LICENSE) for details.
