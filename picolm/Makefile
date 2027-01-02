
# ============================================================================
# ---- help ------------------------------------------------------------------
# Hand-maintained on purpose. A generated list (grep for '^target:') picks up
# .o rules, test binaries and one-off scratch targets, and carries no *intent*
# -- which target to actually use, and why. If you add a user-facing target,
# add a line below; if you remove one, remove its line.
# ============================================================================
.PHONY: help
help:
	@echo "PicoLM -- build targets"
	@echo ""
	@echo "  Default:"
	@echo "    make                Build for this host (gcc/clang, SIMD autodetected)"
	@echo "    make clean          Remove build products"
	@echo ""
	@echo "  Windows / MSVC (works from a plain CMD prompt, no MSYS2 needed):"
	@echo "    make msvc           C-only, SIMD autodetected from the CPU (cached)"
	@echo "    make msvc-gpu       + CUDA backend (nvcc/toolkit autodetected)"
	@echo "    make msvc-viz       + embedded VNC viewer (like 'make viz')"
	@echo "    make msvc-gpu-viz   + CUDA and VNC together"
	@echo "    make msvc-bench-gpu KV-streaming micro-benchmarks (CPU attention + CPU<->GPU hand-off); msvc-bench = CPU only"
	@echo "    make msvc-selftest  Check the toolchain/SIMD/CUDA environment only"
	@echo "    make msvc-selftest-gpu"
	@echo "    make msvc-clean     Forget the cached CPU probe"
	@echo "    make msvc SIMD=avx2 Force a tier: avx512 | avx2 | avx | sse2"
	@echo ""
	@echo "  Legacy Windows targets (deprecated, delegate to msvc/msvc-gpu):"
	@echo "    make hunger             -> make msvc-gpu"
	@echo "    make hunger-nogpu       -> make msvc"
	@echo "    make hunger-msys-direct -> make msvc"
	@echo ""
	@echo "  Other platforms:"
	@echo "    make dos            MS-DOS / DJGPP (requires the djgpp cross toolchain)"
	@echo "    make dos-clean      Clean DOS build products"
	@echo "    make mac106         Intel Mac, OS X 10.6 style flags"
	@echo "    make ppc            PowerPC G3/G4 (OS X Tiger), Altivec"
	@echo "    make wii            PowerPC 750 paired-singles (WiiLinux)"
	@echo "    make iphoneos1      iOS 1.x, armv6 (legacy ARM)"
	@echo "    make pi             Raspberry Pi (ARM, NEON)"
	@echo "    make pi-arm32       32-bit ARM build"
	@echo "    make osf            Digital Unix / Tru64 (OSF1) on Alpha"
	@echo ""
	@echo "  GPU backends:"
	@echo "    make cuda           NVIDIA CUDA (Linux/macOS; on Windows use msvc-gpu)"
	@echo "    make hip            AMD HIP"
	@echo "    make metal          Apple Metal"
	@echo "    make vulkan         Vulkan compute"
	@echo "    make vulkan-shaders Rebuild Vulkan SPIR-V shaders only"
	@echo "    make gpu-clean-objs Remove GPU backend objects"
	@echo ""
	@echo "  SIMD-variant builds (isolation/debugging):"
	@echo "    make scalar         No SIMD at all (portable reference path)"
	@echo "    make sse2 sse3 avx avx2 x86"
	@echo ""
	@echo "  Testing and correctness:"
	@echo "    make check-all          Run the full test suite"
	@echo "    make check-all-san      Same under sanitizers"
	@echo "    make check-simd-diff    Cross-SIMD-tier differential comparison"
	@echo "    make check-oracle       Compare against a reference implementation"
	@echo "    make check-quant        Quantisation round-trip checks"
	@echo ""
	@echo "  Misc:"
	@echo "    make viz            Build the visualiser"
	@echo "    make debug          Debug build (-O0 -g)"
	@echo "    make asan           AddressSanitizer build"
	@echo ""
	@echo "  Common variables: SIMD=, PREFIX=, MODEL_DIR=, CC=, WARN=1"

CC      ?= gcc
CXX     ?= g++

# ---- Compiler detection ----
# -Wduplicated-cond, -Wduplicated-branches and -Wformat-truncation are
# GCC-only. Clang (incl. Apple Clang, and the `gcc` shim on macOS which is
# really clang) doesn't recognize them and emits a -Wunknown-warning-option
# note per file per flag -- 39 spurious lines across the 13 C TUs. Gate them so
# the warning stream stays trustworthy under both compilers.
_is_clang = $(shell echo | $(CC) -E -dM - 2>/dev/null | grep -c '__clang__')
ifeq ($(call _is_clang),1)
WARN_GCC_ONLY =
else
WARN_GCC_ONLY = -Wduplicated-cond -Wduplicated-branches -Wformat-truncation
endif

# ---- Strict warning flags (opt-in, not default) ----
# These catch real bugs but are too noisy for routine builds (600+ warnings
# across 13 TUs, mostly -Wsign-conversion and -Wdouble-promotion on benign
# int-to-size_t / float-to-double conversions). Enable with make WARN=1 or
# for ad-hoc audits: make native WARN=1
CFLAGS_STRICT = -Wshadow -Wdouble-promotion -Wimplicit-fallthrough -Wconversion -Wmisleading-indentation $(WARN_GCC_ONLY) -Wfloat-conversion -Wsign-conversion -Wcast-qual -Wformat-nonliteral

# Apple Clang doesn't support -fopenmp. Detect Darwin and strip it.
# Also: _GNU_SOURCE alone doesn't enable POSIX symbols on macOS;
# _DARWIN_C_SOURCE is needed (e.g. for signal(), fork(), etc.).
ifeq ($(shell uname -s 2>/dev/null),Darwin)
OPENMP_FLAGS =
DARWIN_FLAGS = -D_DARWIN_C_SOURCE
else
OPENMP_FLAGS = -fopenmp
DARWIN_FLAGS =
endif

# tools/q4probe holds the logit/intermediate differencing harness.
# Each source file that needs it includes "tools/q4probe/qprobe.h" explicitly.
CFLAGS  ?= -O3 -g -std=c11 -D_GNU_SOURCE $(DARWIN_FLAGS) -Wall -Wextra -Wpedantic -fno-common $(OPENMP_FLAGS) -DPICOLM_SERVER
LDFLAGS = -lm -lpthread $(OPENMP_FLAGS)

# Windows needs ws2_32 for server mode
ifeq ($(OS),Windows_NT)
LDFLAGS += -lws2_32
# Do NOT set SHELL := cmd.exe. On MSYS/MinGW, $(shell ...) pipe chains
# (echo | gcc -E -dM - | grep -c '__AVX2__') fail when SHELL is cmd.exe
# because MinGW gcc.exe cannot write stdout through a cmd.exe pipe to an
# MSYS binary like grep. MSYS sh.exe handles these pipes correctly.
# rm -f from MSYS works fine on Windows for cleaning .o files.
endif

RM = rm -f

# FreeBSD 8.4: system ld (2.15) doesn't support -plugin; use BFD
ifeq ($(shell uname -s 2>/dev/null),FreeBSD)
LDFLAGS += -fuse-ld=bfd
endif

# Source files and corresponding .o files
# model.c has been split into modular files
MODEL_SRCS = model_core.c model_recurrent_state.c model_dsv41_state.c model_attention.c model_moe.c model_gemma3n.c model_gemma4.c model_glm5.c model_deepseek2.c model_deepseek41.c model_sensenova.c model_qwen4.c qprobe_picolm.c model_ergo.c model_ssm.c model_kv_cache.c model_gguf.c model_hieronymus.c model_daughter.c model_falconh1.c model_muse_glimmer.c
SGEMM_SRCS = sgemm.c sgemm_q0_neon_fast.c sgemm_q2_k_r4_neon.c sgemm_iq4nl_neon_fast.c sgemm_k_q8k_neon_fast.c sgemm_q2_k_neon.c sgemm_k_q8k_neon.c sgemm_q4_0x8.c sgemm_q4i_0x8.c sgemm_q4_0_r8.c sgemm_q8_0_r8.c sgemm_q8_k_r8.c sgemm_q8_k_r8_neon.c sgemm_iq2_k.c sgemm_iq2_k_r4.c sgemm_iq3_k.c sgemm_iq3_k_r4.c sgemm_iq4_k.c sgemm_iq4_nl_r4.c sgemm_q4_k_r4.c sgemm_q6_k_r4.c sgemm_iq6_k.c sgemm_iq4_xs.c sgemm_iq5_k.c
SRCS    = picolm.c $(MODEL_SRCS) steer.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) tokenizer.c qwen_tokenize.c sampler.c grammar.c gbnf.c cJSON.c server.c csafetensors.c json.c safetensors.c spec_ngram.c
OBJS    = $(SRCS:.c=.o)
TARGET  = picolm

# VIZ support (adds viz.c when PICOLM_VIZ is defined)
VIZ_SRCS = viz.c
VIZ_OBJS = $(VIZ_SRCS:.c=.o)

# GPU backend
HIPFLAGS ?= -O3 -std=c++11 -fPIC -fPIE
HIP_LIBS = -lamdhip64
GPU_OBJS =

# GPU host .cu sources (split into modular files)
GPU_SRCS = backend_gpu_kernels.cu backend_gpu_host_core.cu backend_gpu_host_ssm.cu backend_gpu_host_misc.cu
GPU_CUH  = backend_kv_watermark.h backend_gpu_ssm_chunk2.cuh backend_gpu_common.cuh backend_gpu_dequant.cuh backend_gpu_kernels.cuh backend_gpu_attn_fa3.cuh backend_gpu_gemm_f16.cuh backend_gpu_mma.cuh

PREFIX  ?= /usr/local
MODEL_DIR ?= /opt/picolm/models

# ---- Auto-detect SIMD level from compiler flags ----
# These define PICOLM_* macros that gate the optimized code paths.
# Detection cascades: AVX-512 > AVX2 > AVX > SSE3 > SSE2 (first match wins).
# When -march=native is used, the compiler defines __AVX512F__, __AVX2__, etc.

_have_avx512 = $(shell echo | $(CC) -E -dM $(1) - 2>/dev/null | grep -c '__AVX512F__')
_have_avx2   = $(shell echo | $(CC) -E -dM $(1) - 2>/dev/null | grep -c '__AVX2__')
_have_avx    = $(shell echo | $(CC) -E -dM $(1) - 2>/dev/null | grep -c '__AVX__')
_have_sse3   = $(shell echo | $(CC) -E -dM $(1) - 2>/dev/null | grep -c '__SSSE3__')
_have_sse2   = $(shell echo | $(CC) -E -dM $(1) - 2>/dev/null | grep -c '__SSE2__')
_have_fma    = $(shell echo | $(CC) -E -dM $(1) - 2>/dev/null | grep -c '__FMA__')
_have_f16c   = $(shell echo | $(CC) -E -dM $(1) - 2>/dev/null | grep -c '__F16C__')
_have_neon   = $(shell echo | $(CC) -E -dM $(1) - 2>/dev/null | grep -c 'define __ARM_NEON ')
_have_i8mm   = $(shell echo | $(CC) -E -dM $(1) - 2>/dev/null | grep -c '__ARM_FEATURE_MATMUL_INT8')

# --- AArch64 native-CPU workaround -----------------------------------------
# Termux/Android clang 21 maps -march=native for these ARMv9.2 phone SoCs to
# "generic +v9.2a", which enables SVE/SVE2 even though Cortex-A520/A720 do not
# implement SVE.  The resulting binary SIGILLs on its very first vector loop.
# If the compiler claims SVE but the host CPU does not advertise it, fall back
# to the NEON/DOTPROD/I8MM feature set that PicoLM's ARM kernels actually use.
# Keep this Linux-only: the probe relies on /proc/cpuinfo.
_host_os     := $(shell uname -s 2>/dev/null)
_native_sve  := $(shell echo | $(CC) -E -dM -march=native - 2>/dev/null | grep -c '__ARM_FEATURE_SVE ')
ifeq ($(_host_os),Linux)
  _host_sve    := $(shell grep -qwi sve /proc/cpuinfo 2>/dev/null && echo 1)
  _arm_i8mm    := $(shell grep -qwi i8mm /proc/cpuinfo 2>/dev/null && echo 1)
  _arm_bf16    := $(shell grep -qwi bf16 /proc/cpuinfo 2>/dev/null && echo 1)
  _arm_fp16    := $(shell grep -Eqwi 'fphp|asimdhp' /proc/cpuinfo 2>/dev/null && echo 1)
  _arm_dotprod := $(shell grep -Eqwi 'dotprod|asimddp' /proc/cpuinfo 2>/dev/null && echo 1)
else
  _host_sve    := native
endif
ifeq ($(filter 1,$(_native_sve)),1)
  ifeq ($(_host_sve),)
    _arm_base := $(if $(_arm_i8mm),armv8.6-a,$(if $(_arm_dotprod),armv8.2-a,armv8-a))
    # +fp16 is what makes __ARM_FEATURE_FP16_VECTOR_ARITHMETIC (and therefore the
    # NEON sgemm_f16_f16 kernel) compile at all. Every ARMv8.2+ core has it, but
    # it is NOT implied by +bf16/+i8mm, so it has to be listed.
    NATIVE_MARCH := -march=$(_arm_base)$(if $(_arm_dotprod),+dotprod,)$(if $(_arm_i8mm),+i8mm,)$(if $(_arm_bf16),+bf16,)$(if $(_arm_fp16),+fp16,)
    $(info NOTE: -march=native requested SVE on a CPU without SVE; using $(NATIVE_MARCH))
  else
    NATIVE_MARCH := -march=native
  endif
else
  NATIVE_MARCH := -march=native
endif

# Pick the highest SIMD level and emit the right -DPICOLM_* preprocessor defines.
# Cascading if/elif/else: only the first (highest) matching level is emitted.
simd_defines_for = $(strip \
  $(if $(filter 1,$(call _have_avx512,$(1))),\
    -DPICOLM_AVX512 -DPICOLM_AVX2 -DPICOLM_AVX -DPICOLM_SSSE3 -DPICOLM_SSE3 -DPICOLM_SSE2 -DPICOLM_FMA,\
    $(if $(filter 1,$(call _have_avx2,$(1))),\
      -DPICOLM_AVX2 -DPICOLM_AVX -DPICOLM_SSSE3 -DPICOLM_SSE3 -DPICOLM_SSE2 -DPICOLM_FMA,\
      $(if $(filter 1,$(call _have_avx,$(1))),\
        -DPICOLM_AVX -DPICOLM_SSSE3 -DPICOLM_SSE3 -DPICOLM_SSE2 $(if $(filter 1,$(call _have_fma,$(1))),-DPICOLM_FMA,),\
        $(if $(filter 1,$(call _have_sse3,$(1))),\
          -DPICOLM_SSE3 -DPICOLM_SSE2,\
          $(if $(filter 1,$(call _have_sse2,$(1))),\
            -DPICOLM_SSE2,\
            ))))))

# Emit the right -m* compiler flags for the detected SIMD level.
# Used alongside -march=native to ensure inline intrinsics compile correctly
# (mingw sometimes needs explicit feature flags).
# Note: F16C is NOT implied by AVX. Bulldozer/Piledriver have AVX without F16C.
# We detect F16C separately and only add -mf16c when the CPU actually supports it.
# The $(1) argument is -march=native, so _have_f16c checks the actual CPU.
f16c_flag = $(if $(filter 1,$(call _have_f16c,$(1))),-mf16c,)
simd_flags_for = $(strip \
  $(if $(filter 1,$(call _have_avx512,$(1))),\
    -mavx512f -mavx512vl -mavx512vnni $(call f16c_flag,$(1)) -mbmi2 -mfma,\
    $(if $(filter 1,$(call _have_avx2,$(1))),\
      -mavx2 -mfma $(call f16c_flag,$(1)) -mbmi2,\
      $(if $(filter 1,$(call _have_avx,$(1))),\
        -mavx $(if $(filter 1,$(call _have_fma,$(1))),-mfma,) $(call f16c_flag,$(1)),\
        $(if $(filter 1,$(call _have_sse3,$(1))),\
          -mssse3 -mpopcnt,\
          )))))

# --- Default target: build with NATIVE_MARCH + auto-detected SIMD ---
# IMPORTANT: DO NOT run "make picolm" directly. Use "make" or "make all".
# "make picolm" bypasses the SIMD-enriched CFLAGS and produces a broken binary.
# Only trap at top-level (MAKELEVEL=0), not in recursive sub-makes.
ifeq ($(MAKELEVEL),0)
ifeq (picolm,$(MAKECMDGOALS))
  $(error Do not run 'make picolm' directly. Use 'make' or 'make all' to build with proper SIMD flags)
endif
endif

.DEFAULT_GOAL := all
.PHONY: all
all:
	$(MAKE) $(TARGET) CFLAGS="$(CFLAGS) $(NATIVE_MARCH) $(call simd_flags_for,$(NATIVE_MARCH)) $(call simd_defines_for,$(NATIVE_MARCH)) $(if $(filter 1,$(call _have_neon,$(NATIVE_MARCH))),-DPICOLM_NEON,) $(if $(filter 1,$(call _have_i8mm,$(NATIVE_MARCH))),-DPICOLM_I8MM,)"

# --- Native build: NATIVE_MARCH with auto-detected SIMD defines ---
native:
	$(MAKE) $(TARGET) CFLAGS="$(CFLAGS) $(NATIVE_MARCH) $(call simd_flags_for,$(NATIVE_MARCH)) $(call simd_defines_for,$(NATIVE_MARCH)) $(if $(filter 1,$(call _have_neon,$(NATIVE_MARCH))),-DPICOLM_NEON,) $(if $(filter 1,$(call _have_i8mm,$(NATIVE_MARCH))),-DPICOLM_I8MM,)"

# --- VIZ build: native with embedded VNC visualization server ---
# Remove affected .o files so the sub-make recompiles with -DPICOLM_VIZ.
# After model.c was split into modular files, we must also clean the model
# modules that contain #ifdef PICOLM_VIZ blocks (viz_push_layer calls).
# Uses $(RM) (Make built-in, defaults to `rm -f`) for cross-platform safety.
.PHONY: viz-clean-objs
viz-clean-objs:
	-$(RM) model.o picolm.o server.o model_core.o model_ssm.o model_attention.o model_gemma3n.o model_sensenova.o model_qwen4.o model_deepseek41.o model_glm5.o model_deepseek2.o model_ergo.o model_moe.o qprobe_picolm.o model_falconh1.o model_muse_glimmer.o

viz: viz-clean-objs
	$(MAKE) $(TARGET) CFLAGS="$(CFLAGS) $(NATIVE_MARCH) $(call simd_flags_for,$(NATIVE_MARCH)) $(call simd_defines_for,$(NATIVE_MARCH)) $(if $(filter 1,$(call _have_neon,$(NATIVE_MARCH))),-DPICOLM_NEON,) $(if $(filter 1,$(call _have_i8mm,$(NATIVE_MARCH))),-DPICOLM_I8MM,) -DPICOLM_VIZ=1 -DPICOLM_SERVER" OBJS="$(OBJS) viz.o"

# --- x86-64 default: -march=native + GPU disabled, safe fallback ---
x86: sse2

# --- No SIMD (scalar fallback, portable to any architecture) ---
scalar: CFLAGS += -mno-sse2 -mno-avx
scalar: $(TARGET)

# --- x86-64 with SSE2 only ---
sse2:
	$(MAKE) $(TARGET) CFLAGS="$(CFLAGS) -msse2 -DPICOLM_SSE2"

# --- x86-64 with SSE2+SSE3+SSSE3 (covers AMD Phenom/Athlon and similar without AVX) ---
sse3:
	$(MAKE) $(TARGET) CFLAGS="$(CFLAGS) -msse2 -msse3 -mssse3 -mpopcnt -DPICOLM_SSE3 -DPICOLM_SSSE3 -DPICOLM_SSE2"

# --- x86-64 with AVX (Sandy Bridge and newer Intel; Bulldozer and newer AMD) ---
avx:
	$(MAKE) $(TARGET) CFLAGS="$(CFLAGS) -mavx -mf16c -mpopcnt $(if $(filter 1,$(call _have_fma,$(NATIVE_MARCH))),-mfma -DPICOLM_FMA,) -DPICOLM_AVX -DPICOLM_SSE2 -DPICOLM_SSE3 -DPICOLM_SSSE3"

# --- x86-64 with AVX2 (Haswell and newer Intel; Excavator and newer AMD) ---
avx2:
	$(MAKE) $(TARGET) CFLAGS="$(CFLAGS) -mavx2 -mfma -mpopcnt -mf16c -DPICOLM_AVX2 -DPICOLM_FMA -DPICOLM_AVX -DPICOLM_SSSE3 -DPICOLM_SSE3 -DPICOLM_SSE2"

# --- Persistent thread pool (WIP, for development) ---
threadpool:
	$(MAKE) $(TARGET) CFLAGS="$(CFLAGS) $(NATIVE_MARCH) $(call simd_defines_for,$(NATIVE_MARCH)) -DPICOLM_USE_PER_MATMUL_THREAD=0"

# --- Link ---
$(TARGET): $(OBJS) $(GPU_OBJS)
ifeq ($(OSF1_LINK),1)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(GPU_LIBS)
else
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) $(GPU_LIBS) -lstdc++
endif

# Every header the C objects can include. A change to any of them must
# rebuild every object, because the per-object prerequisite lists below
# are only a convenience: they cannot be exhaustive (transitive includes,
# and they have repeatedly missed headers -- e.g. server.o had none).
# The wildcard is re-evaluated on every make invocation, so a newly
# added .h is picked up automatically; a deleted one simply drops out.
# (Compiler-generated .d files were considered and rejected: the
# explicit-recipe rules below and the recursive $(MAKE) invocations
# make -MMD fragile here, and a header list cannot go stale.)
ALL_HEADERS := $(wildcard *.h compat/*.h tools/q4probe/*.h)

# --- Compile each .c to .o independently ---
%.o: %.c $(ALL_HEADERS)
	$(CC) $(CFLAGS) -c -o $@ $<

# Header dependencies
picolm.o: picolm.c quant.h tensor.h model.h tokenizer.h sampler.h grammar.h steer.h
steer.o: steer.c steer.h model.h quant.h
viz.o:  viz.c  viz.h
model_core.o:   model_core.c  model.h quant.h tensor.h model_internal.h steer.h
model_gguf.o:   model_gguf.c  model.h quant.h tensor.h model_internal.h
model_attention.o: model_attention.c  model.h quant.h tensor.h model_internal.h
model_moe.o:    model_moe.c  model.h quant.h tensor.h model_internal.h
model_gemma3n.o: model_gemma3n.c  model.h quant.h tensor.h model_internal.h
model_muse_glimmer.o: model_muse_glimmer.c  model.h quant.h tensor.h model_internal.h tools/q4probe/qprobe.h
model_hieronymus.o: model_hieronymus.c  model.h quant.h tensor.h model_internal.h
model_daughter.o: model_daughter.c  model.h quant.h tensor.h model_internal.h
model_gemma4.o: model_gemma4.c model_gemma4.h model.h quant.h tensor.h model_internal.h
model_glm5.o: model_glm5.c  model.h quant.h tensor.h model_internal.h
model_deepseek2.o: model_deepseek2.c  model.h quant.h tensor.h model_internal.h
model_deepseek41.o: model_deepseek41.c  model.h quant.h tensor.h model_internal.h tools/q4probe/qprobe.h $(ALL_HEADERS)
	$(CC) $(CFLAGS) -c -o model_deepseek41.o model_deepseek41.c
model_sensenova.o: model_sensenova.c  model.h quant.h tensor.h model_internal.h
model_qwen4.o: model_qwen4.c  model.h quant.h tensor.h model_internal.h tools/q4probe/qprobe.h $(ALL_HEADERS)
	$(CC) $(CFLAGS) -c -o model_qwen4.o model_qwen4.c
qprobe_picolm.o: tools/q4probe/qprobe_picolm.c tools/q4probe/qprobe.h $(ALL_HEADERS)
	$(CC) $(CFLAGS) -c -o qprobe_picolm.o tools/q4probe/qprobe_picolm.c
model_ergo.o: model_ergo.c  model.h quant.h tensor.h model_internal.h
model_ssm.o:    model_ssm.c  model.h quant.h tensor.h model_internal.h
model_kv_cache.o: model_kv_cache.c  model.h quant.h tensor.h model_internal.h
tensor.o: tensor.c tensor.h quant.h model.h
quant.o:  quant.c  quant.h
sgemm.o:  sgemm.c  sgemm.h quant.h
tokenizer.o: tokenizer.c tokenizer.h
sampler.o: sampler.c sampler.h
grammar.o: grammar.c grammar.h
gbnf.o:   gbnf.c   gbnf.h

# --- Static build for single-binary deployment ---
# Uses SSE2 (not -march=native) so the binary runs on any x86-64, not just the build machine.
static:
	$(MAKE) $(TARGET) CFLAGS="$(CFLAGS) -msse2 -DPICOLM_SSE2" LDFLAGS="$(LDFLAGS) -static"

# --- Pi 3/4/5 (ARM with NEON SIMD) ---
# -mfpu=neon-vfpv4 needed on 32-bit ARM (Pi 3). 64-bit ARM ignores it, so
# we detect the target arch at build time.
pi:
	@pi_arch=$$($(CC) -dumpmachine); \
	neon_flags="-march=armv8-a+simd -DPICOLM_NEON"; \
	case "$$pi_arch" in *armv7*) neon_flags="$$neon_flags -mfpu=neon-vfpv4";; esac; \
	echo "  PI_ARCH $$pi_arch"; \
	$(MAKE) $(TARGET) CFLAGS="$(CFLAGS) $$neon_flags"

# --- Pi Zero / Pi 1 (32-bit ARM) ---
pi-arm32: CC = arm-linux-gnueabihf-gcc
pi-arm32:
	$(MAKE) $(TARGET) CC=arm-linux-gnueabihf-gcc CFLAGS="$(CFLAGS) -march=armv6 -mfpu=vfp"

# --- Cross-compile for Pi64 from platforms (e.g. x86) ---
cross-pi: CC = aarch64-linux-gnu-gcc
cross-pi:
	$(MAKE) $(TARGET) CC=aarch64-linux-gnu-gcc CFLAGS="$(CFLAGS) -march=armv8-a+simd -DPICOLM_NEON" LDFLAGS="$(LDFLAGS) -static"

# --- RISC-V (Sipeed LicheeRV, etc.) ---
riscv: CC = riscv64-linux-gnu-gcc
riscv: $(TARGET)

# --- Cross-compile for RISC-V from platforms (e.g. x86) ---
cross-riscv: CC = riscv64-linux-gnu-gcc
cross-riscv: $(TARGET)

# --- Mac OS X 10.4 Tiger (PowerPC G4, GCC 4.0.1, Altivec) ---
# Requires: gcc -maltivec, OSSwapInt* from libkern/OSByteOrder.h
# No OpenMP, no C11, no static linking, no libstdc++
ppc:
	$(MAKE) $(TARGET) CFLAGS="-O2 -g -std=c99 -D_DARWIN_C_SOURCE -D_GNU_SOURCE -Wall" LDFLAGS="-lm"

# PowerPC 750-class (Broadway/WiiLinux): paired-singles intrinsics
wii:
	$(MAKE) $(TARGET) CFLAGS="-O2 -g -std=c99 -D_GNU_SOURCE -Wall -mcpu=750 -mhard-float -mpaired -DPICOLM_PS" LDFLAGS="-lm"

iphoneos1:
	$(MAKE) $(TARGET) CC=/usr/local/arm-apple-darwin-ios1/bin/arm-apple-darwin-gcc CFLAGS="-O2 -g -std=c99 -D_DARWIN_C_SOURCE -D_GNU_SOURCE -Wall -arch armv6" LDFLAGS="-lm"

# --- OSF/1 Tru64 UNIX (DEC Alpha, GCC 3.3.6) ---
# Scalar only. compat/ has portable snprintf + fmaf/atoll/roundf/memlk stubs.
osf: compat/snprintf_portable.o compat/snprintf_osf1_supplement.o
	$(MAKE) $(TARGET) CFLAGS="-O2 -g -std=c99 -D_DARWIN_C_SOURCE -D_GNU_SOURCE -mieee" LDFLAGS="-lm -lc_r -lpthread" OBJS="$(OBJS) compat/snprintf_portable.o compat/snprintf_osf1_supplement.o" OSF1_LINK=1

compat/snprintf_portable.o: compat/snprintf_portable_src.c compat/osf1_compat.h
	$(CC) -O2 -g -std=c99 -D_DARWIN_C_SOURCE -D_GNU_SOURCE -DUSE_SNPRINTF -DHAVE_SNPRINTF -DPREFER_PORTABLE_SNPRINTF -c -o $@ $<

compat/snprintf_osf1_supplement.o: compat/snprintf_osf1_supplement.c compat/osf1_compat.h
	$(CC) -O2 -g -std=c99 -D_DARWIN_C_SOURCE -D_GNU_SOURCE -c -o $@ $<

# --- Mac OS X 10.6 Snow Leopard (Core 2 Duo, GCC 4.2.1, SSE4.1) ---
# GCC 4.2: no -march=native, no -std=c11, no -Wpedantic, no <immintrin.h>
# SSE3 intrinsics are broken in GCC 4.2's <emmintrin.h>; SSSE3+SSE4.1 work
# via individual headers. __thread not supported.
mac106:
	$(MAKE) $(TARGET) CFLAGS="-O2 -g -std=c99 -D_GNU_SOURCE -Wall -msse4.1 -mssse3 -msse2 -DPICOLM_SSE2" LDFLAGS="-lm -lpthread -fopenmp"

# --- Debug build ---
debug:
	$(MAKE) $(TARGET) CFLAGS="-std=c11 -D_GNU_SOURCE -Wall -Wextra -Wpedantic -g -O0"

# --- Install ---
install: $(TARGET)
	install -d $(DESTDIR)$(PREFIX)/bin
	install -m 755 $(TARGET) $(DESTDIR)$(PREFIX)/bin/
	@echo "Installed $(TARGET) to $(DESTDIR)$(PREFIX)/bin/"

# --- Download default model ---
model:
	@mkdir -p $(MODEL_DIR)
	@if [ ! -f "$(MODEL_DIR)/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf" ]; then \
	 echo "Downloading TinyLlama 1.1B Q4_K_M (638 MB)..."; \
	 curl -L -o "$(MODEL_DIR)/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf" \
	 "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"; \
	 echo "Done."; \
	else \
	 echo "Model already exists at $(MODEL_DIR)/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"; \
	fi

clean:
	-$(RM) $(TARGET) $(TARGET).exe $(OBJS) $(VIZ_OBJS) backend_metal.o backend_vulkan.o
	-$(RM) $(GPU_SRCS:%.cu=%-hip.o) $(GPU_SRCS:%.cu=%-cuda.o) $(CUDA_ONLY_SRCS:%.cu=%-cuda.o) backend_gpu.dlink.o
	-$(RM) shaders/*.spv
	-$(RM) test_swa test_swa.exe test_quant test_attn_tiled test_attn_tiled.exe test_attn_diff test_attn_diff.exe
	-$(RM) tests/test_glm5_ops tests/test_glm5_ops.exe test_glm5_dsa test_glm5_snapshot
	-$(RM) check_r4_gemv check_iq3xxs_r4 check_iq_gemv

# --- GLM-5 operator unit tests (standalone, no model file needed) ---
# Re-derives hc_pre / KDA / conv1d / MoE-router with plain scalar code and
# checks the algebraic invariants. Catches formula and indexing bugs without
# needing the oracle.
.PHONY: test-glm5-ops
test-glm5-ops: tests/test_glm5_ops
	./tests/test_glm5_ops

tests/test_glm5_ops: tests/test_glm5_ops.c
	$(CC) -std=c11 -O2 -g -D_GNU_SOURCE -Wall -Wextra -o $@ $< -lm

# DSV4.1 recurrent-state checkpoint round-trip. Guards the class of bug where
# an architecture with a compressor is treated as "plain KV, so positional, so
# nothing to snapshot": after a server-side rollback the compressor ring then
# still holds tokens that were discarded, and every later compressed row is
# pooled against the future.
.PHONY: check-dsv41-state
check-dsv41-state: tests/test_dsv41_recurrent
	./tests/test_dsv41_recurrent

tests/test_dsv41_recurrent: tests/test_dsv41_recurrent.c model_dsv41_state.c model_internal.h model.h
	$(CC) -std=c11 -O2 -g -D_GNU_SOURCE -Wall -Wextra -I. -o $@ \
	    tests/test_dsv41_recurrent.c model_dsv41_state.c -lm

.PHONY: asan
asan:
	$(MAKE) $(TARGET) CFLAGS="-fsanitize=address -g -O2 $(NATIVE_MARCH) $(call simd_defines_for,$(NATIVE_MARCH)) -std=c11 -D_GNU_SOURCE -Wall -Wextra -Wpedantic -fopenmp -Itools/q4probe -DPICOLM_SERVER" LDFLAGS="-lm -lpthread -fopenmp -fsanitize=address"

# check-all under ASan+UBSan. The bug classes seen most often in this codebase
# are out-of-bounds writes into scratch buffers carved from one malloc and
# signed-overflow / misaligned-store UB in the quantisation paths -- note that a
# plain heap overflow IS caught here but an overrun into a *sibling* region of
# the same allocation is not (see TODO(stride-invariants) in model_core.c); this
# target still catches the first kind and all the UB.
# ASAN_OPTIONS/UBSAN_OPTIONS are exported so the sub-make's children inherit
# them. detect_leaks=0 because the daemon paths (server, mmap'd model) leak by
# design at exit and would mask a real failure.
SAN_FLAGS = -fsanitize=address,undefined -fno-omit-frame-pointer -g -O1
.PHONY: check-all-san
check-all-san:
	$(MAKE) clean
	ASAN_OPTIONS=detect_leaks=0 \
	UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
	$(MAKE) check-all -j1 CC=$(CC) \
	  TEST_NATIVE_CFLAGS="$(CFLAGS) $(NATIVE_MARCH) $(call simd_flags_for,$(NATIVE_MARCH)) $(call simd_defines_for,$(NATIVE_MARCH)) -std=c11 -D_GNU_SOURCE -fopenmp $(SAN_FLAGS)"
	@echo ""
	@echo "=== check-all-san: clean under ASan+UBSan (leaks not checked) ===" 

# --- Force recompile of GPU-dependent C objects ---
# These objects contain #ifdef PICOLM_GPU code; when building GPU targets
# alongside a prior native build, Make won't recompile them because
# CFLAGS is a variable, not a prerequisite. Remove them so the sub-make
# with -DPICOLM_GPU=1 rebuilds them from scratch.
.PHONY: gpu-clean-objs
gpu-clean-objs:
	-$(RM) model.o tensor.o quant.o picolm.o
	-$(RM) model_core.o model_attention.o model_moe.o model_gemma3n.o model_gemma4.o model_glm5.o model_deepseek2.o model_sensenova.o model_qwen4.o model_ssm.o model_kv_cache.o model_gguf.o

# --- ROCm/HIP GPU backend ---

# Auto-detect ROCm root. Strategy:
#   1. If rocminfo is in PATH, derive its parent/../ (e.g. /usr/bin/rocminfo -> /usr, /opt/rocm/bin/rocminfo -> /opt/rocm).
#   2. Scan well-known locations for a working rocminfo.
# Override with ROCM_ROOT=/path/to/rocm if needed.
ROCM_ROOT := $(shell \
  r=$$(command -v rocminfo 2>/dev/null); \
  if [ -n "$$r" ]; then dirname "$$(dirname "$$r")"; \
  else \
    for d in /opt/rocm /opt/rocm-6.3.3 /opt/rocm-6.2.4 /opt/rocm-6.2 /opt/rocm-6.1 /opt/rocm-5.7 /usr/lib/rocm /usr; do \
      if [ -x "$$d/bin/rocminfo" ]; then echo "$$d"; break; fi; \
    done; \
  fi)
ifeq ($(ROCM_ROOT),)
ROCM_ROOT := /opt/rocm
endif

ROCM_LIB ?= $(ROCM_ROOT)/lib
HIPCC    ?= $(ROCM_ROOT)/bin/hipcc

# Auto-detect GPU architecture via rocminfo, fall back to gfx906.
# rocminfo outputs lines like "Name:                    gfx906" for each GPU.
HIP_ARCH := $(shell $(ROCM_ROOT)/bin/rocminfo 2>/dev/null | grep 'Name:' | grep 'gfx' | head -1 | awk '{print $$2}')
ifeq ($(HIP_ARCH),)
HIP_ARCH := gfx906
endif

# HIP target architecture.
#   Auto-detected via rocminfo when possible. Override with HIP_ARCH=gfx940 etc.
#   Options: gfx906/908 (RDNA2/3, no WMMA), gfx940/941/942 (CDNA2+, WMMA)

# HIP: compile each GPU host .cu independently
HIP_OBJS := $(GPU_SRCS:%.cu=%-hip.o)

.PHONY: hip
hip: $(HIP_OBJS) gpu-clean-objs
	$(MAKE) $(TARGET) CFLAGS="$(CFLAGS) $(NATIVE_MARCH) $(call simd_defines_for,$(NATIVE_MARCH)) -DPICOLM_GPU=1 -DPICOLM_HIP=1" GPU_OBJS="$(HIP_OBJS)" GPU_LIBS="-L$(ROCM_LIB) -lamdhip64 -lstdc++ -Wl,-rpath,$(ROCM_LIB)"

$(HIP_OBJS): %-hip.o: %.cu $(GPU_CUH) backend_gpu.h quant.h
	$(HIPCC) $(HIPFLAGS) --offload-arch=$(HIP_ARCH) -DPICOLM_GPU=1 -DPICOLM_SSM_WARP_KERNEL_VALIDATED -DPICOLM_SSM_CHUNKED_GPU_VALIDATED -c -o $@ $< -I.

# --- CUDA (NVIDIA) GPU backend ---
NVCC      ?= nvcc
CUDA_INC  ?= /usr/local/cuda/include
CUDA_LIB  ?= /usr/local/cuda/lib64

# CUDA target architecture(s).
#   Single arch (thin binary):   CUDA_ARCH=sm_121
#   Multiple archs (fat binary): CUDA_ARCHS="sm_70 sm_80 sm_121"
#   Default: sm_70 (Volta+; sufficient for WMMA Tensor Cores)
#   GPU compute capabilities:
#     sm_70 Volta, sm_75 Turing, sm_80 Ampere, sm_86/89 Ampere/Ada,
#     sm_90 Hopper, sm_121 Blackwell (GB10)
CUDA_ARCH ?= sm_70
CUDA_ARCHS = $(CUDA_ARCH)

# Build -gencode flags from CUDA_ARCHS
CUDA_GENCODE := $(foreach arch,$(CUDA_ARCHS),-gencode arch=compute_$(subst sm_,,$(arch)),code=$(arch))

CUDAFLAGS   ?= -O3 --fmad=false -std=c++11 -Xcompiler="-fPIC"

# CUBLAS=1: Volta prefill (the fp16 dense GEMM after dequantisation) runs through
# cublasGemmEx instead of picolm's own tensor-core kernel. Links libcublas.
CUBLAS ?= 0
ifeq ($(CUBLAS),1)
CUDA_CUBLAS_DEFS = -DPICOLM_CUBLAS=1
CUDA_CUBLAS_LIBS = -lcublas
endif

# CUDA: compile each GPU host .cu independently
# Gemma 4 kernels use WMMA (CUDA only; HIP builds run Gemma 4 on the CPU)
CUDA_ONLY_SRCS = backend_gpu_gemma4.cu
CUDA_OBJS := $(GPU_SRCS:%.cu=%-cuda.o) $(CUDA_ONLY_SRCS:%.cu=%-cuda.o)

# TODO(ci): none of the three GPU checks below runs in CI. GitHub's hosted
# runners have no GPU and this workflow has no CUDA job (see
# .github/workflows/ci.yml), so they are manual targets on a CUDA box only.
# They check exactly the properties their commits claim -- DP4A bit-exactness
# against the tiled kernel, Volta HMMA attention against the scalar kernel, and
# the warp decode attention against the split kernel -- so they are worth
# running before touching those paths, and worth wiring into a GPU-enabled
# runner if one is ever available.
#
# GPU check: the DP4A Q8_0 GEMM must match the tiled kernel bit for bit.
test-q8-gemm-gpu: tests/test_q8_gemm_gpu.cu backend_gpu_kernels-cuda.o
	$(NVCC) $(CUDAFLAGS) $(CUDA_GENCODE) -DPICOLM_GPU=1 -o test_q8_gemm_gpu $^ -I. $(CUDA_CUBLAS_LIBS)

# GPU check: GLM-5 KDA prefill tail (picolm_gpu_glm5_kda_tail) against a C reference.
test-glm5-kda-gpu: tests/test_glm5_kda_gpu.cu $(CUDA_OBJS)
	$(NVCC) $(CUDAFLAGS) $(CUDA_GENCODE) -DPICOLM_GPU=1 -DPICOLM_CUDA=1 -o test_glm5_kda_gpu $^ -I. -lcudart

# GPU check: Volta tensor-core attention agrees with the scalar kernel.
test-attn-hmma-gpu: tests/test_attn_hmma_gpu.cu backend_gpu_kernels-cuda.o
	$(NVCC) $(CUDAFLAGS) $(CUDA_GENCODE) -DPICOLM_GPU=1 -o test_attn_hmma_gpu $^ -I. $(CUDA_CUBLAS_LIBS)

# GPU check: FA3 (register-resident O, head_dim 256) agrees with the scalar warpgrp kernel.
# Randomised check of the GPU KV host-mirror watermark (backend_kv_watermark.h), the exact logic the
# backend runs: prefill / decode / rewind / decode-replay / bulk upload / clear / overflow, host == device
# after every sync. `./test_kv_watermark --old` runs the previous model-level logic and must FAIL.
.PHONY: test-sampler-dry
test-sampler-dry: tests/test_sampler_dry.c sampler.c sampler.h
	$(CC) -O2 -Wall -o tests/test_sampler_dry tests/test_sampler_dry.c sampler.c -lm
	./tests/test_sampler_dry

.PHONY: test-kv-stream
# KV streaming planner/spans/fence schedule (backend_kv_stream.h), pure C, no GPU. `./test_kv_stream --mutate`
# drops the ring-slot FREE fence and must be DETECTED (exit 1), proving the test sees the race it guards.
test-kv-stream: tests/test_kv_stream.c backend_kv_stream.h
	$(CC) -std=c99 -O2 -Wall -I. -o test_kv_stream tests/test_kv_stream.c

.PHONY: check-kvs-wrappers
# Static check that every kvs_active() branch in backend_gpu_host_misc.cu is in the right function and dispatches to
# the right kvs_* implementation (a misplaced `return 0` there once silently broke /slots save).
check-kvs-wrappers: tests/check_kvs_wrappers.py backend_gpu_host_misc.cu
	python3 tests/check_kvs_wrappers.py backend_gpu_host_misc.cu

.PHONY: test-attn-decode-tile-emu
test-attn-decode-tile-emu: tests/decode_tile_emu.cpp backend_gpu_attn_decode_tile.cuh backend_gpu_dequant.cuh
	$(CXX) -std=c++14 -O2 -march=native -pthread -I. -w -fpermissive -o decode_tile_emu tests/decode_tile_emu.cpp

.PHONY: test-kv-stream-mock
# Compiles the REAL backend_gpu_kvstream.cuh on the CPU against a mock GPU runtime (lazy streams, exact event
# semantics, random interleavings, garbage/NaN-filled fresh allocations) and checks decode + FA3-chained prefill
# output against a double reference through prefill, decode, rewinds and a restore. No GPU needed.
test-kv-stream-mock: tests/kvstream_mock.cpp backend_gpu_kvstream.cuh backend_gpu_kvstream_state.h backend_kv_stream.h
	sed -E 's/([A-Za-z0-9_]+)<<<(.*)>>>\(/\1(mock_cfg(\2), /' backend_gpu_kvstream.cuh > kvstream_mock_pp.inc
	$(CXX) -std=c++14 -O2 -g -Wall -Wno-unused-function -pthread -I. -o kvstream_mock tests/kvstream_mock.cpp

.PHONY: test-kv-watermark
test-kv-watermark: tests/test_kv_watermark.c backend_kv_watermark.h
	$(CC) -std=c99 -O2 -Wall -I. -o test_kv_watermark tests/test_kv_watermark.c

# Restructured chunked gated-delta-rule SSM prefill (backend_gpu_ssm_chunk2.cuh).
# CPU emulation: executes the real kernels and checks them against a token-sequential double-precision
# reference. GPU test: same reference at the real Qwen sizes, plus timing projected over 48 layers.
.PHONY: test-ssm-chunk2-emu
test-ssm-chunk2-emu: tests/ssm_chunk2_emu.cpp tests/emu_prims.h backend_gpu_ssm_chunk2.cuh
	$(CXX) -std=c++11 -O2 -pthread -DPICOLM_FA3_EMU -Wno-unknown-pragmas -I. -Itests -o ssm_chunk2_emu tests/ssm_chunk2_emu.cpp

test-ssm-chunk2-gpu: tests/test_ssm_chunk2_gpu.cu backend_gpu_ssm_chunk2.cuh
	$(NVCC) $(CUDAFLAGS) $(CUDA_GENCODE) -DPICOLM_GPU=1 -o test_ssm_chunk2_gpu tests/test_ssm_chunk2_gpu.cu -I. $(CUDA_CUBLAS_LIBS)

# CPU emulation of the FA3 kernel: compiles the REAL backend_gpu_attn_fa3.cuh with the PTX
# primitives (ldmatrix, mma.m16n8k16, cp.async, shuffles, barriers) emulated, runs it on one
# OS thread per CUDA thread and checks it against a double-precision reference. No GPU needed.
# A divergent barrier hangs (use `timeout`); `./fa3_emu quick` runs a fast subset.
.PHONY: test-attn-fa3-emu
# Development target, not part of any normal build: it needs C++11 + threads and
# is only meaningful on a host with a real pthread/threading library. It is NOT
# a PicoLM build dependency, so platforms in the DJGPP/old-gcc band never see it
# (the shipped header below is only ever compiled by nvcc or this test).
test-attn-fa3-emu: tests/fa3_emu.cpp tests/emu_prims.h backend_gpu_attn_fa3.cuh backend_gpu_mma.cuh
	$(CXX) -std=c++11 -O2 -pthread -DPICOLM_FA3_EMU -Wno-unknown-pragmas -I. -Itests -o fa3_emu tests/fa3_emu.cpp

# CPU emulation of the fp16 GEMM kernel (Q5_K / Q6_K / Q8_0): executes the real
# backend_gpu_gemm_f16.cuh with the PTX primitives emulated and checks it against the project's own
# CPU dequantisers (quant.c). The identity test requires every weight to match bit for bit.
# Same constraints as the FA3 emulator above (C++11, threads; development target only).
# `./gemm_emu quick` runs a fast subset; add -fsanitize=address to also catch out-of-bounds reads.
.PHONY: test-gemm-f16-emu
test-gemm-f16-emu: tests/gemm_emu.cpp tests/emu_prims.h backend_gpu_gemm_f16.cuh backend_gpu_mma.cuh quant.c quant.h
	$(CC) -O1 -std=c11 -D_GNU_SOURCE -I. -c quant.c -o quant_ref_test.o
	$(CXX) -std=c++11 -O2 -pthread -DPICOLM_FA3_EMU -Wno-unknown-pragmas -I. -Itests -o gemm_emu tests/gemm_emu.cpp quant_ref_test.o -lm

# GPU check: fp16 GEMM vs the CPU oracle (quant.c) and vs the old int8 kernels, with timing.
# GPU check: the per-element picolm_quant_matmul fallback against quant.c, every IQ format.
test-quant-matmul-gpu: tests/test_quant_matmul_gpu.cu backend_gpu_kernels-cuda.o quant.c quant.h
	$(CC) -O2 -std=c11 -D_GNU_SOURCE -I. -c quant.c -o quant_ref_test.o
	$(NVCC) $(CUDAFLAGS) $(CUDA_GENCODE) -DPICOLM_GPU=1 -o test_quant_matmul_gpu tests/test_quant_matmul_gpu.cu backend_gpu_kernels-cuda.o quant_ref_test.o -I.

test-gemm-f16-gpu: tests/test_gemm_f16_gpu.cu backend_gpu_kernels-cuda.o quant.c quant.h
	$(CC) -O2 -std=c11 -D_GNU_SOURCE -I. -c quant.c -o quant_ref_test.o
	$(NVCC) $(CUDAFLAGS) $(CUDA_GENCODE) -DPICOLM_GPU=1 -o test_gemm_f16_gpu tests/test_gemm_f16_gpu.cu backend_gpu_kernels-cuda.o quant_ref_test.o -I. $(CUDA_CUBLAS_LIBS)

test-attn-fa3-gpu: tests/test_attn_fa3_gpu.cu backend_gpu_kernels-cuda.o
	$(NVCC) $(CUDAFLAGS) $(CUDA_GENCODE) -DPICOLM_GPU=1 -o test_attn_fa3_gpu $^ -I. $(CUDA_CUBLAS_LIBS)

# GPU check: warp-per-key decode attention agrees with the split kernel.
test-attn-decode-gpu: tests/test_attn_decode_gpu.cu backend_gpu_kernels-cuda.o
	$(NVCC) $(CUDAFLAGS) $(CUDA_GENCODE) -DPICOLM_GPU=1 -o test_attn_decode_gpu $^ -I. $(CUDA_CUBLAS_LIBS)

# GPU check: Volta tensor-core IQ6_K GEMM against a CPU reference.
test-iq6k-gemm-gpu: tests/test_iq6k_gemm_gpu.cu backend_gpu_kernels-cuda.o
	$(NVCC) $(CUDAFLAGS) $(CUDA_GENCODE) -DPICOLM_GPU=1 -o test_iq6k_gemm_gpu $^ -I. $(CUDA_CUBLAS_LIBS)

.PHONY: cuda
cuda: $(CUDA_OBJS) gpu-clean-objs
	$(MAKE) $(TARGET) CFLAGS="$(CFLAGS) $(NATIVE_MARCH) $(call simd_defines_for,$(NATIVE_MARCH)) -DPICOLM_GPU=1 -DPICOLM_CUDA=1 -I$(CUDA_INC)" GPU_OBJS="$(CUDA_OBJS)" GPU_LIBS="-L$(CUDA_LIB) -lcudart $(CUDA_CUBLAS_LIBS) -lstdc++ -Wl,-rpath,$(CUDA_LIB)"

$(CUDA_OBJS): %-cuda.o: %.cu $(GPU_CUH) backend_gpu.h quant.h
	$(NVCC) $(CUDAFLAGS) $(CUDA_GENCODE) -DPICOLM_GPU=1 $(CUDA_CUBLAS_DEFS) -DPICOLM_SSM_WARP_KERNEL_VALIDATED -DPICOLM_SSM_CHUNKED_GPU_VALIDATED -c -o $@ $< -I.

# --- Metal (Apple Silicon) backend -- RAW Metal framework, no MLX-C ---
# macOS only. No external dependencies beyond the Metal framework that ships
# with macOS + the Command Line Tools (clang). Compile the whole backend with:
#     make metal
# Then run with: PICOLM_GPU=1 ./picolm model.gguf ...
METAL_CXX      ?= clang++
# Strict warning set mirroring the C CFLAGS (clang-compatible subset; the
# GCC-only flags are intentionally absent since METAL_CXX is clang++).
# backend_metal.mm is the one TU the metal build is supposed to validate --
# previously it compiled with no warning flags at all.
METAL_CXXFLAGS ?= -std=c++20 -O3 -fobjc-arc -fPIC -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Wdouble-promotion -Wfloat-conversion -Wcast-qual -Wmisleading-indentation -Wimplicit-fallthrough -Wformat-nonliteral
METAL_FRAMEWORKS = -framework Metal -framework Foundation
METAL_LIBS       = $(METAL_FRAMEWORKS)
# (the link rule appends -lstdc++ for the ObjC++ runtime)
.PHONY: metal
metal: backend_metal.o gpu-clean-objs
	$(MAKE) $(TARGET) \
	  CFLAGS="$(filter-out -fopenmp,$(CFLAGS)) -DPICOLM_GPU=1" \
	  LDFLAGS="$(filter-out -fopenmp,$(LDFLAGS))" \
	  GPU_OBJS="backend_metal.o" GPU_LIBS="$(METAL_LIBS)"

# .mm = Objective-C++ so we can use <metal/Metal.h> directly.
backend_metal.o: backend_metal.mm backend_gpu.h quant.h
	$(METAL_CXX) $(METAL_CXXFLAGS) -DPICOLM_GPU=1 -c -o $@ $< -I.

# --- Metal kernel probe (smoke test for the raw-Metal kernel mechanism) ---
# Builds and runs probes/metal_reduction_probe.mm against the Metal framework.
# Needs only clang++ + the macOS SDK (no CMake, no MLX-C).
.PHONY: metal-probe metal-probe-run
metal-probe: probes/metal_reduction_probe
probes/metal_reduction_probe: probes/metal_reduction_probe.mm
	$(METAL_CXX) $(METAL_CXXFLAGS) $< $(METAL_FRAMEWORKS) -o $@
metal-probe-run: metal-probe
	./probes/metal_reduction_probe

# --- Metal matmul benchmark + correctness harness (no model file needed) ---
# Measures each kernel at decode/prefill dims, diffs vs a CPU reference, and
# reports effective weight bandwidth + per-dispatch overhead. Use it to tell
# whether to optimize the kernels or the host launch/sync path.
.PHONY: metal-bench metal-bench-run
metal-bench: probes/metal_matmul_bench
probes/metal_matmul_bench: probes/metal_matmul_bench.mm
	$(METAL_CXX) $(METAL_CXXFLAGS) $< $(METAL_FRAMEWORKS) -o $@
metal-bench-run: metal-bench
	./probes/metal_matmul_bench

# --- End-to-end model timing (needs `make metal` first + GGUF files) ---
# Runs ./picolm on real models, parses prefill/generation tok/s.
#   make metal-model-bench            # GPU
#   make metal-model-bench CPU=1      # also CPU baseline
#   LABEL=after make metal-model-bench # tag the run
# Override models with MODELS="a.gguf b.gguf" or pass them as script args.
.PHONY: metal-model-bench
metal-model-bench:
	./probes/metal_model_bench.sh
.PHONY: hip cuda metal vulkan hunger

# --- Vulkan compute backend ---
# Works on any Vulkan 1.2 GPU (AMD, NVIDIA, Intel, Windows drivers).
# Requires: vulkan loader headers (vulkan/vulkan.h), glslc (shaderc).
#
#   make vulkan                               # auto-detect SDK or use PATH
#   make vulkan VULKAN_SDK=/path/to/sdk       # explicit SDK root
#     On Windows: VULKAN_SDK=C:/data/util/vulkansdk/1.4.309.0
#     On Linux:    VULKAN_SDK=/opt/vulkan-sdk
#   make vulkan GLSLC=/path/to/glslc          # custom shader compiler
#
# Run with: PICOLM_GPU=1 ./picolm model.gguf -p "hello"
# On Windows MinGW: -lvulkan links against vulkan-1.dll (shipped by drivers).
# Shader .spv files are built from .comp sources; alternatively pre-compiled
# .spv files can be placed in ./shaders/ and set PICOLM_VK_SHADER_DIR.

# Vulkan SDK auto-detection: check VULKAN_SDK, then common paths.
# Provides VK_INC (headers), VK_LIB (loader library), VK_BIN (glslc).
ifneq ($(VULKAN_SDK),)
VK_INC      := $(VULKAN_SDK)/include
VK_LIB      := $(VULKAN_SDK)/lib
VK_BIN      := $(VULKAN_SDK)/bin
else
# Common SDK locations (Linux + Windows via MSYS path translation)
VK_INC      := $(shell for d in /opt/vulkan-sdk/include /usr/include; do \
               if [ -d "$$d" ]; then echo "$$d"; break; fi; done)
VK_LIB      := $(shell for d in /opt/vulkan-sdk/lib /usr/lib/x86_64-linux-gnu /usr/lib/x86_64-linux-gnu/vulkan /usr/lib; do \
               if [ -d "$$d" ]; then echo "$$d"; break; fi; done)
VK_BIN      := $(shell for d in /opt/vulkan-sdk/bin /usr/bin; do \
               if [ -d "$$d" ]; then echo "$$d"; break; fi; done)
endif

# glslc: from SDK bin dir first, then PATH
ifneq ($(VK_BIN),)
GLSLC       ?= $(VK_BIN)/glslc
else
GLSLC       ?= glslc
endif

VK_CC       ?= gcc
VK_CXX      ?= gcc
# -I$(VK_INC) only added when VK_INC is non-empty and exists
VK_EXTRA_INC = $(if $(VK_INC),$(shell if [ -d "$(VK_INC)" ]; then echo "-I$(VK_INC)"; fi))
# On Windows SDK: MinGW ld can link against MSVC vulkan-1.lib (COFF format).
# On Linux SDK: lib/libvulkan.a or libvulkan.so.
# Fallback: -lvulkan from system paths.
# Note: pass full path to .lib to avoid -L/path libname split issues.
VK_EXTRA_LIB = $(if $(VULKAN_SDK),$(shell \
               if [ -f "$(VULKAN_SDK)/Lib/vulkan-1.lib" ]; then echo "$(VULKAN_SDK)/Lib/vulkan-1.lib"; \
               elif [ -f "$(VK_LIB)/libvulkan.a" ] || [ -f "$(VK_LIB)/libvulkan.so" ]; then echo "-L$(VK_LIB) -lvulkan"; \
               else echo "-lvulkan"; fi),$(shell \
               if [ -f "$(VK_LIB)/libvulkan.a" ] || [ -f "$(VK_LIB)/libvulkan.so" ]; then echo "-L$(VK_LIB) -lvulkan"; \
               else echo "-lvulkan"; fi))
VK_CFLAGS   ?= -O3 -std=c11 -fPIC -Wall $(VK_EXTRA_INC)
VK_LDFLAGS  ?= $(VK_EXTRA_LIB)

shaders/%.spv: shaders/%.comp
	$(GLSLC) --target-env=vulkan1.2 $< -o $@

.PHONY: vulkan
vulkan: backend_vulkan.o shaders/qmatmul_vk.spv shaders/elementwise_vk.spv shaders/rmsnorm_vk.spv shaders/layernorm_vk.spv shaders/quantize_q8_vk.spv shaders/q8_q8_matmul_vk.spv shaders/attn_prefill_vk.spv shaders/attn_prefill_f16vk.spv shaders/attn_decode_vk.spv shaders/kv_store_vk.spv shaders/q8_q8_qkv3_vk.spv shaders/q8_q8_gu3_vk.spv shaders/q2k_matmul_vk.spv shaders/q3k_matmul_vk.spv shaders/q4k_matmul_vk.spv shaders/q6k_matmul_vk.spv shaders/iq4nl_matmul_vk.spv
	$(MAKE) $(TARGET) \
	  CFLAGS="$(filter-out -fopenmp,$(CFLAGS)) $(NATIVE_MARCH) -DPICOLM_GPU=1 -DPICOLM_VULKAN=1 $(call simd_flags_for,$(NATIVE_MARCH)) $(call simd_defines_for,$(NATIVE_MARCH)) $(VK_EXTRA_INC)" \
	  LDFLAGS="$(LDFLAGS) $(VK_EXTRA_LIB)" \
	  GPU_OBJS="backend_vulkan.o"

backend_vulkan.o: backend_vulkan.c backend_gpu.h quant.h
	$(VK_CC) $(VK_CFLAGS) -DPICOLM_GPU=1 -DPICOLM_VULKAN=1 -c -o $@ $< -I.

.PHONY: vulkan-shaders
vulkan-shaders: shaders/qmatmul_vk.spv shaders/elementwise_vk.spv shaders/rmsnorm_vk.spv shaders/quantize_q8_vk.spv shaders/q8_q8_matmul_vk.spv shaders/attn_prefill_vk.spv shaders/attn_prefill_f16vk.spv shaders/attn_decode_vk.spv shaders/kv_store_vk.spv shaders/q8_q8_qkv3_vk.spv shaders/q8_q8_gu3_vk.spv shaders/q2k_matmul_vk.spv shaders/q3k_matmul_vk.spv shaders/q4k_matmul_vk.spv shaders/q6k_matmul_vk.spv shaders/iq4nl_matmul_vk.spv

# ============================================================================
# ---- Deprecated: hunger / hunger-msys-direct / hunger-nogpu ----------------
#
# These predate `make msvc` and are kept only so existing muscle memory and
# scripts keep working. They used to be three near-duplicate recipes that
# hardcoded the VS root, the MSVC toolset version, the CUDA root and a
# hand-written PICOLM_AVX* cascade. That duplication is exactly how
# `hunger` (/arch:AVX512) and `hunger-msys-direct` (/arch:AVX2) drifted apart
# until one of them silently produced garbled output.
#
# They now all delegate to the single supported path:
#     hunger, hunger-nogpu  ->  make msvc        (C-only, SIMD autodetected)
#     hunger-msys-direct    ->  make msvc        (same; the "direct" distinction
#                                                is gone: msvc_build.bat is
#                                                driven by cmd, not by a shell)
#
# If you genuinely need CUDA, use `make msvc-gpu`; that is the only target
# that touches nvcc, and it discovers the toolkit itself.
# ============================================================================
.PHONY: hunger hunger-msys-direct hunger-nogpu

hunger:
	@echo "NOTE: 'make hunger' is deprecated; using 'make msvc-gpu'." >&2
	@$(MAKE) --no-print-directory msvc-gpu

hunger-msys-direct:
	@echo "NOTE: 'make hunger-msys-direct' is deprecated; using 'make msvc'." >&2
	@$(MAKE) --no-print-directory msvc

hunger-nogpu:
	@echo "NOTE: 'make hunger-nogpu' is deprecated; using 'make msvc'." >&2
	@$(MAKE) --no-print-directory msvc

# ---- DJGPP (MS-DOS) target ----
# Build host: Linux with cross-compiler at /data4/work/djgpp-build/djgpp-toolchain/bin/
# Run on DOS/DOSEMU/DOSBox. No GPU, no SIMD, no threading, no server/viz.
DJGPP_CC   = /data4/work/djgpp-build/djgpp-toolchain/bin/i586-pc-msdosdjgpp-gcc
DJGPP_INCLUDES = -nostdinc -isystem /data4/work/djgpp-build/djgpp-toolchain/lib/gcc/i586-pc-msdosdjgpp/7.5.0/include -isystem /data4/work/djgpp-build/djgpp-runtime/include
DJGPP_CFLAGS = -O2 -mmmx -march=k6 -std=gnu11 -DPICOLM_DOS=1 -Wall -fomit-frame-pointer -funroll-loops -fno-stack-protector -falign-functions=4 -falign-jumps=4 -falign-loops=4 -ffast-math $(DJGPP_INCLUDES)
# Derive from SRCS, excluding server.c (no networking on DOS)
DJGPP_SRCS = $(filter-out server.c,$(SRCS))
DJGPP_OBJS = $(DJGPP_SRCS:.c=.o.dos)
DJGPP_RUNTIME = /data4/work/djgpp-build/djgpp-runtime

%.o.dos: %.c $(ALL_HEADERS)
	$(DJGPP_CC) $(DJGPP_CFLAGS) -c -o $@ $<

dos_stubs.o.dos: dos_stubs.c
	$(DJGPP_CC) $(DJGPP_CFLAGS) -c -o $@ $<

qprobe_picolm.o.dos: tools/q4probe/qprobe_picolm.c tools/q4probe/qprobe.h
	$(DJGPP_CC) $(DJGPP_CFLAGS) -c -o $@ $<

dos: dos_stubs.o.dos $(DJGPP_OBJS)
	$(DJGPP_CC) -nostartfiles -o picolm.exe $< $(DJGPP_RUNTIME)/lib/crt0.o \
	 $(DJGPP_OBJS) -L$(DJGPP_RUNTIME)/lib -lc -lm -lgcc

# DOS test for SWA correctness. Reuses the already-built .o.dos objects from 'make dos'.
# Single-threaded on DOS (no OpenMP), so batch_attention_layer takes the
# tensor_parallel_for -> n_threads<=1 scalar loop path. Still exercises both
# attn_core (decode) and batch_attention_tiled (prefill, forced by n_tokens>=128).
TEST_SWA_OBJS_DOS = model_attention.o.dos tensor.o.dos quant.o.dos sgemm.o.dos sgemm_q4_0x8.o.dos sgemm_q4i_0x8.o.dos
test_swa_dos: tests/test_swa.c $(TEST_SWA_OBJS_DOS) dos_stubs.o.dos
	$(DJGPP_CC) $(DJGPP_CFLAGS) -I. -c -o tests/test_swa.o.dos tests/test_swa.c
	$(DJGPP_CC) -nostartfiles -o test_swa.exe dos_stubs.o.dos tests/test_swa.o.dos $(DJGPP_RUNTIME)/lib/crt0.o \
	 $(TEST_SWA_OBJS_DOS) -L$(DJGPP_RUNTIME)/lib -lc -lm -lgcc

dos-clean:
	-rm -f $(DJGPP_OBJS) dos_stubs.o.dos picolm.exe tests/test_swa.o.dos test_swa.exe

# test_quant lives in util/ now but still includes "quant.h" etc. from the repo
# root, so it needs -I. (the implicit search of the source file's own directory
# no longer covers it).
test_quant: util/test_quant.c quant.c sgemm.c
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ util/test_quant.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp

test_q6_k_r4: tests/test_q6_k_r4.c quant.c $(SGEMM_SRCS)
	$(CC) $(TEST_NATIVE_CFLAGS) -o $@ tests/test_q6_k_r4.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp

test_iq5_k: tests/test_iq5_k.c quant.c $(SGEMM_SRCS)
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ tests/test_iq5_k.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp
check-iq5_k: test_iq5_k
	./test_iq5_k

test_iq5_k_r4: tests/test_iq5_k_r4.c quant.c $(SGEMM_SRCS)
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ tests/test_iq5_k_r4.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp
check-iq5_k_r4: test_iq5_k_r4
	./test_iq5_k_r4

bench_iq5_k: tests/bench_iq5_k.c quant.c $(SGEMM_SRCS)
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ tests/bench_iq5_k.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp
bench_iq5_k_r4_decode: tests/bench_iq5_k_r4_decode.c quant.c $(SGEMM_SRCS)
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ tests/bench_iq5_k_r4_decode.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp

bench_batched_decode: tests/bench_batched_decode.c $(filter-out qprobe_picolm.c,$(MODEL_SRCS)) tools/q4probe/qprobe_picolm.c steer.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) tokenizer.c qwen_tokenize.c grammar.c gbnf.c cJSON.c csafetensors.c json.c safetensors.c spec_ngram.c
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ tests/bench_batched_decode.c $(filter-out qprobe_picolm.c,$(MODEL_SRCS)) tools/q4probe/qprobe_picolm.c steer.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) tokenizer.c qwen_tokenize.c grammar.c gbnf.c cJSON.c csafetensors.c json.c safetensors.c spec_ngram.c -lm -lpthread -fopenmp

# Differential test for the row-interleaved (R4/R8) GEMVs. Synthetic groups +
# the verified vec_dot_r4_q8_k_dequant_ref() oracle, so it needs no model and
# runs in under a second. This is the gate for any change to a *_r4/_r8 dot:
# a wrong group stride or an ignored nrows argument still produces plausible
# numbers, and is invisible in a 12 GB model's token stream.
check_r4_gemv: tests/check_r4_gemv.c quant.c $(SGEMM_SRCS)
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ tests/check_r4_gemv.c quant.c $(SGEMM_SRCS) \
	    -lm -lpthread -fopenmp

# IQ1 multi-column (decode-once) dots must equal the single-column kernels
# exactly, for every (nb, ncols) shape. guards the MoE prefill GEMM.
check_iq1_cols: tests/check_iq1_cols.c quant.c $(SGEMM_SRCS)
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ tests/check_iq1_cols.c quant.c $(SGEMM_SRCS) \
	    -lm -lpthread -fopenmp

.PHONY: check-iq1
check-iq1: check_iq1_m check_iq1_cols
	./check_iq1_m
	./check_iq1_cols

# Differential test for the IQ grid-quant GEMV kernels (IQ2_XXS/2_XS/1_S/3_S/2_S):
# synthetic blocks vs the scalar vec_dot_iq*_q8_k_scalar() oracle. No model file.
check_iq_gemv: tests/check_iq_gemv.c quant.c $(SGEMM_SRCS)
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ tests/check_iq_gemv.c quant.c $(SGEMM_SRCS) \
	    -lm -lpthread -fopenmp

# Differential test for MXFP4 (GGUF type 39): dequant + vec_dot vs a scalar
# oracle, all SIMD tiers. Synthetic blocks, no model file needed.
check_mxfp4: tests/check_mxfp4.c quant.c $(SGEMM_SRCS)
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ tests/check_mxfp4.c quant.c $(SGEMM_SRCS) \
	    -lm -lpthread -fopenmp

# IQ1_M / IQ1_S: block-stride assert + dequant vs an independent reference +
# the IQ1_M x Q8_K dot that every decode GEMV uses. IQ1_M (GGUF type 29) only
# became loadable once the internal activation tags moved to PICOLM_ACT_*.
check_iq1_m: tests/check_iq1_m.c quant.c $(SGEMM_SRCS)
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ tests/check_iq1_m.c quant.c $(SGEMM_SRCS) \
	    -lm -lpthread -fopenmp

# Dequantizer round-trip check for the newest row-interleaved formats: builds a
# synthetic group with ik_llama's repack rule and confirms every logical row
# matches the plain-format dequantizer.
check_iq3xxs_r4: tests/check_iq3xxs_r4.c quant.c $(SGEMM_SRCS)
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ tests/check_iq3xxs_r4.c quant.c $(SGEMM_SRCS) \
	    -lm -lpthread -fopenmp

# Validate every ARM K-quant x Q8_K GEMM against its scalar vec_dot reference.
# The integer accumulation is exact, so any deviation is a real bug; this is
# the gate for changes to sgemm_k_q8k_neon_fast.c / sgemm_k_q8k_neon.c.
test_kq_gemm: tests/kq_gemm_check.c quant.c $(SGEMM_SRCS) type_dispatch.c tensor.c tokenizer.c
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ tests/kq_gemm_check.c quant.c $(SGEMM_SRCS) \
	    type_dispatch.c tensor.c tokenizer.c -lm -lpthread -fopenmp

# IQ3_XXS prefill GEMM throughput: decode-once R8 vs the per-column GEMV.
#   ./bench_iq3xxs_gemm check
#   ./bench_iq3xxs_gemm [m n k reps threads]       e.g. 5120 512 17408 3 24
bench_iq3xxs_gemm: bench_iq3xxs_gemm.c quant.c $(SGEMM_SRCS) type_dispatch.c tensor.c
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ bench_iq3xxs_gemm.c quant.c $(SGEMM_SRCS) \
	    type_dispatch.c tensor.c -lm -lpthread -fopenmp

.PHONY: check-kq-gemm
check-kq-gemm: test_kq_gemm
	./test_kq_gemm

# R8 SIMD vs dequantize reference: Q4_0_R8 and Q8_0_R8 GEMV+GEMM.
test_r8_simd: tests/test_r8_simd.c quant.c $(SGEMM_SRCS)
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ tests/test_r8_simd.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp

# BF16 SIMD vs scalar reference: vec_dot_bf16_f32 and dequantize_row_bf16.
test_bf16_simd: tests/test_bf16_simd.c quant.c $(SGEMM_SRCS)
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ tests/test_bf16_simd.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp

.PHONY: check-r8-simd
check-r8-simd: test_r8_simd
	./test_r8_simd

# SIMD flags for the standalone test binaries. 'make avx2' etc. re-invoke make
# with the SIMD flags in CFLAGS, but a later bare 'make check-all' does not
# inherit them -- so the tests would be compiled scalar while the binary under
# test is AVX2. Derive the flags from the target the user asked for, falling
# back to whatever CFLAGS already carries.
ifeq ($(filter scalar,$(MAKECMDGOALS)),scalar)
TEST_SIMD_CFLAGS =
else ifeq ($(filter sse3,$(MAKECMDGOALS)),sse3)
TEST_SIMD_CFLAGS = -msse2 -msse3 -mssse3 -mpopcnt -DPICOLM_SSE3 -DPICOLM_SSSE3 -DPICOLM_SSE2
else ifeq ($(filter avx,$(MAKECMDGOALS)),avx)
TEST_SIMD_CFLAGS = -mavx -mf16c -mpopcnt -DPICOLM_AVX -DPICOLM_SSE2 -DPICOLM_SSE3 -DPICOLM_SSSE3
else ifeq ($(filter avx2,$(MAKECMDGOALS)),avx2)
TEST_SIMD_CFLAGS = -mavx2 -mfma -mpopcnt -mf16c -DPICOLM_AVX2 -DPICOLM_FMA -DPICOLM_AVX -DPICOLM_SSSE3 -DPICOLM_SSE3 -DPICOLM_SSE2
else ifneq ($(NATIVE_MARCH),)
TEST_SIMD_CFLAGS = $(NATIVE_MARCH) $(call simd_flags_for,$(NATIVE_MARCH)) $(call simd_defines_for,$(NATIVE_MARCH))
else
TEST_SIMD_CFLAGS =
endif

# Row-interleaved (R4/R8) layout regression. Model-free, sub-second. Catches the
# class of bug where code assumes a row-major layout for an interleaved type:
# reads only row 0 of a block group, walks rows by a single row stride, or
# decodes nibbles with the wrong interleave. See the DEBUG_JOURNAL in
# notes/picolm/ for the two shipped instances (IQ4_NL_R4 ssm_alpha/beta NaN, and
# the R8 prefill repack). Without SIMD flags the R4 GEMM does not exist and the
# GEMM half degrades to "skipped", so TEST_SIMD_CFLAGS above matters.
test_rowinterleave: tests/test_rowinterleave.c quant.c $(SGEMM_SRCS)
	$(CC) $(CFLAGS) $(TEST_SIMD_CFLAGS) -I. -o $@ tests/test_rowinterleave.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp

# Isolates picolm_sgemm_r8dec_avx2t against a dequantize-and-dot reference, so a
# disagreement can be attributed to a specific atype/repack path without a model,
# the SSM code, or the oracle's text hashing in the way.
test_r8dec_ref: tests/test_r8dec_ref.c quant.c $(SGEMM_SRCS)
	$(CC) $(CFLAGS) $(TEST_SIMD_CFLAGS) -I. -o $@ tests/test_r8dec_ref.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp

test_swa: tests/test_swa.c model_attention.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS)
	$(CC) $(CFLAGS) -I. -O2 -o $@ tests/test_swa.c model_attention.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

# Tiled-attention acc-update tail, for every head_dim (model-free, all ISAs).
# Pins the contract that attn_process_tile()'s acc += exp@V update touches
# exactly [acc_row, acc_row+head_dim) and nothing else. The AVX-512 branch
# used ceil(hd/16) blocks, so head_dim=8 wrote 16 floats per 8-float row and
# clobbered the next query row's accumulator -- silently, and only on the
# default `make` build. CI builds avx2, so this must not depend on AVX-512
# being present: the sentinel check fails on any ISA that overruns.
test_attn_tiled_tail: tests/test_attn_tiled_tail.c
	$(CC) $(CFLAGS) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ $< -lm

.PHONY: check-attn-tail
check-attn-tail: test_attn_tiled_tail
	./test_attn_tiled_tail

test_attn_tiled: tests/test_attn_tiled.c model_attention.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS)
	$(CC) $(CFLAGS) -I. -O2 -o $@ tests/test_attn_tiled.c model_attention.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

# Same flag construction as 'make native', so the test exercises the production
# SIMD kernels (AVX-512/AVX2/NEON) instead of the scalar fallback.
TEST_NATIVE_CFLAGS = $(CFLAGS) $(NATIVE_MARCH) $(call simd_flags_for,$(NATIVE_MARCH)) $(call simd_defines_for,$(NATIVE_MARCH)) $(if $(filter 1,$(call _have_neon,$(NATIVE_MARCH))),-DPICOLM_NEON,) $(if $(filter 1,$(call _have_i8mm,$(NATIVE_MARCH))),-DPICOLM_I8MM,)

# Depends on the real sources (like test_swa) so it can never be stale.
test_attn_diff: test_attn_diff.c model_attention.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h model_internal.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ test_attn_diff.c model_attention.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

# GLM-5 hybrid checkpoint round-trip (MLA latent caches + KDA states).
test_glm5_snapshot: tests/test_glm5_snapshot.c model_glm5.c model_moe.c model_kv_cache.c model_ssm.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/test_glm5_snapshot.c model_glm5.c model_moe.c model_kv_cache.c model_ssm.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

# Pool dispatch accounting: serial gap vs main slot vs straggler wait.
test_pool_gaps: tests/test_pool_gaps.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/test_pool_gaps.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-pool-gaps
check-pool-gaps: test_pool_gaps
	./test_pool_gaps

# F16 MLA shadow stays in sync with the F32 master across restore and prefill.
test_glm5_mla_shadow: tests/test_glm5_mla_shadow.c model_glm5.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/test_glm5_mla_shadow.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-glm5-mla-shadow
check-glm5-mla-shadow: test_glm5_mla_shadow
	./test_glm5_mla_shadow

# MLA PV: current block reduce vs a register-tiled variant, as cache footprint grows.
bench_glm5_mla_pv: tests/bench_glm5_mla_pv.c model_glm5.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/bench_glm5_mla_pv.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: bench-mla-pv
bench-mla-pv: bench_glm5_mla_pv
	./bench_glm5_mla_pv

# Batched MLA per-head k_b/v_b projections vs sequential matmul: bit-exactness.
# Only needs tensor_matmul_multi(), so no model sources at all.
test_glm5_mla_proj_multi: tests/test_glm5_mla_proj_multi.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/test_glm5_mla_proj_multi.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-glm5-mla-proj-multi
check-glm5-mla-proj-multi: test_glm5_mla_proj_multi
	./test_glm5_mla_proj_multi 24

# Single-pass head-block MLA reduce vs the per-head reference: bit-exactness + timing.
test_glm5_mla_reduce: tests/test_glm5_mla_reduce.c model_glm5.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/test_glm5_mla_reduce.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-glm5-mla-reduce
check-glm5-mla-reduce: test_glm5_mla_reduce
	./test_glm5_mla_reduce

# Head-parallel KDA core vs the serial reference: bit-exactness + timing.
test_glm5_kda_par: tests/test_glm5_kda_par.c model_glm5.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/test_glm5_kda_par.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-glm5-kda-par
check-glm5-kda-par: test_glm5_kda_par
	./test_glm5_kda_par 24

test_glm5_pfa: tests/test_glm5_pfa.c model_glm5.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ tests/test_glm5_pfa.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-glm5-pfa
check-glm5-pfa: test_glm5_pfa
	./test_glm5_pfa

test_glm5_mla_splitkv: tests/test_glm5_mla_splitkv.c model_glm5.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ tests/test_glm5_mla_splitkv.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-glm5-mla-splitkv
check-glm5-mla-splitkv: test_glm5_mla_splitkv
	./test_glm5_mla_splitkv

test_batch_multi: tests/test_batch_multi.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ tests/test_batch_multi.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-batch-multi
check-batch-multi: test_batch_multi
	./test_batch_multi

# matmul_batch(n_batch=1) must equal matmul() bit-for-bit. This is the invariant
# that lets tensor.c route a batch of one to the single-token GEMV path instead
# of the table-GEMM gates (which all require n_batch >= 2) and the per-row
# threaded_worker fallback behind them. The server's checkpoint-driven prefill
# produces a 1-token tail chunk on every request, so this path is hot.
# Synthetic weights, no model file needed.
test_batch1_equals_matmul: tests/test_batch1_equals_matmul.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ tests/test_batch1_equals_matmul.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-batch1
check-batch1: test_batch1_equals_matmul
	./test_batch1_equals_matmul 1
	./test_batch1_equals_matmul 8

# tensor_matmul_batch_multi() slices each expert's weight matrix into
# BMULTI_ROWS-row chunks and calls that type's fn_gemm on the sub-range
# (ith=0, nth=1, W+r0*row_bytes, out+r0). That is only valid if the kernel
# computes exactly those rows. This test is how a quant type earns its place
# in tensor_matmul_batch_multi_ok()'s trust list: it compares the chunked
# result against one full matmul_batch over the shapes the MoE FFN uses.
test_bmulti_chunk: tests/test_bmulti_chunk.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) type_dispatch.h quant.h tensor.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/test_bmulti_chunk.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-bmulti-chunk
check-bmulti-chunk: test_bmulti_chunk
	PICOLM_BMULTI_TEST_VERBOSE=1 ./test_bmulti_chunk

# Equivalence test for the optimised Ergo CPU path (model_ergo.c): routing, ReLU^2,
# Q/K RMSNorm, ERGO_MIX tables and the threaded shared+routed expert FFN are compared
# against verbatim copies of the original scalar code on random IQ2_XXS/Q2_K experts.
test_ergo_opt: tests/test_ergo_opt.c model_ergo.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) type_dispatch.h quant.h tensor.h model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/test_ergo_opt.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-ergo-opt
check-ergo-opt: test_ergo_opt
	./test_ergo_opt

# vec_dot_iq3_xxs_q8_k_cols() (decode-once multi-column IQ3_XXS dot, used by the table GEMM
# below the R8 gate) must equal the single-column dot bit for bit, for every column count.
test_iq3xxs_cols: tests/test_iq3xxs_cols.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) type_dispatch.h quant.h tensor.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/test_iq3xxs_cols.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-iq3xxs-cols
check-iq3xxs-cols: test_iq3xxs_cols
	./test_iq3xxs_cols

# vec_dot_iq2_xxs_q8_k_cols() and sgemm_iq2_xxs_q8_k_best(): the decode-once multi-column
# IQ2_XXS dot must be bit-identical to the per-column vec_dot_iq2_xxs_q8_k(), and the table
# fn_gemm must match below the R8 gate.
test_iq2xxs_cols: tests/test_iq2xxs_cols.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) type_dispatch.h quant.h tensor.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/test_iq2xxs_cols.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-iq2xxs-cols
check-iq2xxs-cols: test_iq2xxs_cols
	./test_iq2xxs_cols

test_iq2s_cols: tests/test_iq2s_cols.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) type_dispatch.h quant.h tensor.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/test_iq2s_cols.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-iq2s-cols
check-iq2s-cols: test_iq2s_cols
	./test_iq2s_cols

# IQ2_XS multi-column dot. The kernel did not exist, so IQ2_XS had no fn_gemm
# and every IQ2_XS expert in a MoE prefill ran the row-parallel GEMV (one full
# weight decode per row and token). DeepSeek-V4.1 uses IQ2_XS for the DOWN
# projections of layers 30-39.
test_iq2xs_cols: tests/test_iq2xs_cols.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) type_dispatch.h quant.h tensor.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/test_iq2xs_cols.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-iq2xs-cols
check-iq2xs-cols: test_iq2xs_cols
	./test_iq2xs_cols

bench_iq2xxs_gemm: tests/bench_iq2xxs_gemm.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) type_dispatch.h quant.h tensor.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/bench_iq2xxs_gemm.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

# The vectorized IQ3_XXS group decode in the R8 engines must give byte-identical GEMM output
# to the reference scalar decode (PICOLM_IQ3_VDEC=0), for r8v and r8t, all column counts.
test_iq3xxs_vdec: tests/test_iq3xxs_vdec.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) type_dispatch.h quant.h tensor.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/test_iq3xxs_vdec.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-iq3xxs-vdec
check-iq3xxs-vdec: test_iq3xxs_vdec
	./test_iq3xxs_vdec

# The BF16 GEMMs unroll their k loop and finish the remainder separately, so a
# mismatch between the loop advance and the number of emitted steps silently
# skips a slice of k (and still returns plausible numbers). This checks every
# k-shape against a double-precision reference. The AVX-512 kernels are the ones
# that unroll; other builds still run the test via the scalar/tail paths.
test_sgemm_bf16_tail: tests/test_sgemm_bf16_tail.c quant.c $(SGEMM_SRCS)
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -o $@ tests/test_sgemm_bf16_tail.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-sgemm-bf16
check-sgemm-bf16: test_sgemm_bf16_tail
	./test_sgemm_bf16_tail

test_glm5_moe_ep: tests/test_glm5_moe_ep.c model_glm5.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ tests/test_glm5_moe_ep.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-glm5-moe-ep
check-glm5-moe-ep: test_glm5_moe_ep
	./test_glm5_moe_ep perttoken
	./test_glm5_moe_ep

test_glm5_pf_par: tests/test_glm5_pf_par.c model_glm5.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ tests/test_glm5_pf_par.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-glm5-pf-par
check-glm5-pf-par: test_glm5_pf_par
	./test_glm5_pf_par

test_glm5_dense_batch: tests/test_glm5_dense_batch.c model_glm5.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ tests/test_glm5_dense_batch.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-glm5-dense-batch
check-glm5-dense-batch: test_glm5_dense_batch
	./test_glm5_dense_batch

test_glm5_kda_split: tests/test_glm5_kda_split.c model_glm5.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ tests/test_glm5_kda_split.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-glm5-kda-split
check-glm5-kda-split: test_glm5_kda_split
	./test_glm5_kda_split

test_glm5_pfprof: tests/test_glm5_pfprof.c model_glm5.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/test_glm5_pfprof.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-glm5-pfprof
check-glm5-pfprof: test_glm5_pfprof
	./test_glm5_pfprof

# DSA k-pool selector invariants (causal, bounded, sorted, deduped).
test_glm5_dsa: tests/test_glm5_dsa.c model_glm5.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ tests/test_glm5_dsa.c model_glm5.c model_moe.c model_ssm.c model_kv_cache.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

# kvcache_save() token-writer chunking (standalone; no model needed).
# Built with ASan+UBSan because the bug it guards was an overrun of a
# fixed alloca buffer and a misaligned store.
test_kvcache_tokwrite: tests/test_kvcache_tokwrite.c
	$(CC) -O2 -g -fsanitize=address,undefined -o $@ tests/test_kvcache_tokwrite.c

.PHONY: check-kvcache-tokwrite
check-kvcache-tokwrite: test_kvcache_tokwrite
	./test_kvcache_tokwrite

# Horizontal SIMD reduction regression. Catches the hreduce256_ps bug that made
# AVX2 builds compute 0.75x SSM dot products (lanes 3 and 7 dropped, lane 0
# double-counted). Built for AVX2 specifically -- the AVX-512 build never used
# this helper.
test_hreduce: tests/test_hreduce.c model.h model_internal.h
	$(CC) $(TEST_NATIVE_CFLAGS) -O2 -I. -o $@ $< -lm

.PHONY: check-hreduce
check-hreduce:
ifeq ($(shell uname -m),x86_64)
	$(MAKE) test_hreduce
	./test_hreduce
else
	@echo "SKIP check-hreduce (x86_64 only)"
endif

.PHONY: check-glm5-dsa
check-glm5-dsa: test_glm5_dsa
	./test_glm5_dsa

.PHONY: check-glm5-snapshot
check-glm5-snapshot: test_glm5_snapshot
	./test_glm5_snapshot

# Tiled-vs-grouped attention regression sweep (rebuilds the test first).
.PHONY: check-attn
check-attn: test_attn_diff
	./tests/test_attn_diff_sweep.sh ./test_attn_diff

# Decode attention (blocked softmax + split-KV) vs reference: correctness + timing.
test_attn_decode: test_attn_decode.c model_attention.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) model.h model_internal.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ test_attn_decode.c model_attention.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-attn-decode
check-attn-decode: test_attn_decode
	./tests/test_attn_decode_sweep.sh ./test_attn_decode

# Thread-pool stress test (spin-then-sleep barrier): thread counts x spin budgets,
# verifies every dispatch; TSAN=1 additionally builds/runs it under ThreadSanitizer.
test_pool_stress: test_pool_stress.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) tensor.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -o $@ test_pool_stress.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

.PHONY: check-pool
check-pool: test_pool_stress
	./tests/test_pool_stress_sweep.sh ./test_pool_stress
ifdef TSAN
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O2 -fsanitize=thread -o test_pool_stress_tsan test_pool_stress.c tensor.c type_dispatch.c quant.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++
	for c in "3 5" "4 0" "8 50" "24 500"; do set -- $$c; PICOLM_POOL_SPIN_US=$$2 ./test_pool_stress_tsan $$1 600 7 2>&1 | grep -q "WARNING: ThreadSanitizer" && { echo "TSAN warning nt=$$1 spin=$$2"; exit 1; }; done; echo "tsan clean"
endif

# ---------------------------------------------------------------------------
# check-all: every self-contained regression suite that needs no model file.
#
# This is the list CI runs (see .github/workflows/ci.yml), so local and CI stay
# in sync -- add new suites here rather than in the workflow.
#
# Deliberately excluded:
#   - anything needing a GGUF (model-dependent; see tests/README-model-matrix.md)
#   - GPU backends (need nvcc / Vulkan SDK / Apple toolchain; see TODO(backend-ci))
# ---------------------------------------------------------------------------
.PHONY: check-q6-k-r4
check-q6-k-r4: test_q6_k_r4
	./test_q6_k_r4

.PHONY: check-r4-gemv
check-r4-gemv: check_r4_gemv
	./check_r4_gemv

.PHONY: check-iq-gemv
check-iq-gemv: check_iq_gemv
	./check_iq_gemv

.PHONY: check-iq3xxs-r4
check-iq3xxs-r4: check_iq3xxs_r4
	./check_iq3xxs_r4

.PHONY: check-quant
check-quant: test_quant
	./test_quant

.PHONY: check-rowinterleave
check-rowinterleave: test_rowinterleave
	./test_rowinterleave

.PHONY: check-all
# check-simd-diff is deliberately NOT in check-all: it builds a second
# (scalar) picolm, which would clash with check-all-san's sanitizer build and
# roughly double check-all's cost. CI runs it as its own step.
check-all: check-hreduce check-kvcache-tokwrite check-quant check-q6-k-r4 \
           check-attn-tail \
           check-rowinterleave check-r8-simd check-r4-gemv check-iq3xxs-r4 check-iq-gemv \
           check-batch1 check-sgemm-bf16 \
           check-glm5-dsa check-glm5-snapshot check-attn check-attn-decode check-pool
	@echo ""
	@echo "=== check-all: all self-contained suites passed ==="

# ---------------------------------------------------------------------------
# check-simd-diff: the SIMD build and a scalar build must agree, byte for byte.
#
# This is the check that found the zeroed-R8-kernels bug: vec_dot_q4_0_r8_q8_2_avx2
# and vec_dot_q8_0_r8_q8_0_avx2 returned zeros when AVX2 was absent, so models
# carrying Q4_0_R8 / Q8_0_R8 decoded to garbage on a scalar build while the SIMD
# build was fine. Nothing crashed and nothing warned.
#
# Unlike check-oracle, the scalar build is REQUIRED here, not optional -- an
# optional comparison is how that bug survived. Build it with `make
# build-scalar-ref` (also done automatically by this target).
# ---------------------------------------------------------------------------
.PHONY: check-simd-diff
check-simd-diff:
	@test -x ./picolm || { echo "error: build ./picolm first"; exit 2; }
	@# Compare against a freshly built scalar reference. A STALE picolm_scalar is
	@# the dangerous case, not a missing one: it would test yesterday's code and
	@# pass while today's is broken. So always rebuild -- it is a single cheap
	@# target, and correctness here is worth more than the seconds.
	@$(MAKE) --no-print-directory build-scalar-ref
	@PICOLM=./picolm SCALAR=./picolm_scalar tools/simd_diff.sh

# ---------------------------------------------------------------------------
# check-oracle: differential test on a generated dummy-oracle model.
#
# A random-weight model produces gibberish, but the gibberish must be the SAME
# gibberish on every code path. Compares the fast paths against their own
# fallbacks, and the SIMD build against a scalar build. Needs gguf-py
# (pip install gguf) to generate the model; skipped with a note if absent.
#
# This is the only test that covers the full model pipeline end to end with
# interleaved (type 220) weights, including the SSM alpha/beta per-head row
# walk and the R8 prefill GEMM that the two shipped IQ4_NL_R4 bugs lived in.
# ---------------------------------------------------------------------------
ORACLE_MODEL ?= /tmp/qwen35_tiny_r4.gguf

.PHONY: oracle-model
oracle-model:
	@python3 -c 'import gguf' 2>/dev/null || { \
		echo "SKIP: gguf-py not installed (pip install gguf)"; exit 1; }
	python3 tools/mk_qwen35_tiny_r4.py -o $(ORACLE_MODEL)

.PHONY: check-oracle
check-oracle:
	@python3 -c 'import gguf' 2>/dev/null || { \
		echo "SKIP check-oracle: gguf-py not installed (pip install gguf)"; \
		exit 0; }
	@test -f $(ORACLE_MODEL) || $(MAKE) oracle-model
	@test -x ./picolm || { echo "error: build ./picolm first"; exit 2; }
	@if [ -x ./picolm_scalar ]; then \
		PICOLM=./picolm SCALAR=./picolm_scalar tools/oracle_check.sh -m $(ORACLE_MODEL); \
	else \
		echo "NOTE: ./picolm_scalar not built -- SIMD-vs-scalar comparison skipped."; \
		echo "      Run 'make build-scalar-ref' to cover the interleaved-row path."; \
		PICOLM=./picolm tools/oracle_check.sh -m $(ORACLE_MODEL); \
	fi

# Scalar reference binary used by check-oracle for the SIMD-vs-scalar diff.
# Built in its own object directory: the main .o files are compiled with SIMD
# flags and reusing them would silently produce another SIMD binary.
.PHONY: build-scalar-ref
build-scalar-ref:
	@echo "building scalar reference in build-scalar/ ..."
	@rm -rf build-scalar && mkdir -p build-scalar
	@cp $(SRCS) build-scalar/
	@cp *.h build-scalar/ 2>/dev/null || true
	@cp -r compat build-scalar/ 2>/dev/null || true
	@cp Makefile build-scalar/
	@$(MAKE) -C build-scalar TARGET=picolm_scalar \
		CFLAGS="$(CFLAGS) -mno-sse2 -mno-avx" picolm_scalar
	@cp build-scalar/picolm_scalar ./picolm_scalar
	@echo "built ./picolm_scalar (scalar reference)"

# ---------------------------------------------------------------------------
# check-r4-model: real-text models that exercise the quantization kernels.
#
# Two COMMITTED models, both ~300 KB and both verified coherent against ik's
# llama-cli so they are a real differential fixture and not just a
# self-consistency check:
#
#   models/stories260K-r4.gguf       7 distinct types, 16 of them type 220.
#                                    The R4/R8 prefill GEMM gets real coverage.
#   models/stories260K-stuffed.gguf 11 distinct types spread across the 32
#                                    quantized slots (q4_1, q5_0, q5_1, q6_0,
#                                    iq4_nl, q8_0, q4_0, q4_0_r8, iq4_nl_r4,
#                                    F16, F32).
#
# They are checked in on purpose: they cannot be rebuilt in CI, because that
# needs stories260K-f32.gguf plus a working llama-quantize, and reproducing the
# exact type mix requires ik_llama's `--custom-q`. Committing 300 KB each is far
# cheaper than that dependency.
#
# `make stories-r4-model` regenerates them (byte-identical) when ik_llama and
# the f32 source are available; see tools/mk_stories_r4.sh for why the mixes are
# what they are.
#
# MIN_TYPES is enforced, not advisory. A narrowing fixture is a silent coverage
# loss: an earlier 11-type build had q4_1 on a single tensor, and deleting
# Q4_1's kernel from the dispatch table did not change the output by one byte.
#
# Complements check-oracle (generated, random weights, gibberish is fine) with
# models that must actually say plausible English *and* carry the expected mix.
# ---------------------------------------------------------------------------
STORIES_F32 ?= $(HOME)/llm/stories260K-f32.gguf
QUANTIZE    ?= $(HOME)/iklcpp-2026-10-28/llama-quantize
# llama-quantize is routinely built against a newer libstdc++ than the system
# runtime; without this it fails with GLIBCXX/CXXABI version errors.
QUANTIZE_LIBS ?= $(HOME)/gcc-15/lib64:$(HOME)/ik_llama.cpp/build/src:$(HOME)/ik_llama.cpp/build/ggml/src
R4_MODEL    ?= ../models/stories260K-r4.gguf
STUFFED_MODEL ?= ../models/stories260K-stuffed.gguf
# Distinct tensor-type floor for each fixture. Bump deliberately; never lower.
R4_MIN_TYPES     ?= 7
STUFFED_MIN_TYPES ?= 12

.PHONY: check-r4-model
check-r4-model:
	@test -x ./picolm || { echo "error: build ./picolm first"; exit 2; }
	@test -f "$(R4_MODEL)" || { \
		echo "error: $(R4_MODEL) missing. It is committed; restore it with"; \
		echo "       git checkout -- models/stories260K-r4.gguf"; exit 2; }
	@echo "--- $(R4_MODEL) (expect >= $(R4_MIN_TYPES) distinct types)"
	@MIN_TYPES=$(R4_MIN_TYPES) tests/check_r4_model.sh "$(R4_MODEL)" ./picolm
	@test -f "$(STUFFED_MODEL)" || { \
		echo "error: $(STUFFED_MODEL) missing. It is committed; restore it with"; \
		echo "       git checkout -- models/stories260K-stuffed.gguf"; exit 2; }
	@echo "--- $(STUFFED_MODEL) (expect >= $(STUFFED_MIN_TYPES) distinct types)"
	@MIN_TYPES=$(STUFFED_MIN_TYPES) tests/check_r4_model.sh "$(STUFFED_MODEL)" ./picolm

# Regenerate the committed model from source. Needs ik_llama's llama-quantize
# and stories260K-f32.gguf; skips with a note if either is absent.
.PHONY: stories-r4-model
stories-r4-model:
	@test -f "$(STORIES_F32)" || { \
		echo "SKIP: $(STORIES_F32) not found (set STORIES_F32=...)"; exit 1; }
	@test -x "$(QUANTIZE)" || { \
		echo "SKIP: $(QUANTIZE) not found (set QUANTIZE=...)"; exit 1; }
	F32="$(STORIES_F32)" QUANTIZE="$(QUANTIZE)" \
		QUANTIZE_LIBS="$(QUANTIZE_LIBS)" \
		tools/mk_stories_r4.sh -o "$(R4_MODEL)"

gguf_be_swap: util/gguf_be_swap.c
	$(CC) -O2 -std=c99 -o $@ util/gguf_be_swap.c -lm

gguf_q40_i8_convert: util/gguf_q40_i8_convert.c
	$(CC) -O2 -std=c99 -o $@ util/gguf_q40_i8_convert.c -lm

# Q8_0 prefill GEMM benchmark: current picolm_sgemm_d vs the Q8_0_R8 AVX2 kernel vs raw VNNI peak.
# usage: ./bench_q8_gemm [m n k reps threads]   e.g.  ./bench_q8_gemm 14336 512 4096 3 24
bench_q8_gemm: bench_q8_gemm.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) quant.h sgemm.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ bench_q8_gemm.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

# Legacy-quant (Q8_0/Q4_0/IQ4_NL/Q5_0) prefill GEMM + decode dot bench and check.
# usage: ./bench_qgemm check ;  ./bench_qgemm iq4_nl 4096 512 4096 3 1 ;  ./bench_qgemm all
bench_qgemm: bench_qgemm.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) quant.h sgemm.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ bench_qgemm.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

# IQ6_K prefill GEMM: decode-once R8 kernel vs the 1x2 tile kernel (correctness + GOPS).
# usage: ./bench_iq6k_gemm check ;  ./bench_iq6k_gemm 14336 512 4096 3 24
bench_iq6k_gemm: bench_iq6k_gemm.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) quant.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ bench_iq6k_gemm.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

# IQ3_S prefill GEMM: decode-once R8 (AVX2 + VNNI) vs per-column GEMV.
#   ./bench_iq3s_gemm check
#   ./bench_iq3s_gemm [m n k reps threads]       e.g. 16384 126 7168 3 24
bench_iq3s_gemm: bench_iq3s_gemm.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) quant.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ bench_iq3s_gemm.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

# K-quant baseline and Q6_K/Q3_K table-GEMM check: ./bench_kq [m n k reps] ;  ./bench_kq check
bench_kq: bench_kq.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) quant.h sgemm.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ bench_kq.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

# Prefill GEMM THREAD-SCALING probe (no model file needed). Runs one picolm_sgemm_d
# through the real thread pool at several -j values and reports per-thread GOPS,
# parallel efficiency and the cost of an empty barrier. Use it to tell a slow
# kernel apart from a thread-scaling problem (the Spark-X2.5 case).
# usage: ./probes/gemm_thread_bench ;  ./probes/gemm_thread_bench -m 6656 -n 103 -k 2048 -t q8_0 -j 24
#        ./probes/gemm_thread_bench -c          (correctness across thread counts)
.PHONY: gemm_thread_bench
probes/gemm_thread_bench: probes/gemm_thread_bench.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) quant.h sgemm.h tensor.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ probes/gemm_thread_bench.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++
gemm_thread_bench: probes/gemm_thread_bench

# ik-style / R4 K-quant table GEMM timing: ./bench_ik [m n k reps]
bench_ik: bench_ik.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) quant.h sgemm.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ bench_ik.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

# decode (GEMV) cost per row for every quant type with a table fn_gemv: ./bench_gemv [rows k reps]
bench_gemv: bench_gemv.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) quant.h sgemm.h
	$(CC) $(TEST_NATIVE_CFLAGS) -I. -O3 -o $@ bench_gemv.c quant.c type_dispatch.c tensor.c $(SGEMM_SRCS) -lm -lpthread -fopenmp -lstdc++

# ============================================================================
# ---- MSVC (Windows, native CMD) --------------------------------------------
#
#   make msvc              C-only. SIMD autodetected from the CPU (cached).
#   make msvc SIMD=avx2    force a tier: avx512 | avx2 | avx | sse2
#   make msvc-gpu          + CUDA backend (nvcc autodetected)
#   make msvc-clean        drop the cached CPU probe
#
# Works from a plain CMD prompt or FAR Manager. No MSYS2 needed by users --
# MSYS2 appears only in CI, and only to supply GNU make. All the real work is
# in tools/msvc_build.bat, which does its own VS/CUDA discovery with vswhere
# and can also be run by hand for debugging.
#
# Why the work is in a .bat and not here: GNU make's $(shell) mangles quotes on
# Windows ("..." arrives as \"..."), so path discovery cannot live in make.
# That mangling is what made the old `hunger` target so hard to fix.
#
# Requires GNU make. nmake cannot parse this Makefile at all (no $(shell),
# no $(call), no :=) -- that was already true of every other target; the
# guard below just turns 40 confusing errors into one readable line.
# ============================================================================

# SIMD=... on the command line (documented form) wins over MSVC_SIMD=... .
# Both are accepted so `make msvc SIMD=avx2` and `make msvc MSVC_SIMD=avx2`
# behave identically; native means "probe the CPU once and cache it".
ifneq ($(SIMD),)
MSVC_SIMD := $(SIMD)
endif
MSVC_SIMD ?= native

.PHONY: msvc msvc-gpu msvc-viz msvc-gpu-viz msvc-bench msvc-bench-gpu msvc-selftest msvc-selftest-gpu msvc-clean

# GNU make defines MAKE_VERSION at startup; nmake never gets this far anyway.
ifeq ($(MAKE_VERSION),)
msvc msvc-gpu:
	@echo "ERROR: this Makefile needs GNU make (gmake). nmake cannot parse it." >&2
	@exit 1
else
# The recipe below must work under BOTH shells GNU make might choose:
#   * MSYS2/Cygwin gmake  -> SHELL=/bin/sh  (needs sh.exe reachable)
#   * native cmd.exe      -> when sh.exe is not on PATH
# A POSIX env-prefix ("VAR=x cmd ...") is invalid in cmd, and
# "set VAR=x&& cmd" is invalid in sh. So the tier/GPU settings are passed as
# ARGUMENTS to the batch file, which is the only form both shells agree on.
# The batch file parses them itself (see its argument handling).
MSVC_CMD ?= cmd.exe

# Three cmd/sh interop details, each learned the hard way. Do not "simplify"
# these away:
#   1. "cmd /c tools/x.bat" is parsed as a COMMAND NAMED "tools" -- a bare /c
#      argument with a forward slash is not a path. Use backslashes + "call".
#   2. When make runs the recipe through sh.exe (MSYS2 gmake does), sh
#      word-splits arguments containing "=" at the "=", so "--simd=avx2"
#      arrives at cmd as two arguments. The separator is ":" instead.
#   3. No POSIX env-prefix ("VAR=x cmd ...") and no "set VAR=x&&" -- neither is
#      valid in both shells. Options are passed as plain arguments, which both
#      shells agree on.
# Script path notes (each one cost a debugging round):
#   * Forward slashes: "cmd /c tools/x.bat" is parsed as a COMMAND NAMED
#     "tools", so a bare /c argument must use backslashes.
#   * A single backslash in the Makefile recipe is what reaches cmd. Writing
#     "tools\\msvc_build.bat" in the recipe escapes to a DOUBLE backslash in
#     the command line, which cmd accepts but which makes %~dp0 resolve
#     against the wrong directory when the recipe runs via MSYS2 sh.exe --
#     the script then built in the parent dir and could not find its probe.
#     A forward-slash path is therefore used and MSYS2_ARG_CONV_EXCL is passed
#     from the recipe so MSYS2 does not rewrite it into a POSIX path.
#   * No absolute path: $(CURDIR) is POSIX-style on MSYS2 (/d/...) and cmd
#     cannot open that, and cygpath is not on a plain Windows PATH.
MSVC_BAT := tools/msvc_build.bat

msvc:
	@MSYS2_ARG_CONV_EXCL="*" "$(MSVC_CMD)" /c call $(MSVC_BAT) --simd:$(MSVC_SIMD)

msvc-gpu:
	@MSYS2_ARG_CONV_EXCL="*" "$(MSVC_CMD)" /c call $(MSVC_BAT) --simd:$(MSVC_SIMD) --gpu

# Embedded VNC viewer. Mirrors `make viz` on the Unix side; adds viz.c and
# -DPICOLM_VIZ. Combines with the SIMD and GPU options.
msvc-viz:
	@MSYS2_ARG_CONV_EXCL="*" "$(MSVC_CMD)" /c call $(MSVC_BAT) --simd:$(MSVC_SIMD) --viz

msvc-gpu-viz:
	@MSYS2_ARG_CONV_EXCL="*" "$(MSVC_CMD)" /c call $(MSVC_BAT) --simd:$(MSVC_SIMD) --gpu --viz

# KV-streaming micro-benchmarks: builds and RUNS tests/cpuattn_bench.cpp (CPU attention over the cold KV: correctness +
# cost per decode token) and, with -gpu, tests/gpu_handoff_bench.cu (CPU<->GPU hand-off latency). Prints a result block.
msvc-bench:
	@MSYS2_ARG_CONV_EXCL="*" "$(MSVC_CMD)" /c call $(MSVC_BAT) --simd:$(MSVC_SIMD) --bench

msvc-bench-gpu:
	@MSYS2_ARG_CONV_EXCL="*" "$(MSVC_CMD)" /c call $(MSVC_BAT) --simd:$(MSVC_SIMD) --bench --gpu
endif

# Verify the environment the MSVC build assumes, without compiling anything.
# Every check here corresponds to a failure mode that once produced a SILENT
# wrong build (wrong cwd -> tier silently SSE2; ignored SIMD=; missing nvcc).
msvc-selftest:
	@MSYS2_ARG_CONV_EXCL="*" "$(MSVC_CMD)" /c call $(MSVC_BAT) --selftest --simd:$(MSVC_SIMD)

msvc-selftest-gpu:
	@MSYS2_ARG_CONV_EXCL="*" "$(MSVC_CMD)" /c call $(MSVC_BAT) --selftest --gpu --simd:$(MSVC_SIMD)

msvc-clean:
	@-del /q .msvc_cpu 2>NUL || true
