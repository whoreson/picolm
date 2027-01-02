#ifndef MODEL_H
#define MODEL_H

#include "quant.h"
#include <stdint.h>
#include <stddef.h>

#define GGUF_MAGIC 0x46554747
#define MAX_LAYERS 128

/* GGUF format is always little-endian. On big-endian platforms, swap. */
#if defined(__APPLE__) && defined(__ppc__)
/* Mac OS X PPC: use libkern byte-order functions */
#include <libkern/OSByteOrder.h>
#define GGUF_LE32(v) OSSwapInt32(v)
#define GGUF_LE64(v) OSSwapInt64(v)
#define GGUF_LE16(v) OSSwapInt16(v)
#elif defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#include <byteswap.h>
#define GGUF_LE32(v) __builtin_bswap32(v)
#define GGUF_LE64(v) __builtin_bswap64(v)
#define GGUF_LE16(v) __builtin_bswap16(v)
#elif defined(__BIG_ENDIAN__)
/* GCC < 4.6 (e.g. WiiLinux GCC 4.3.2) defines __BIG_ENDIAN__ but not
 * __BYTE_ORDER__. __builtin_bswap32/64 since GCC 4.3, but __builtin_bswap16
 * was added in GCC 4.5. Use manual swap for 16-bit. */
#define GGUF_LE32(v) __builtin_bswap32(v)
#define GGUF_LE64(v) __builtin_bswap64(v)
#define GGUF_LE16(v) (((uint16_t)(v) >> 8) | ((uint16_t)(v) << 8))
#else
#define GGUF_LE32(v) (v)
#define GGUF_LE64(v) (v)
#define GGUF_LE16(v) (v)
#endif

/* Magic for KV cache files */
#define KVCACHE_MAGIC 0x4B564350  /* "KVCP" */

/* ---- Configuration ---- */

typedef struct {
    int n_embd;         /* embedding dimension (e.g. 2048) */
    int n_ffn;          /* feed-forward hidden size (e.g. 5632) */
    int n_heads;        /* number of attention heads (e.g. 32) */
    int n_kv_heads;     /* number of KV heads for GQA (e.g. 4) */
    int n_layers;       /* number of transformer layers (e.g. 22) */
    int vocab_size;     /* vocabulary size (e.g. 32000) */
    int is_qwen;        /* 1 if model architecture is qwen3/qwen35 */
    int is_gemma3n;     /* 1 if model architecture is gemma3n */
    int is_gpt2;        /* 1 if model architecture is gpt2 */
    int is_stablelm;    /* 1 if model architecture is stablelm (Clio) */
    int is_gptneox;     /* 1 if model architecture is gptneox (Krake v2) */
    int use_parallel_residual; /* 1 if attention and FFN use parallel residuals (StableLM, GPTNeoX) */
    int is_tekken;      /* 1 if tokenizer.ggml.pre == "tekken" (Mistral Tekken tokenizer,
                            e.g. Mistral-Nemo-2407). GPT-2-style BPE vocab/merges but with
                            Tekken's own pretokenizer regex; see qwen_tokenize.c. */
    int is_glm4_tok;    /* 1 if tokenizer.ggml.pre == "glm4" (GLM-4/5 BPE with \p{N}{1,3}
                            digit grouping; see qwen_tokenize.c QWEN_PRETOK_GLM4). */
    int is_glm5;        /* 1 if model architecture is glm5next / glm5-next */
    int is_deepseek2;   /* 1 if model architecture is deepseek2 (DeepSeek V3) */
    int is_glm4moe;     /* 1 if model architecture is glm4moe (GLM-4.5 / 4.5-Air):
                            GQA attention with Q/K/V biases and partial NEOX RoPE,
                            n_layer_dense_lead dense FFN layers, then MoE with a
                            sigmoid router + expert bias (exp_probs_b), normalised
                            top-k weights times expert_weights_scale, one shared
                            expert. Trailing NextN (MTP) layer is skipped. The keys
                            are parsed through the qwen35moe matchers. */
    /* ---- DeepSeek V3 (GGUF arch "deepseek2") ----
     * MLA attention with partial RoPE + MoE FFN. Reuses the GLM-5 fields
     * glm5_q_lora / glm5_kv_lora / glm5_moe_scale / glm5_moe_norm /
     * n_layer_dense_lead / n_expert* / n_ff_exp / n_ff_shexp, since the
     * semantics are identical. glm5_mla_head_dim holds
     * attention.key_length (192), i.e. nope + rope. The fields below are
     * genuinely DeepSeek-specific. */
    int ds2_head_v;     /* attention.value_length (128) */
    int ds2_nope;       /* key_length - rope.dimension_count (128) */
    int ds2_rope;       /* rope.dimension_count (64) */
    int ds2_has_q_lora;  /* 1 if q_lora_rank > 0 (else "lite": direct attn_q) */
    int ds2_wkv_b_split; /* 1 if the GGUF ships attn_k_b/attn_v_b separately */
    int is_spark25;     /* 1 if model architecture is spark2_5 */
    int is_granite;     /* 1 if model architecture is granite (IBM Granite 4.x) */
    int is_mistral3;    /* 1 if model architecture is mistral3 (Mistral/Ministral 3) */
    int is_gemma4;      /* 1 if model architecture is gemma4 (own load/forward path, model_gemma4.c) */
    int is_ergo;        /* 1 if model architecture is ergo (Amazon Ergo) */
    int is_deepseek41;  /* 1 if model architecture is deepseek41 (DeepSeek V4.1) */
    int is_kimi_k2;     /* 1 if tokenizer.ggml.pre == "kimi-k2" (Kimi K2, vocab-only BPE) */
    /* Hieronymus-2.4M: tiny Windows-3.1 transformer (safetensors). n_layers
     * holds the number of PASSes (layer_passes, e.g. 9 for the 7 physical
     * blocks with layers 2,3 looped once more); each pass has its own KV
     * cache. See model_hieronymus.c. */
    int is_hieronymus;
    int hiero_relu2;      /* 1 = ReLU^2 FFN (Hieronymus default) */
    int hiero_loop_start; /* loop [LS,LE) executed LT times (Hieronymus) */
    int hiero_loop_end;
    int hiero_loop_times;
    /* Hieronymus loop/engram metadata, carried through the config so it survives
     * the weights-struct memset in the GGUF tensor-loading pass (which wipes
     * m->weights.hiero). Copied into m->weights.hiero after the memset. */
    int   hiero_n_loop;
    int   hiero_loop_pass[8];
    int   hiero_eng_vlayer;
    int   hiero_eng_buckets;
    int   hiero_eng_dim;
    /* Hieronymus-9.9M (arch "v3"): peri-LN, Canon-A conv, value-residual,
     * headwise gate and 4-site prime-modulo PLE. All flags are off for the
     * 2.4M model. See model_hieronymus.c. */
    int hiero_v3;
    int hiero_peri_ln;
    int hiero_canon_a;
    int hiero_val_res;
    int hiero_head_gate;
    int hiero_ngram_ple;
    int hiero_qk_norm;
    int hiero_ple_sites[16];
    int hiero_n_ple_sites;
    int hiero_ple_edim;
    int hiero_ple_head_dim;
    int hiero_ple_primes[8];
    /* Daughter (EIM1): 640K-param char-level Chinese poetry transformer
     * (OpenAI "Surprising agent behavior in EIM1" sampler). Safetensors,
     * config.json carries {config:{vocab,width,period,heads,layers}, vocab[]}.
     * See model_daughter.c. */
    int is_daughter;
    /* Falcon-H1: hybrid attn + Mamba2 (every layer).
     * 24/36/66/32/44/72 layer family. Every layer has both attention
     * and SSM (Mamba2), so is_attn_layer==1 on all layers. */
    int is_falcon_h1;
    int is_muse_glimmer;  /* 1 if model architecture is muse-glimmer (Muse Glimmer 1.5) */
    int daughter_period;   /* context window (128); the forward slides it */
    /* general.architecture exactly as spelled in the GGUF ("" if unknown).
     * Only used for reporting: --list-kv already shows it, and the qprobe
     * dumps must name the same arch as the llama.cpp reference or the
     * comparator refuses to diff them ("qwen35" vs "qwen35moe" was enough
     * to block every non-Qwen4 qprobe run). */
    char arch_name[32];
    /* Model-specified scaling factors (Granite 4.x stores these explicitly).
     * 0.0 / 1.0f = default (no scaling). Applied in model_forward_range(). */
    float attn_score_scale; /* attention-logit scale; 0 = 1/sqrt(head_dim) */
    float embd_scale;       /* embedding output scale (default 1.0) */
    float logit_scale;      /* final logits scale (default 1.0) */
    int rope_dim_swa;   /* RoPE dim for SWA layers (0=inherit rope_dim) */
    int max_seq_len;    /* maximum sequence length (e.g. 2048) */
    int head_dim;       /* = n_embd / n_heads */
    float rope_freq_base; /* RoPE theta base (e.g. 10000.0) */
    float rms_norm_eps;   /* RMS norm epsilon (e.g. 1e-5) */
    int rope_type;        /* 0=llama pairwise, 1=qwen2 interleaved */
    int rope_dim;         /* RoPE dimension (default=head_dim) */
    /* RoPE scaling parameters (from GGUF + optional CLI overrides).
     * See init_rope_tables() in model_core.c for how these combine. */
    int rope_scaling_type;      /* 0=none, 1=linear, 2=yarn, 3=longrope */
    float rope_freq_scale;      /* freq_scale for linear/YaRN (default 1.0) */
    float rope_attn_factor;     /* Model-level attn magnitude factor (default 1.0) */
    float rope_beta_fast;       /* YaRN beta_fast (default 32.0) */
    float rope_beta_slow;       /* YaRN beta_slow (default 1.0) */
    uint32_t rope_ctx_orig;     /* YaRN original context length (default=n_ctx_train, i.e. max_seq_len as parsed from GGUF) */
    float rope_yarn_log_mul;    /* YaRN log multiplier (default 0.0; DeepSeek-V2-style mscale) */
    float rope_ext_factor;      /* YaRN ext_factor (-1.0=unset, resolved to 1.0 for yarn / 0.0 otherwise) */
    float rope_yarn_attn_factor;/* YaRN attn factor from GGUF/CLI (default 1.0) */
    float rope_scaling_alpha;   /* NTK-aware alpha (unused; kept for completeness/XDRoPE) */
    int rope_finetuned;         /* 1 if model was fine-tuned for extended context */
    int alignment;      /* GGUF data alignment */
    gguf_type_t weight_type; /* default weight quantization type */
    /* SSM parameters (Qwen3.5) */
    int has_ssm;            /* 1 if model has SSM layers */
    int ssm_d_conv;         /* convolution kernel size */
    int ssm_d_state;        /* state size (= head_k_dim) */
    int ssm_n_group;        /* group count (= n_k_heads) */
    int ssm_dt_rank;        /* time step rank (= n_v_heads) */
    int ssm_d_inner;        /* inner size (= value_dim) */
    uint8_t layer_type[MAX_LAYERS]; /* 0=attention, 1=SSM */
    /* MTP (Multi-Token Prediction) - Qwen3.5 second release and later.
     * MTP layers sit at the end of the layer list (layers n_active..n_layers-1).
     * They have "nextn." tensors (e.g. blk.N.nextn.eh_proj, blk.N.nextn.enorm).
     * During generation, MTP layers are skipped in model_forward().
     * Full MTP support planned: run MTP layers on output embedding to produce
     * N candidate tokens, verify with fast forward pass (speculative decoding). */
    int has_mtp;              /* 1 if model has MTP layers */
    int n_mtp_layers;         /* number of MTP layers at the end of layer list */
    /* MoE parameters (Qwen3.6-35B-A3B = qwen35moe architecture) */
    int has_moe;              /* 1 if model is MoE */
    int n_expert;             /* total number of experts (256) */
    int n_expert_used;        /* top-K experts per token (8) */
    int n_ff_exp;             /* per-expert FFN hidden dim (512) */
    int n_ff_shexp;           /* shared expert FFN hidden dim (512) */
    int n_layer_dense_lead;   /* GLM-5: first N layers use dense FFN (3) */
    /* Generic MoE routing knobs (DeepSeek V3, future V4). 0 means "unset":
     * callers fall back to the architecture-specific default. */
    int expert_gating_func;   /* 0=softmax, 1=sqrt_softplus, 2=sigmoid; 0 if unset */
    int n_expert_shared;      /* shared-expert count (DeepSeek V3 = 1); 0 if unset */
    /* Gemma-3n specific */
    int n_altup;              /* number of altup copies (default 4) */
    int i_altup_act;          /* active altup index (default 0) */
    int laurel_rank;          /* LAUREL low-rank bottleneck dimension */
    int n_embd_altup;         /* per-layer input dimension (n_embd_altup = 256) */
    int n_layer_kv_from_start;/* number of layers with KV cache from start */
    float f_final_logit_softcapping; /* final logit soft-capping (0=disabled) */
    int n_layer_sparsity;     /* number of layers using activation sparsity (Gemma-3n) */
    float f_sparsity_std_mul; /* sparsity std multiplier (Gemma-3n) */
    int n_swa;                /* default/global sliding window attention size (0=disabled) */
    int swa_period;           /* SWA pattern period (e.g. 5 for Gemma-3n, derived fallback) */
    float rope_freq_base_swa; /* RoPE freq base for SWA layers */
    float f_attention_scale;  /* attention scale factor (1.0 for Gemma-3n, 0=default) */
    /* ---- Generic per-layer SWA resolution ----
     * n_swa_layer[l] is the single source of truth consulted by every
     * attention code path (CPU decode/prefill, GPU decode/prefill, all
     * backends). 0 means layer l uses full (unbounded) causal attention;
     * a positive value N means layer l only attends to the last N cache
     * positions (see docs: SWA STANDARD masking, p0 > p1 - N).
     *
     * This array is resolved once at load time (parse_gguf / model_gguf.c)
     * from whatever the GGUF file actually provides, in priority order:
     *   1. An explicit per-layer boolean pattern
     *      ("<arch>.attention.sliding_window_pattern", array<bool>), which
     *      is exactly what llama.cpp/GGUF exports for Gemma-3 family
     *      models -- each true/false entry says whether layer l is SWA.
     *   2. A derived period, when the GGUF only gives a period count
     *      instead of a full per-layer array (swa_period > 0): layer l is
     *      SWA iff (l % swa_period) < (swa_period - 1), matching
     *      llama.cpp's is_swa() convention (last layer of every period is
     *      the "global" layer).
     *   3. If neither is present but n_swa > 0 was given, every layer is
     *      treated as SWA (covers "all layers use one fixed window"
     *      models such as Gemma-3's simple case).
     *   4. Otherwise every entry is 0 (no SWA at all; the no-op case for
     *      every model family that predates SWA -- Llama, Mistral, Qwen,
     *      GPT-2, ...).
     *
     * Because every attention call site reads n_swa_layer[l] instead of
     * re-deriving is_swa from architecture-specific flags, adding a brand
     * new SWA model family in the future only requires populating this
     * array during GGUF parsing -- no attention-kernel changes needed. */
    int n_swa_layer[MAX_LAYERS];

    /* ---- GGUF parse-time scratch for the resolution above ----
     * Populated while scanning metadata (model_gguf.c), consumed once
     * right after n_layers is finalized, then not touched again. Not
     * meaningful outside of load time. */
    uint8_t swa_layer_bool[MAX_LAYERS]; /* raw per-layer bools from an explicit
                                          * "*.attention.sliding_window_pattern"
                                          * GGUF array, if one was present */
    int has_swa_pattern;                /* 1 if the array above was populated */
    int n_swa_pattern_len;              /* how many entries of swa_layer_bool are valid */
    int rope_freq_base_swa_set;         /* parse-time: rope.freq_base_swa key was present */

    /* ---- GLM-5.3-Flash (glm5next / glm5-next) ----
     * Hybrid: KDA linear attention (34 layers) + absorbed NoPE MLA with DSA
     * k-pool indexer (11 layers), all wrapped in mHC hyper-connections.
     * MoE (288 experts, top-8, sigmoid+bias router, 1 ungated shared expert)
     * everywhere except the first n_dense_lead layers. Layer kind is derived
     * from the head_count_kv array: 0 = KDA, 1 = MLA. */
    int glm5_hc;                /* hyper-connection stream count (4) */
    int glm5_hc_start;          /* hyper_connection.start (first mHC layer) */
    int glm5_hc_end;            /* hyper_connection.end (first post-mHC layer) */
    int glm5_sinkhorn_iters;    /* Sinkhorn iterations (20) */
    float glm5_hc_eps;          /* Sinkhorn epsilon (1e-6) */
    int glm5_q_lora;            /* q_lora_rank (1536) */
    int glm5_kv_lora;           /* kv_lora_rank = latent dim (512) */
    int glm5_mla_head_dim;      /* key_length_mla / value_length_mla (256) */
    int glm5_kda_dim;           /* kda.head_dim (128) */
    int glm5_kda_d_inner;       /* attention.key_length = n_kda_heads * kda_dim (8192) */
    int glm5_kda_d_inner_set;   /* 1 if d_inner came from the attn_q tensor shape */
    int glm5_n_kda_heads;       /* derived: d_inner / kda_dim (64) */
    float glm5_kda_lower_bound; /* kda.gate_lower_bound (-5.0) */
    int glm5_idx_nh;            /* indexer head count (32) */
    int glm5_idx_dim;           /* indexer key_length (128) */
    int glm5_idx_topk;          /* indexer top_k in POOLS (2048) */
    int glm5_idx_kpool;         /* indexer pool size (4) */
    int glm5_use_dsa;           /* runtime: DSA indexer active (else dense MLA) */
    float glm5_clamp_exp;       /* swiglu clamp for routed experts (0=off) */
    float glm5_clamp_shexp;     /* swiglu clamp for shared expert (0=off) */
    int glm5_moe_scale_set;     /* expert_weights_scale present */
    float glm5_moe_scale;       /* 2.5 */
    int glm5_moe_norm;          /* expert_weights_norm (renormalise after bias) */
    uint8_t glm5_layer_is_mla[MAX_LAYERS]; /* per trunk layer: 1=MLA, 0=KDA */
    int glm5_mla_pattern_len;   /* entries present in the head_count_kv array */
    int16_t glm5_layer_mla_ord[MAX_LAYERS]; /* per trunk layer: MLA ordinal (0..n_mla-1) or -1 */
    float glm5_ln_eps;          /* attention.layer_norm_epsilon (1e-6), DSA indexer LayerNorm */
    int glm5_n_mla;             /* derived: count of MLA trunk layers (11) */
    int glm5_n_kda;             /* derived: count of KDA trunk layers (34) */
    /* ---- SenseNova-Loop (sensenova_loop) ----
     * Qwen3Next-style GDN+attention hybrid with mHC (manifold Hyper-
     * Connections) 2-stream residual routing and a looped weight-reuse
     * segment: a 24-block span is stored once in the GGUF and executed
     * twice (blocks 28..51 alias blocks 4..27). */
    int is_sensenova_loop;      /* 1 if model architecture is sensenova_loop */
    int n_mhc_streams;          /* mhc.streams (2); 0 = no mHC routing */
    uint8_t mhc_layer_kinds[MAX_LAYERS]; /* per layer: 0=plain, 1=enter, 4=interior, 2=exit */
    int mhc_loop_first;         /* index of the first kind==1 block */
    int mhc_loop_start2;        /* index of the second kind==1 block (loop re-entry) */
    int mhc_loop_shift;         /* start2 - first (24); layers [start2, start2+shift) alias [first, start2) */
    int mhc_recurrent_len;      /* entries parsed from attention.recurrent_layers */
    int full_attention_interval; /* fallback GDN/attention period (4) */
    /* ---- Amazon Ergo ----
     * 64-layer MoE with fused QKV, Q/K RMSNorm, ReLU^2 activation,
     * ERGO_MIX gated residuals, shared+routed experts. */
    int ergo_global_period;     /* every Nth layer uses global attention (4) */
    float ergo_expert_scale;    /* expert_weights_scale from GGUF (2.82843) */
    /* 1 = llama.cpp-converted Ergo GGUF (conversion/ergo.py, PR #33485).
     * That converter PRE-BAKES the ds4 ERGO_MIX sigmoid gate into the weights:
     *   post_attention_norm/weight = norm * sigmoid(w)     (the branch gate)
     *   attn_resid_scale/weight    = sqrt(1+sigmoid(w)) * exp(-0.5*softplus(w))
     * so the residual mix is the plain `post_norm(branch) + residual*scale`, not
     * the runtime sigmoid ERGO_MIX the antirez/ds4 GGUF stores (raw gate in
     * attn_residual/ffn_residual + plain norm in post_attn_norm/post_ffn_norm).
     * Detected from the llama.cpp-only metadata keys (ergo.expert_weights_norm
     * or ergo.expert_gating_func); ds4 GGUFs omit both. */
    int ergo_prebaked_gates;

    /* ---- Qwen4 (GGUF arch "qwen4exp"; llama.cpp src/models/qwen4exp.cpp) ----
     * Qwen3.5-style GDN/attention hybrid with hyper-connections instead of
     * layer norms, QSA sparse attention, and one PLE n-gram hash layer. */
    int is_qwen4;
    int q4_hc;                  /* hyper_connection.count (>1) */
    int q4_hc_lr;               /* hyper_connection.low_rank */
    int q4_idx_nh;              /* attention.indexer.head_count */
    int q4_idx_dim;             /* attention.indexer.key_length */
    int q4_idx_topk;            /* attention.indexer.top_k (token budget) */
    int q4_kpool;               /* QSA pool size (0 = no QSA anywhere) */
    uint32_t q4_ratio[MAX_LAYERS]; /* attention.compress_ratios per layer */
    int q4_n_ratio;             /* entries parsed */
    int tok_ignore_merges;      /* tokenizer.ggml.pre == "qwen4": a whole pretoken that is a vocab entry skips BPE merges */
    float q4_moe_scale;         /* expert_weights_scale (0 = unset) */
    /* PLE n-gram hash embedding (single layer) */
    int q4_ple_layer;           /* layer index, -1 = none */
    int q4_ple_ngram, q4_ple_per, q4_ple_kconv;
    int q4_ple_eos, q4_ple_img;
    int q4_ple_nheads, q4_ple_hdim;
    uint64_t q4_ple_mult[8];
    uint64_t q4_ple_off[64];
    uint64_t q4_ple_vocab[64];
    int q4_ple_n_mult, q4_ple_n_off, q4_ple_n_vocab;
    /* ---- DeepSeek V4.1-Flash (GGUF arch "deepseek41") ----
     * Plain MQA KV (no MLA), low-rank Q projection, per-head q-norm,
     * sliding-window 128, compressed KV (CSA ratio 2 / HCA ratio 1),
     * lightning indexer, engram/PLE, mHC 4-stream with single-pass lag,
     * MoE on every layer (sqrt-softplus gating, clamp 10, ungated shexp). */
    int   dsv41_q_lora;               /* q_lora_rank (1280) */
    int   dsv41_o_groups;             /* attention.output_group_count (8) */
    int   dsv41_o_lora;              /* output_lora_rank (1024) */
    int   dsv41_n_swa;               /* attention.sliding_window (128) */
    float dsv41_compress_rope_base;  /* compress_rope_freq_base (160000) */
    /* Per-layer compress_ratios: 0=raw, 2=CSA, 1=HCA */
    int   dsv41_compress_ratios[MAX_LAYERS];
    int   dsv41_n_compress;          /* entries parsed */
    /* Derived source arrays (populated at load from *_source_layers KVs) */
    int   dsv41_kv_src[MAX_LAYERS];  /* -1 = none, else layer index */
    int   dsv41_topk_src[MAX_LAYERS];/* -1 = none, else layer index */
    int   dsv41_n_kv_src;            /* len(kv_source_layers) */
    int   dsv41_n_idx_src;           /* len(indexer.source_layers) */
    /* Indexer config */
    int   dsv41_idx_nh;              /* attention.indexer.head_count (32) */
    int   dsv41_idx_dim;             /* attention.indexer.key_length (128) */
    int   dsv41_idx_topk;            /* attention.indexer.top_k (512) */
    /* Candidate two-level selection (Phase 2, config gate now) */
    int   dsv41_cand_src;            /* -1 = off, else layer index */
    int   dsv41_cand_topk_blocks;    /* 2048 */
    int   dsv41_cand_block_size;     /* 8 */
    /* mHC (reuses glm5_hc* math but different schedule) */
    int   dsv41_hc;                  /* hyper_connection.count (4) */
    int   dsv41_hc_iters;            /* sinkhorn_iterations (20) */
    float dsv41_hc_eps;              /* hyper_connection.epsilon (1e-6) */
    /* MoE gating + clamp */
    float dsv41_clamp_exp[MAX_LAYERS];   /* swiglu_clamp_exp per layer (10.0) */
    float dsv41_clamp_shexp[MAX_LAYERS]; /* swiglu_clamp_shexp per layer (10.0) */
    int   dsv41_n_clamp;             /* entries parsed */
    /* Engram / PLE */
    int   dsv41_ple_layers[8];       /* ple.layers (up to 8) */
    int   dsv41_n_ple_layers;        /* entries parsed */
    int   dsv41_ple_ngram;           /* ple.ngram_size (4) */
    int   dsv41_ple_heads;           /* ple.heads_per_ngram (8) */
    int   dsv41_ple_hdim;            /* embedding_length_per_layer_input (256) */
    uint64_t *dsv41_ple_mult;        /* [n_ple_layers][ngram] (heap) */
    uint32_t *dsv41_ple_off;         /* [n_ple_layers][(ngram-1)*heads] (heap) */
    uint32_t *dsv41_ple_prime;       /* same size as off (heap) */
    uint32_t *dsv41_engram_token_map;/* token_map (heap, vocab_size entries) */
    int    dsv41_engram_pad_id;      /* engram.pad_token_id */
    int    dsv41_engram_vocab_size;  /* engram.vocab_size */
    int    dsv41_engram_comp_size;   /* engram.compressed_vocab_size */
    /* Rope for compressed KV (separate from the main rope) */
    int    dsv41_nope;              /* key_length - rope.dimension_count (512-64=448) */
    int    dsv41_rope;              /* rope.dimension_count (64) */
} model_config_t;

/* ---- GPU-resident weight handles (compiled in only with PICOLM_GPU) ---- */
#ifdef PICOLM_GPU
/* Per-layer GPU tensor handles, parallel to layer_weights_t.
 * Each handle is an opaque picolm_gpu_tensor_t* cast to void*. */
typedef struct {
    void *attn_q;
    void *attn_k;
    void *attn_v;
    void *attn_output;
    void *ffn_gate;
    void *ffn_down;
    void *ffn_up;
    void *attn_qkv;            /* fused QKV: GPT-2/GPTNeoX and Spark-X2.5 */
    void *attn_gate;           /* Spark-X2.5: head-wise attention gate */
    void *attn_gate_w;         /* Muse-Glimmer: [n_embd x q_dim] attention gate (wqkv_gate) */
    void *attn_gate_ssm;       /* SSM */
    void *ssm_out;             /* SSM */
    void *ssm_conv1d;          /* SSM: [d_conv x conv_dim] f32 */
    void *moe_router;          /* MoE: ffn_gate_inp [n_embd x n_expert] (decode routing) */
    void *shexp_gate;          /* MoE shared expert gate/up/down (decode, on the GPU) */
    void *shexp_up;
    void *shexp_down;
    void *shexp_gate_inp;      /* MoE shared expert sigmoid gate [n_embd x 1] */
    void *exp_gate, *exp_up, *exp_down;  /* MoE routed experts resident in VRAM (all NE, one tensor each), else NULL */
    void *moe_bias;            /* glm4moe: router expert bias exp_probs_b, device float [n_expert] */
    void *ssm_alpha;           /* SSM: [dim x dt_rank] f32 or quantized */
    void *ssm_beta;            /* SSM: [dim x dt_rank] f32 or quantized */
} gpu_layer_weights_t;

typedef struct {
    void *output;
    gpu_layer_weights_t layers[MAX_LAYERS];
    int device;
    int active;    /* 1 if GPU backend is active and at least some tensors uploaded */
    /* Phase 1: GPU-resident KV cache */
    void *kv_k_dev;   /* device pointer to K cache, owned by backend_gpu */
    void *kv_v_dev;   /* device pointer to V cache */
    size_t kv_k_cap;  /* allocated bytes for K cache */
    size_t kv_v_cap;  /* allocated bytes for V cache */
    int kv_active;    /* 1 if GPU KV cache path is usable (MHA, F16 KV, no SSM/QK-norm) */
    /* Phase 2: device-resident norm weights and RoPE tables */
    void *rope_cos_dev;          /* device copy of rope_cos [max_seq_len * half_dim] (global freq_base) */
    void *rope_sin_dev;          /* device copy of rope_sin [max_seq_len * half_dim] (global freq_base) */
    void *rope_cos_swa_dev;      /* device copy of rope_cos_swa [max_seq_len * half_dim] (SWA freq_base=10000) */
    void *rope_sin_swa_dev;      /* device copy of rope_sin_swa [max_seq_len * half_dim] (SWA freq_base=10000) */
    void *output_norm_dev;   /* device copy of output_norm_w [dim] */
    void *output_norm_bias_dev;  /* device copy of output_norm_b [dim] (GPT-2) */
    void *attn_norm_dev[MAX_LAYERS];      /* device copy of attn_norm_w[l] [dim] */
    void *attn_norm_bias_dev[MAX_LAYERS]; /* device copy of attn_norm_b[l] [dim] (GPT-2) */
    void *post_attn_norm_dev[MAX_LAYERS]; /* device copy of post_attn_norm_w[l] [dim] */
    void *attn_post_norm_dev[MAX_LAYERS]; /* device copy of attn_post_norm_w[l] [dim] (Muse-Glimmer) */
    void *post_ffw_norm_dev[MAX_LAYERS];  /* device copy of post_ffw_norm_w[l] [dim] (Muse-Glimmer) */
    void *post_attn_norm_bias_dev[MAX_LAYERS]; /* device copy (GPT-2) */
    void *attn_qk_norm_q_dev[MAX_LAYERS]; /* device copy of attn_q_norm_w[l] [head_dim] */
    void *attn_qk_norm_k_dev[MAX_LAYERS]; /* device copy of attn_k_norm_w[l] [head_dim] */
    void *attn_qkv_bias_dev[MAX_LAYERS];  /* GPT-2: [3*dim] F32 */
    void *attn_q_bias_dev[MAX_LAYERS];    /* glm4moe: [q_dim] F32 */
    void *attn_k_bias_dev[MAX_LAYERS];    /* glm4moe: [kv_dim] F32 */
    void *attn_v_bias_dev[MAX_LAYERS];    /* glm4moe: [kv_dim] F32 */
    void *attn_output_bias_dev[MAX_LAYERS];  /* GPT-2: [dim] F32 */
    void *ffn_up_bias_dev[MAX_LAYERS];     /* GPT-2: [n_ffn] F32 */
    void *ffn_down_bias_dev[MAX_LAYERS];   /* GPT-2: [dim] F32 */
    /* SSM GPU pipeline: device-resident weights and state */
    void *ssm_alpha_dev[MAX_LAYERS];      /* device copy of ssm_alpha weights [dim x dt_rank] */
    void *ssm_beta_dev[MAX_LAYERS];       /* device copy of ssm_beta weights [dim x dt_rank] */
    void *ssm_conv1d_dev[MAX_LAYERS];     /* device copy of ssm_conv1d weights [d_conv x conv_dim] */
    void *ssm_a_dev[MAX_LAYERS];          /* device copy of ssm_a [dt_rank] */
    void *ssm_dt_dev[MAX_LAYERS];         /* device copy of ssm_dt [dt_rank] */
    void *ssm_norm_dev[MAX_LAYERS];       /* device copy of ssm_norm [head_v_dim] */
    void *ssm_conv_state_dev[MAX_LAYERS]; /* device state: [(d_conv-1) x conv_dim] */
    void *ssm_state_dev[MAX_LAYERS];      /* device state: [n_v_heads x d_state x d_state] */
    void *ssm_head_map_dev;               /* device copy of forward head_map: natural->GGUF [n_v_heads] */
    void *ssm_head_invmap_dev;            /* device copy of inverse head_map: GGUF->natural [n_v_heads] */
    int n_gpu_layers;                     /* -ngl: layers 0..n-1 on GPU, rest on CPU (0=-1=all) */
    /* Number of ATTENTION layers inside the GPU range [0, n_gpu_layers). The
     * device KV cache is sized for this many and indexed by an ordinal that
     * counts attention layers within that range, so the GPU and the CPU never
     * address the same row. Equals the model-wide attention count when
     * n_gpu_layers covers everything. */
    int gpu_kv_layers;
    uint8_t moe_pinned[MAX_LAYERS];       /* routed experts of layer l page-locked in host RAM */
    /* Weight streaming (-ngl < n_layers): layers [n_gpu_layers, n_layers) are not
     * resident; during GPU prefill their tensors are copied into stream_slots
     * rotating slots just before each layer runs (see backend_gpu.h). Decode
     * still runs those layers on the CPU. When set, the device KV cache covers
     * EVERY attention layer (gpu_kv_layers == model-wide attention count) so
     * streamed layers have a device cache to attend over; the host cache stays
     * the decode-time truth for them. */
    int stream_active;
    int stream_slots;
} gpu_weights_t;
#endif /* PICOLM_GPU */

/* ---- Per-layer weight pointers (into mmap) ---- */

typedef struct {
    const void *attn_norm;
    const void *attn_q;
    const void *attn_k;
    const void *attn_v;
    const void *attn_output;
    const void *attn_q_norm;   /* QK-norm (Qwen3): per-head RMSNorm weight [head_dim] */
    const void *attn_k_norm;   /* QK-norm (Qwen3): per-head RMSNorm weight [head_dim] */
    const void *post_attn_norm; /* post-attention norm (ffn_norm for older models) */
    const void *ffn_gate;
    const void *ffn_down;
    const void *ffn_up;
    /* GPT-2: fused QKV and per-tensor biases */
    const void *attn_qkv;       /* GPT-2: fused [n_embd, 3*n_embd] / SSM: [n_embd, conv_dim] */
    const void *attn_qkv_bias;  /* GPT-2: [3*n_embd] F32 */
    const void *attn_output_bias; /* GPT-2: [n_embd] F32 */
    /* Separate Q/K/V biases (GLM-4.5 glm4moe), F32 [q_dim]/[kv_dim]/[kv_dim] */
    const void *attn_q_bias;
    const void *attn_k_bias;
    const void *attn_v_bias;
    const void *ffn_up_bias;    /* GPT-2: [n_ffn] F32 */
    const void *ffn_down_bias;  /* GPT-2: [n_embd] F32 */
    /* GPT-2 LayerNorm biases (F32) */
    const void *attn_norm_bias; /* GPT-2: [n_embd] F32 */
    const void *post_attn_norm_bias; /* GPT-2: [n_embd] F32 */
    const void *attn_gate_ssm;  /* SSM: [n_embd, value_dim] */
    const void *attn_gate;      /* Spark-X2.5: [n_embd, n_head] head-wise gate */
    gguf_type_t type_attn_gate; /* Spark-X2.5 attn_gate quant type */
    const void *attn_gate_w;    /* Muse-Glimmer: [n_embd, n_heads*head_dim] attn gate (wqkv_gate) */
    gguf_type_t type_attn_gate_w; /* Muse-Glimmer attn_gate_w quant type */
    /* MoE tensors (3D expert weights) */
    const void *ffn_gate_exps;      /* [n_embd, n_ff_exp, n_expert] */
    const void *ffn_up_exps;        /* [n_embd, n_ff_exp, n_expert] */
    const void *ffn_down_exps;      /* [n_ff_exp, n_embd, n_expert] */
    const void *ffn_gate_inp;       /* [n_embd, n_expert] router */
    gguf_type_t type_ffn_gate_exps;
    gguf_type_t type_ffn_up_exps;
    gguf_type_t type_ffn_down_exps;
    gguf_type_t type_ffn_gate_inp;
    /* Shared expert tensors */
    const void *ffn_gate_inp_shexp; /* [n_embd, 1] */
    gguf_type_t type_ffn_gate_inp_shexp;
    const void *ffn_gate_shexp;     /* [n_embd, n_ff_shexp] */
    const void *ffn_up_shexp;       /* [n_embd, n_ff_shexp] */
    const void *ffn_down_shexp;     /* [n_ff_shexp, n_embd] */
    gguf_type_t type_ffn_gate_shexp;
    gguf_type_t type_ffn_up_shexp;
    gguf_type_t type_ffn_down_shexp;
    /* SSM layer weights (Qwen3.5) - attn_qkv and attn_gate_ssm declared above */
    const void *ssm_a;          /* SSM: [dt_rank] F32 */
    const void *ssm_alpha;      /* SSM: [n_embd, dt_rank] F32/Q8_0 */
    const void *ssm_beta;       /* SSM: [n_embd, dt_rank] F32/Q8_0 */
    /* SenseNova-Loop v2 fused tensors (split at load time).
     * attn_qkv_gate: [n_embd, conv_dim + value_dim] -> attn_qkv + attn_gate_ssm
     * ssm_beta_alpha: [n_embd, 2*dt_rank] -> ssm_beta + ssm_alpha */
    const void *attn_qkv_gate;  /* fused QKV+gate (new GGUF) */
    const void *ssm_beta_alpha; /* fused beta+alpha (new GGUF) */
    gguf_type_t type_attn_qkv_gate;
    gguf_type_t type_ssm_beta_alpha;
    gguf_type_t type_ssm_alpha;
    gguf_type_t type_ssm_beta;
    const void *ssm_conv1d;     /* SSM: [d_conv, conv_dim] F32 */
    const void *ssm_dt;         /* SSM: [dt_rank] F32 bias */
    const void *ssm_norm;       /* SSM: [d_inner] F32 (optional, absent in some GGUFs) */
    const void *ssm_out;        /* SSM: [value_dim, n_embd] */
    const void *ssm_in;         /* SSM: [n_embd, proj_size] (Falcon-H1 Mamba2 input proj) */
    const void *ssm_d;          /* SSM: [dt_rank] F32 (Falcon-H1 Mamba2 D skip) */
    const void *ssm_conv1d_b;   /* SSM: [conv_dim] F32 bias (Falcon-H1, optional) */
    gguf_type_t type_ssm_in;
    /* Layer type */
    int is_attn_layer;          /* 1=full attention, 0=SSM */
    /* Per-tensor quantization types */
    gguf_type_t type_attn_norm;
    gguf_type_t type_attn_q;
    gguf_type_t type_attn_k;
    gguf_type_t type_attn_v;
    gguf_type_t type_attn_output;
    gguf_type_t type_attn_q_norm;
    gguf_type_t type_attn_k_norm;
    gguf_type_t type_post_attn_norm;
    gguf_type_t type_ffn_gate;
    gguf_type_t type_ffn_down;
    gguf_type_t type_ffn_up;
    /* SSM tensor types */
    gguf_type_t type_attn_qkv;
    gguf_type_t type_attn_gate_ssm;
    gguf_type_t type_ssm_out;
    gguf_type_t type_ssm_conv1d;
    gguf_type_t type_ssm_dt;
    gguf_type_t type_ssm_a;
    gguf_type_t type_ssm_norm;
    /* Gemma-3n specific weights */
    const void *attn_post_norm;     /* post-attention norm [n_embd] */
    gguf_type_t type_attn_post_norm;
    const void *post_ffw_norm;      /* post-FFW norm [n_embd] */
    gguf_type_t type_post_ffw_norm;
    const void *per_layer_inp_gate;  /* [n_embd, n_embd_altup] */
    gguf_type_t type_per_layer_inp_gate;
    const void *per_layer_proj;      /* [n_embd_altup, n_embd] */
    gguf_type_t type_per_layer_proj;
    const void *per_layer_post_norm; /* [n_embd] */
    gguf_type_t type_per_layer_post_norm;
    const void *altup_correct_coef;  /* [n_altup, n_altup] F32 */
    const void *altup_correct_scale; /* [n_embd] F32 */
    const void *altup_predict_coef;  /* [n_altup, n_altup*n_altup] F32 */
    const void *altup_router;        /* [n_embd, n_altup] */
    gguf_type_t type_altup_router;
    const void *altup_router_norm;   /* [n_embd] F32 */
    const void *laurel_l;            /* [n_embd, laurel_rank] */
    gguf_type_t type_laurel_l;
    const void *laurel_r;            /* [laurel_rank, n_embd] */
    gguf_type_t type_laurel_r;
    const void *laurel_post_norm;    /* [n_embd] F32 */
    /* LongRoPE per-dimension frequency factors, F32 [n_rot/2] elements.
     * rope_freqs takes priority if present; otherwise rope_factors_long is
     * used when max_seq_len > rope_ctx_orig, else rope_factors_short. */
    const void *rope_factors_long;
    const void *rope_factors_short;
    const void *rope_freqs;
    /* ---- SenseNova-Loop mHC router weights (F32, kind!=0 layers) ----
     * W is [n_streams*n_embd, 2*n_streams + n_streams*n_streams] row-major;
     * row k packs [a_weights (n_embd), b_weights (n_embd)]. For streams=2:
     * [8192, 8]: 8 logits = pre0,pre1,post0,post1 + 2x2 sinkhorn matrix. */
    const void *mhc_attn_w;     /* blk.N.mhc_attn.weight [2*n_embd, 8] F32 */
    const void *mhc_attn_b;     /* blk.N.mhc_attn.bias   [8] F32 */
    const void *mhc_ffn_w;      /* blk.N.mhc_ffn.weight  [2*n_embd, 8] F32 */
    const void *mhc_ffn_b;      /* blk.N.mhc_ffn.bias    [8] F32 */
    /* ---- Amazon Ergo ---- */
    const void *attn_residual;      /* [n_embd] F32 - per-dim residual gate */
    const void *ffn_input_norm;     /* [n_embd] F32 - Ergo: ffn_norm, otherwise alias of post_attn_norm */
    const void *post_ffn_norm;      /* [n_embd] F32 */
    const void *ffn_residual;       /* [n_embd] F32 */
    const void *ffn_exp_norm;       /* [n_embd, n_expert] F32 */
    const void *ffn_shexp_norm;     /* [n_embd] F32 */
    const void *exp_probs_b;        /* [n_expert] F32 */
    gguf_type_t type_attn_residual;
    gguf_type_t type_ffn_input_norm;
    gguf_type_t type_post_ffn_norm;
    gguf_type_t type_ffn_residual;
    /* Hieronymus-2.4M only: stored row length (ne[0]) of each 2-D weight.
     * 0 = unpadded (use the logical input dim). Set from the GGUF dims when
     * the converter zero-padded the weight to a quant block size (256/128);
     * the forward zero-extends the activation to this length. */
    int row_len_q, row_len_k, row_len_v, row_len_out, row_len_gate, row_len_down;
} layer_weights_t;

/* ---- GLM-5.3-Flash (glm5next) per-layer weights ----
 * Kept separate from layer_weights_t to avoid bloating every other arch.
 * Raw GGUF pointers; F32 tensors are predequanted at load where small. */
typedef struct {
    /* mHC hyper-connections (attn + ffn blocks; absent on the NextN layer) */
    const void *hc_attn_fn;      /* [n_embd*hc, (2+hc)*hc] */
    gguf_type_t type_hc_attn_fn;
    const void *hc_attn_base;    /* [(2+hc)*hc] F32 */
    const void *hc_attn_scale;   /* [3] F32 */
    const void *hc_ffn_fn;
    gguf_type_t type_hc_ffn_fn;
    const void *hc_ffn_base;
    const void *hc_ffn_scale;
    /* KDA (head_count_kv == 0) */
    const void *kda_q, *kda_k, *kda_v;        /* [n_embd, n_head*kda_dim] */
    gguf_type_t type_kda_q, type_kda_k, type_kda_v;
    const void *kda_conv_q, *kda_conv_k, *kda_conv_v; /* [d_conv, 1, d_inner] F32 */
    const void *kda_f_a;         /* [kda_dim, n_embd] */
    gguf_type_t type_kda_f_a;
    const void *kda_f_b;         /* [d_inner, kda_dim] */
    gguf_type_t type_kda_f_b;
    const void *kda_g_a;         /* [kda_dim, n_embd] */
    gguf_type_t type_kda_g_a;
    const void *kda_g_b;         /* [d_inner, kda_dim] */
    gguf_type_t type_kda_g_b;
    const void *kda_beta;        /* [n_head, n_embd] */
    gguf_type_t type_kda_beta;
    const void *kda_a;           /* [n_head] F32 (ssm_a, no .weight suffix) */
    const void *kda_dt_bias;     /* [d_inner] F32 (ssm_dt.bias) */
    const void *kda_norm;        /* [kda_dim] F32 (ssm_norm) */
    const void *kda_out;         /* [n_embd, d_inner] (attn_output) */
    gguf_type_t type_kda_out;
    const void *exp_probs_b;     /* [n_expert] F32 (exp_probs_b.bias) */
    /* MLA (head_count_kv == 1) */
    const void *mla_q;           /* DeepSeek "lite": [q_lora absent] direct Q */
    gguf_type_t type_mla_q;
    const void *mla_q_a;         /* [q_lora, n_embd] */
    gguf_type_t type_mla_q_a;
    const void *mla_q_a_norm;    /* [q_lora] F32 */
    const void *mla_q_b;         /* [n_head*mla_hd, q_lora] */
    gguf_type_t type_mla_q_b;
    const void *mla_kv_a_mqa;    /* [kv_lora, n_embd] */
    gguf_type_t type_mla_kv_a_mqa;
    const void *mla_kv_a_norm;   /* [kv_lora] F32 */
    const void *mla_k_b;         /* 3D [mla_hd, kv_lora, n_head] */
    gguf_type_t type_mla_k_b;
    const void *mla_v_b;         /* 3D [kv_lora, mla_hd, n_head] */
    gguf_type_t type_mla_v_b;
    /* DeepSeek V3 legacy combined B projection, [kv_lora, n_head*(nope+head_v)].
     * Only present in GGUFs that do not ship attn_k_b/attn_v_b split; the
     * loader derives mla_k_b/mla_v_b from it (heap, Q8_0) after mapping. */
    const void *mla_kv_b;
    gguf_type_t type_mla_kv_b;
    const void *mla_o;           /* [n_embd, n_head*mla_hd] (attn_output) */
    gguf_type_t type_mla_o;
    /* DSA k-pool indexer (MLA layers only; optional) */
    const void *idx_k_norm_w;    /* [idx_dim] F32 */
    const void *idx_k_norm_b;    /* [idx_dim] F32 */
    const void *idx_proj;        /* [n_head_idx, n_embd] */
    gguf_type_t type_idx_proj;
    const void *idx_attn_k;      /* [idx_dim, n_embd] */
    gguf_type_t type_idx_attn_k;
    const void *idx_q_b;         /* [n_embd, q_lora] (attn_q_b of the indexer) */
    gguf_type_t type_idx_q_b;
    const void *idx_gate;        /* [idx_dim, n_embd] (indexer_compressor_gate) */
    gguf_type_t type_idx_gate;
    const void *idx_ape;         /* [kpool, idx_dim] (indexer_compressor_ape) */
    gguf_type_t type_idx_ape;
    /* GLM-5 reuses the generic attn_q/k/v, attn_output, ffn_* and ssm_*
     * slots of layer_weights_t (same tensor names), so no duplicates here. */
} glm5_layer_weights_t;

/* ---- DeepSeek V4.1-Flash per-layer extension weights ----
 * Separate from layer_weights_t to avoid bloating every arch.
 * Raw GGUF pointers; small F32 tensors are pre-dequantised at load. */
typedef struct {
    /* Attention */
    const void *attn_kv;           /* [D, head_dim=512] plain MQA KV proj */
    gguf_type_t type_attn_kv;
    const void *attn_kv_a_norm;    /* [head_dim] F32 */
    const void *attn_q_a;          /* [D, q_lora_rank] */
    gguf_type_t type_attn_q_a;
    const void *attn_q_a_norm;     /* [q_lora_rank] F32 */
    const void *attn_q_b;          /* [q_lora_rank, n_heads*head_dim] */
    gguf_type_t type_attn_q_b;
    const void *attn_sinks;        /* [n_heads] F32 */
    const void *attn_output_a;     /* [n_heads*head_dim, o_lora*o_groups] or 3D */
    gguf_type_t type_attn_output_a;
    const void *attn_output_b;     /* [o_lora*o_groups, D] */
    gguf_type_t type_attn_output_b;
    /* mHC hyper-connections */
    const void *hc_attn_fn;        /* [D*hc, (2+hc)*hc] */
    gguf_type_t type_hc_attn_fn;
    const void *hc_attn_base;      /* [(2+hc)*hc] F32 */
    const void *hc_attn_scale;     /* [3] F32 */
    const void *hc_ffn_fn;
    gguf_type_t type_hc_ffn_fn;
    const void *hc_ffn_base;
    const void *hc_ffn_scale;
    /* Compressor (only on kv-source layers with ratio != 0) */
    const void *attn_compressor_kv;     /* [D, head_dim] */
    gguf_type_t type_attn_compressor_kv;
    const void *attn_compressor_gate;   /* [D, head_dim] (NULL if ratio==1) */
    gguf_type_t type_attn_compressor_gate;
    const void *attn_compressor_norm;   /* [head_dim] F32 */
    /* Indexer (on index-source layers) */
    const void *idx_attn_k;        /* [head_dim, idx_dim] */
    gguf_type_t type_idx_attn_k;
    const void *idx_k_norm;        /* [idx_dim] F32 */
    const void *idx_attn_q_b;      /* [q_lora, nh*idx_dim] */
    gguf_type_t type_idx_attn_q_b;
    const void *idx_proj;          /* [D, nh] */
    gguf_type_t type_idx_proj;
    /* Engram (on engram layers only) */
    const void *engram_kv;         /* [hc*D + D, ple_hdim * ple_heads * (ngram-1)] */
    gguf_type_t type_engram_kv;
    const void *engram_gate;       /* [D, hc] F32 */
    /* MoE router bias */
    const void *exp_probs_b;       /* [n_expert] F32 */
    const void *exp_probs_b_vl;    /* [n_expert] F32 (vision, optional) */
    /* Reuses generic layer_weights_t for: attn_norm, ffn_norm, ffn_gate_inp,
     * exp_probs_b.bias, ffn_{gate,up}_exps, ffn_{gate,up}_shexp,
     * ffn_down_exps, ffn_down_shexp (same tensor names as GLM-5/MoE models) */
} dsv41_layer_weights_t;

/* GLM-5 global weights (NextN/MTP block lives in layers[n_layers-1]) */

/* Max tokens per batched-prefill ubatch for GLM-5. The prefill scratch
 * arena in allocate_run_state() is sized for this many tokens; longer
 * prompts are chunked by model_forward_prefill_glm5(). 512 covers the
 * common case; the batching win is already captured at that point. */
/* The decode attention reads an F16 shadow of the MLA latent cache. That only pays
 * where F16 -> F32 is one instruction (AVX-512, or AVX2 + F16C); elsewhere it
 * would be a scalar table lookup per element, slower than the F32 path it was
 * meant to replace, so the shadow is not allocated and decode stays on F32. */
#if defined(PICOLM_AVX512) || (defined(PICOLM_AVX2) && defined(__F16C__))
#define GLM5_FAST_F16 1
#endif

/* Tokens per batched GLM-5 prefill chunk: PICOLM_GLM5_UBATCH (16..8192),
 * default 512. Larger chunks pay off with the PICOLM_GPU hybrid, whose
 * expert streaming costs a fixed upload per chunk; the scratch arena grows
 * with it (roughly linearly, ~1 GB per 2K tokens at GLM-5.3 width). Read once. */
int glm5_prefill_max_tokens(void);
#define GLM5_PREFILL_MAX_TOKENS glm5_prefill_max_tokens()

/* Tokens per batched-prefill compute chunk ("ubatch" in llama.cpp terms).
 *
 * This is the SINGLE source of truth for the chunk size, and it matters for
 * more than performance: every GPU prefill scratch buffer that is indexed by
 * token is sized from it. Sizing those buffers from max_seq_len instead (as
 * picolm_gpu_pipeline_batch_alloc used to) costs ~221 KB of VRAM PER CONTEXT
 * TOKEN on a 27B-class model -- 5.4 GB at 24k ctx -- which is why a 20.5 GB
 * model could not exceed ~8k context on a 24 GB card no matter how small the
 * KV cache was.
 *
 * 512 is the sweet spot: good IMMA occupancy, a Q8_0 activation panel
 * (512*4096 = 2 MB) that still fits in L2, and prompts shorter than this fit
 * in one chunk with zero overhead. PICOLM_UBATCH overrides it; read it through
 * picolm_prefill_ubatch() so the allocator and the forward pass can never
 * disagree. */
#define PICOLM_PREFILL_UBATCH_DEFAULT 512

/* Resolved ubatch size: PICOLM_UBATCH if set and > 0, else the default.
 * Never returns 0.
 *
 * This is the GPU prefill's INTERNAL chunk size (the granularity at which the
 * residual stream advances, hence the rate at which viz is fed). It is NOT the
 * server's progress-report cadence: with SSM checkpointing enabled the server
 * cuts at --checkpoint-every-nt instead, so a progress packet can cover several
 * ubatches. Cosmetic divergence only; both report real token counts. See the
 * long comment in server.c's prefill_with_checkpoints(). */
int picolm_prefill_ubatch(void);
/* Model-chosen default for picolm_prefill_ubatch() when PICOLM_UBATCH is not
 * set (only effective before the first picolm_prefill_ubatch() call). */
void picolm_prefill_ubatch_set_default(int n);

typedef struct {
    const void *nextn_eh_proj;   /* [n_embd, 2*n_embd] */
    gguf_type_t type_nextn_eh_proj;
    const void *nextn_enorm;     /* [n_embd] F32 */
    const void *nextn_hnorm;     /* [n_embd] F32 */
    const void *nextn_shared_head_norm; /* [n_embd] F32, optional */
} glm5_global_weights_t;

/* GLM-5 per-layer runtime state (KDA recurrent state + caches) */
typedef struct {
    /* KDA recurrent state S[head][row][col] = [n_head][kda_dim][kda_dim],
     * layout state[row + col*kda_dim + head*kda_dim*kda_dim] (matches ik).
     * One per KDA layer, indexed by the KDA ordinal (0..n_kda-1). */
    float *kda_state[MAX_LAYERS];            /* [n_head*kda_dim*kda_dim] per KDA layer */
    float *kda_conv_state[MAX_LAYERS];       /* [(d_conv-1)*conv_dim] per KDA layer */
    /* MLA latent cache: one entry per MLA layer, [max_seq][kv_lora] */
    float *mla_kv;               /* concatenated per-layer latent caches (master, F32) */
    int    mla_kv_layer_stride;  /* floats per layer (max_seq*kv_lora) */
    int    mla_kv_pos;           /* current fill per layer is implicit (shared seq len) */
    /* F16 shadow of mla_kv, written alongside it and read by the decode
     * attention pass. The attention loop is pure bandwidth over the latent
     * cache (measured: time tracks cache bytes ~1:1 with depth, 14.1 ms at
     * pos 1024 vs 87.9 ms at pos 7109), so halving the bytes halves it.
     * NULL when PICOLM_GLM5_MLA_F16=0 or the model is not GLM-5.
     * The F32 master is kept: it is what snapshots/checkpoints and the prefill
     * paths use, so nothing that has to stay exact is affected. */
    uint16_t *mla_kv16;          /* concatenated, [max_seq][kv_lora] per MLA layer */
    /* DSA indexer cache: [max_seq][2*idx_dim] (k;g packed), one per MLA layer */
    float *idx_kg;               /* concatenated; NULL when DSA off */
    /* Per-token scratch (shared across layers, carved from the arena) */
    float *hc_x;                 /* [hc * n_embd] 4 residual streams (current) */
    float *hc_res;               /* [hc * n_embd] 4 residual streams (saved) */
    float *hc_scratch;           /* [hc * n_embd] flat normed input for hc_pre matmul */
    float *hc_m;                 /* [(2+hc)*hc + hc + hc*hc] m vector + pre + comb */
    float *kda_scratch;          /* [conv_dim + 4*d_inner + 3*kda_dim] */
    float *mla_q;                /* [mla_head_dim * n_heads] */
    float *mla_q_abs;            /* [kv_lora * n_heads] absorbed Q per head */
    float *mla_scratch;          /* [2*kv_lora*n_heads + kv_lora + max_seq] QR/qabs/kv/ctx/scores */
    float *cur;                  /* [n_embd] current hc_pre output */
    float *attn_out;             /* [n_embd] attention/FFN block output */
    float *moe_down;             /* [n_embd] routed-expert down-proj staging */
    /* Batched prefill scratch arena (model_forward_prefill_glm5). NULL outside
     * prefill; carved from the arena in allocate_run_state when is_glm5. */
    float *prefill_buf;          /* one large arena, carved below */
    int    prefill_n_tokens;     /* batch size the arena was sized for */
    /* Offsets into prefill_buf (floats), set by allocate_run_state: */
    size_t pf_hc_x_off;          /* [N][S*D] residual streams */
    size_t pf_hc_res_off;        /* [N][S*D] saved hc streams for hc_post */
    size_t pf_cur_off;           /* [N][D] hc_pre output (normed input) */
    size_t pf_attn_off;          /* [N][D] attention block output */
    size_t pf_post_off;          /* [N][S] hc_pre post weights */
    size_t pf_comb_off;          /* [N][S*S] hc_pre comb matrix */
    size_t pf_qkv_off;           /* [N][3*DI] batched q/k/v projections */
    size_t pf_z_off;             /* [N][DI] gate (z) */
    size_t pf_raw_off;           /* [N][DI] decay raw input */
    size_t pf_conv_off;          /* [N][3*DI] conv1d+SiLU output */
    size_t pf_head_off;          /* [N][DI] normed+gated head output */
    size_t pf_beta_off;          /* [N][H] beta */
    size_t pf_fa_off;            /* [N][KD] f_a/g_a low-rank staging */
    size_t pf_gb_off;            /* [N][DI] g_b output (z) */
    size_t pf_fb_off;            /* [N][DI] f_b output (raw) */
    size_t pf_hc_m_off;          /* [N][S*D+M] hc_pre scratch (flat + m) */
    size_t pf_mla_qr_off;        /* [N][QL]   MLA post-norm q latent */
    size_t pf_mla_q_off;         /* [N][NH*MHD] MLA Wq_b output */
    size_t pf_mla_o_off;         /* [N][NH*MHD] MLA per-head attn output (o_concat) */
    size_t pf_mla_kv_off;        /* [N][KVL]  MLA post-norm latent */
    size_t pf_moe_router_off;    /* [N][n_expert] router logits */
} glm5_state_t;

/* ---- DeepSeek V3 (deepseek2) runtime state ----
 * MLA absorbs K into a compressed latent, so the cache is ONE row of
 * [k_rope ; kv_lora] floats per position per layer (MQA), not a GQA K/V
 * pair. wk_b/wv_b are derived from the combined attn_kv_b at load time and
 * live in a heap array (see model_deepseek2.c), not in this arena. */
typedef struct {
    float *mla_kv;               /* [n_layers][max_seq][kv_lora+rope], F32 */
    size_t mla_kv_layer_stride;  /* max_seq * (kv_lora+rope) */
    float *scratch;              /* per-token scratch, see ds2_mla_forward */
    float *cur;                  /* [n_embd] normed input for the block */
    float *attn_out;             /* [n_embd] attention block output */
    /* DeepSeek V3 YaRN tables, built with llama.cpp's deepseek2 magnitude
     * (attn_factor_scaled), which differs from every other architecture's. */
    float *rope_cos;             /* [max_seq][rope/2] */
    float *rope_sin;             /* [max_seq][rope/2] */
    float  kq_scale;             /* mscale^2 / sqrt(key_length) */
} ds2_state_t;

/* ---- Qwen4 per-layer extension weights (NULL array when not qwen4) ---- */
typedef struct {
    /* hyper-connection mixers. The down and inject tensors are row-split views of the
     * merged [HD, lr+hc] "down_inject" tensor when that is what the file has. */
    const void *hc_attn_norm;  gguf_type_t type_hc_attn_norm;   /* [hc][D] */
    const void *hc_attn_up;    gguf_type_t type_hc_attn_up;     /* [lr -> HD] */
    const void *hc_attn_down;  gguf_type_t type_hc_attn_down;   /* [HD -> lr] */
    const void *hc_attn_inject;gguf_type_t type_hc_attn_inject; /* [HD -> hc] */
    const void *hc_attn_down_inject; gguf_type_t type_hc_attn_down_inject;
    const void *hc_ffn_norm;   gguf_type_t type_hc_ffn_norm;
    const void *hc_ffn_up;     gguf_type_t type_hc_ffn_up;
    const void *hc_ffn_down;   gguf_type_t type_hc_ffn_down;
    const void *hc_ffn_inject; gguf_type_t type_hc_ffn_inject;
    const void *hc_ffn_down_inject; gguf_type_t type_hc_ffn_down_inject;
    /* QSA indexer */
    const void *idx_q_proj;    gguf_type_t type_idx_q_proj;     /* [D -> nh*dim] */
    const void *idx_k_proj;    gguf_type_t type_idx_k_proj;     /* [D -> dim] */
    const void *idx_q_norm;    gguf_type_t type_idx_q_norm;     /* [dim] */
    const void *idx_k_norm;    gguf_type_t type_idx_k_norm;     /* [dim] */
    /* PLE (only on c->q4_ple_layer) */
    const void *ple_key;       gguf_type_t type_ple_key;        /* [D -> HD] */
    const void *ple_value;     gguf_type_t type_ple_value;      /* [D -> D] */
    const void *ple_norm_key;  gguf_type_t type_ple_norm_key;
    const void *ple_norm_query;gguf_type_t type_ple_norm_query;
    const void *ple_norm_conv; gguf_type_t type_ple_norm_conv;
    const void *ple_conv1d;    gguf_type_t type_ple_conv1d;     /* [K][HD] */
} qwen4_layer_weights_t;

/* One 9.9M PLE site: n_eng RMSNorm -> w_g -> sigmoid gate -> w_v. */
typedef struct {
    const void *n_eng;   gguf_type_t type_n_eng;   /* [D] */
    const void *w_g;      gguf_type_t type_w_g;     /* [edim][D] */
    const void *b_g;     gguf_type_t type_b_g;     /* [edim] */
    const void *w_v;      gguf_type_t type_w_v;     /* [D][edim] */
    const void *g_eng_post; gguf_type_t type_g_eng_post; /* [D] */
    int row_len_g, row_len_v;
} hiero_ple_site_t;

/* ---- Hieronymus-2.4M (Windows-3.1 transformer, safetensors) ----
 * Loop + engram weights that do not belong to a single physical layer.
 * The per-pass layer weights (q/k/v/o/n1/n2/f1/f2) live in model_weights_t
 * layers[] (9 entries for the 9 passes); these hold the loop blend gates,
 * the per-loop-pass norm gains, and the n-gram "engram" memory. */
typedef struct {
    int    n_loop;            /* number of gated (loop-repeat) passes */
    float  loop_gate[8];      /* per loop pass: x = x_in + g*(x - x_in) */
    const void *loop_g1;      gguf_type_t type_loop_g1;  /* [n_loop][n_embd] */
    const void *loop_g2;      gguf_type_t type_loop_g2;  /* [n_loop][n_embd] */
    /* which pass index (0-based) each loop pass is (for the g1/g2 rows) */
    int    loop_pass[8];
    /* engram (n-gram context memory), applied after pass eng_vlayer */
    int    eng_vlayer;        /* pass index after which the engram fires */
    int    eng_buckets;       /* table rows (32768) */
    int    eng_dim;           /* table cols (64) */
    int    eng_post_loop;     /* 1 = post_loop hash variant (2/3/4-gram) */
    const void *eng_table;    gguf_type_t type_eng_table; /* [buckets][dim] */
    const void *eng_proj;     gguf_type_t type_eng_proj;  /* [n_embd][dim] */
    /* Stored row lengths (ne[0]) of the embedding / engram weights; 0 =
     * unpadded (use n_embd / eng_dim). See layer_weights_t row_len_*. */
    int    emb_row_len, eng_table_row_len, eng_proj_row_len;
    float  eng_gate_scale;
    float  eng_gate_bias;
    /* Hieronymus-9.9M (v3) global weights, all indexed by PASS (not physical
     * block) where the reference indexes by pass. */
    const void *g1;      gguf_type_t type_g1;       /* [n_pass][D] peri-LN pre-attn */
    const void *g2;      gguf_type_t type_g2;       /* [n_pass][D] peri-LN pre-FFN */
    const void *g1_post; gguf_type_t type_g1_post;   /* [n_pass][D] post-attn norm */
    const void *g2_post; gguf_type_t type_g2_post;   /* [n_pass][D] post-FFN norm */
    const void *canon_w; gguf_type_t type_canon_w;   /* [n_pass][D][4] Canon-A taps */
    const void *v_lambdas; gguf_type_t type_v_lambdas; /* [n_pass-1][KVH][2] */
    const void *attn_gate_w; gguf_type_t type_attn_gate_w; /* [n_pass][H][D] */
    const void *attn_gate_b; gguf_type_t type_attn_gate_b; /* [n_pass][H] */
    /* 4-site prime-modulo PLE (v3). ple_sites[] are filled by the loader. */
    int    ple_n_sites;
    int    ple_edim;          /* 64 */
    int    ple_head_dim;       /* 8 */
    int    ple_primes[8];
    int    ple_offs[8];         /* cumulative prime offsets into ple_table */
    int    ple_site_pass[16];   /* pass index for each site, in site order */
    const void *ple_table; gguf_type_t type_ple_table; /* [sum(primes)][head_dim] */
    const void *canon_lut; gguf_type_t type_canon_lut; /* [VOCAB] (F32 in GGUF) */
    const int64_t *canon_lut_i64; /* safetensors stores canon_lut as I64 */
    hiero_ple_site_t ple_sites[16];
} hieronymus_weights_t;

/* ---- Daughter (EIM1) raw weight pointers (all F32 safetensors) ----
 * Per-head q/k/v/o projections ([width][width] each, row-major W so that
 * out = x @ W.T), the two ReLU MLP matrices, the three position-bias
 * matrices (position.{0,1} for the layer heads, position.{heads} for the
 * output pointer head), and the embedding side:
 *   embed[t]   = (input.word   + input.meaning   @ descriptors)[:, t]
 *   unembed[v] = (output.word  + output.meaning  @ descriptors)[:, v]
 * Both are [vocab][width] after the transpose, precomputed at load.
 * bias is [period][vocab]: a per-window-position logit bias. */
#define DAUGHTER_MAX_HEADS 8
typedef struct {
    const void *q[DAUGHTER_MAX_HEADS], *k[DAUGHTER_MAX_HEADS];
    const void *v[DAUGHTER_MAX_HEADS], *o[DAUGHTER_MAX_HEADS];  /* [W, W] per head */
    const void *f1, *f2;               /* MLP first/second, [W, W] */
    gguf_type_t type_q[DAUGHTER_MAX_HEADS], type_k[DAUGHTER_MAX_HEADS];
    gguf_type_t type_v[DAUGHTER_MAX_HEADS], type_o[DAUGHTER_MAX_HEADS];
    gguf_type_t type_f1, type_f2;
} daughter_layer_t;

typedef struct {
    const void *input_word;      gguf_type_t type_input_word;      /* [W, V] */
    const void *input_meaning;   gguf_type_t type_input_meaning;   /* [W, W] */
    const void *output_word;     gguf_type_t type_output_word;     /* [W, V] */
    const void *output_meaning;  gguf_type_t type_output_meaning;  /* [W, W] */
    const void *descriptors;     gguf_type_t type_descriptors;     /* [W, V] */
    const void *bias;            gguf_type_t type_bias;            /* [P, V] */
    const void *pos[4];          gguf_type_t type_pos[4];          /* [P, P] x3 */
    daughter_layer_t layer[8];   /* [0..layers-1] blocks; [layers] = pointer head */
} daughter_weights_t;

typedef struct {
    const void *hc_head_norm;  gguf_type_t type_hc_head_norm;
    const void *hc_head_down;  gguf_type_t type_hc_head_down;
    const void *hc_head_up;    gguf_type_t type_hc_head_up;
    const void *ple_table;     gguf_type_t type_ple_table;      /* mmap, never copied */
    uint64_t    ple_table_rows;
    float       ple_scale;     /* per_layer_token_embd.scale, 1.0 if absent */
} qwen4_global_weights_t;

/* ---- Qwen4 runtime state (allocated lazily by qwen4_state_ensure) ---- */
typedef struct {
    int    ready;
    int    skip_logits;  /* set by the per-token prefill loop: skip the LM head */
    /* decode scratch */
    float *res;       /* [hc][D] wide residual */
    float *xn, *g;    /* [HD] */
    float *lo;        /* [lr + hc] */
    float *mixed;     /* [D] */
    float *blk;       /* [D] block output */
    float *inj;       /* [hc] */
    float *qfull, *gate, *kk, *vv, *aout; /* attention scratch */
    float *ffn_a, *ffn_b;  /* dense FFN scratch [n_ffn] */
    /* dequantised small weights, one malloc each (NULL when absent) */
    float **w_attn_norm, **w_ffn_norm;  /* [n_layers] -> [hc*D] */
    float  *w_head_norm;                /* [hc*D] */
    float **w_idx_qn, **w_idx_kn;       /* [n_layers] -> [idx_dim] */
    float  *w_ple_nk, *w_ple_nq, *w_ple_nc, *w_ple_conv;
    /* QSA: raw index keys [n_layers][max_seq][idx_dim], pooled keys
     * [n_layers][n_pool_max][idx_dim] (only QSA layers get storage) */
    float **idx_raw, **idx_pool;
    int    n_pool_max;
    float *idx_q;     /* [nh*dim] */
    float *idx_kt;    /* [dim] */
    float *idx_score; /* [n_pool_max] */
    int   *idx_order; /* [n_pool_max] */
    int   *sel_cells; /* [top_k + kpool] */
    float *att_sc;    /* [top_k + kpool] scores for sparse attention */
    float *kdeq;      /* [head_dim] */
    /* PLE */
    int32_t *tok_log; /* [max_seq] token id per position (positional) */
    float   *ple_emb, *ple_key_v, *ple_val_v, *ple_nrm, *ple_hist;
    int      ple_hist_cols;  /* (K-1)*ngram */
    int      ple_hist_valid; /* columns written so far, capped at ple_hist_cols */
    uint8_t *ple_scratch;    /* dequant row scratch */
} qwen4_state_t;

/* ---- Hieronymus-2.4M runtime state (allocated lazily by
 * hieronymus_state_ensure in model_hieronymus.c) ---- */
typedef struct {
    int    ready;
    /* per-pass dequantized norm gains: [n_passes][n_embd] (g1, g2 per pass),
     * the loop g1/g2 rows, and the final norm. One malloc each. */
    float *attn_norm_w;    /* [n_passes][n_embd]  (block n1.g / loop g1 / g1) */
    float *post_attn_norm_w; /* [n_passes][n_embd] (block n2.g / loop g2 / g2) */
    float *g1_post_w;      /* [n_passes][n_embd] (v3 peri-LN post-attn norm) */
    float *g2_post_w;      /* [n_passes][n_embd] (v3 peri-LN post-FFN norm) */
    float *qn_w;           /* [n_passes][head_dim] (v3 QK-norm, per pass) */
    float *kn_w;           /* [n_passes][head_dim] (v3 QK-norm, per pass) */
    float *canon_buf;      /* [n_passes*4][n_embd] Canon-A pre-conv h1 ring */
    float *canon_tmp;      /* [n_embd] Canon-A scratch */
    float *v0;             /* [KVH*head_dim] pass-0 v for val_res blending */
    float *ple_e;           /* [ple_edim] computed PLE embedding for this token */
    float *ple_h;          /* [n_embd] PLE site normed input */
    float *ple_g;          /* [ple_edim] PLE gate values */
    float *ple_out;        /* [n_embd] PLE site output */
    float *ple_tmp;        /* [max(n_embd, ple_edim)] dequant scratch */
    float *final_norm;     /* [n_embd] (nf.g) */
    /* padded-activation / dequant scratch: max padded row is 768 floats
     * (576 -> 768 for 256-block quants; 576 -> 640 for 128-block quants) */
    float *pad;           /* [1024] */
    /* engram scratch */
    float *eng_e;          /* [eng_dim] summed n-gram row */
    float *eng_v;          /* [n_embd] projected + gated value */
    float *eng_qx;         /* [n_embd] cosine-gate scratch (x*sx, v*sv) */
    /* token history ring for the engram n-gram hashes (t, t-1, t-2, t-3) */
    int    tok_hist[4];
    int    doc_hist[4];    /* document id per ring slot (v3 Canon-A / PLE) */
    int    tok_hist_pos;   /* ring write index (== current pos % 4) */
    int    cur_pos;        /* last position stepped (for the ring) */
} hieronymus_state_t;

/* ---- Daughter (EIM1) runtime state (allocated lazily by
 * daughter_state_ensure in model_daughter.c) ----
 * The model has no KV cache: the reference recomputes the whole sliding
 * window every step (period=128, keep-last-64 when full), and so do we.
 * The derived embed/unembed tables are the transposed
 * (input|output).word + (input|output).meaning @ descriptors products. */
typedef struct {
    int    ready;
    float *embed;          /* [vocab][W] row-major token embedding */
    float *unembed;        /* [vocab][W] row-major output embedding */
    float *arena;          /* scratch: 9*[T][W] + [T][T] + 2V floats */
    /* window of token ids the next forward sees (reference _push semantics) */
    int    win[128];       /* period cap */
    int    win_len;
} daughter_state_t;

typedef struct {
    const void *token_embd;
    gguf_type_t type_token_embd;
    const void *output_norm;
    gguf_type_t type_output_norm;
    const void *output;        /* final output projection (may alias token_embd) */
    gguf_type_t type_output;
    /* Gemma-3n global tensors */
    const void *altup_proj;            /* [n_embd, n_embd, n_altup-1] */
    gguf_type_t type_altup_proj;
    const void *altup_unembd_proj;     /* [n_embd, n_embd, n_altup-1] */
    gguf_type_t type_altup_unembd_proj;
    const void *per_layer_tok_embd;    /* [n_embd_altup * n_layer, n_vocab] */
    gguf_type_t type_per_layer_tok_embd;
    const void *per_layer_model_proj;  /* [n_embd, n_embd_altup * n_layer] */
    gguf_type_t type_per_layer_model_proj;
    const void *per_layer_proj_norm;   /* [n_embd_altup] */
    const void *position_embd;         /* GPT-2: learned positional embeddings [n_embd, max_seq_len] */
    gguf_type_t type_position_embd;
    const void *output_norm_bias;      /* GPT-2: [n_embd] F32 */
    layer_weights_t layers[MAX_LAYERS];
    /* GLM-5 per-layer weights, parallel to layers[] (NULL when not glm5) */
    glm5_layer_weights_t *glm5;   /* [MAX_LAYERS] */
    glm5_global_weights_t glm5g;
    /* Qwen4 per-layer / global extension weights (NULL / zero when not qwen4) */
    qwen4_layer_weights_t *q4;    /* [MAX_LAYERS] */
    qwen4_global_weights_t q4g;
    /* Hieronymus loop + engram weights (zero when not is_hieronymus) */
    hieronymus_weights_t hiero;
    /* Daughter (EIM1) weights (zero when not is_daughter) */
    daughter_weights_t daughter;
    /* DeepSeek V4.1 per-layer / global extension weights (NULL when not dsv41) */
    dsv41_layer_weights_t *dsv41; /* [MAX_LAYERS] */
    /* Global: per_layer_token_embd is mmap-only, never copied (393 GB for real model) */
    const void *dsv41_per_layer_token_embd;  /* [ple_hdim * ple_heads * (ngram-1), huge] */
    gguf_type_t type_dsv41_per_layer_token_embd;
    float dsv41_per_layer_embd_scale;        /* per_layer_token_embd.scale */
} model_weights_t;

/* KV cache quantization type */
typedef enum {
    KV_CACHE_F16,   /* FP16 (default, 2 bytes per element) */
    KV_CACHE_Q8_0,  /* Q8_0 (1 byte + 2 byte scale per 32 elements) */
    KV_CACHE_Q4_0,  /* Q4_0 (0.5 bytes + 2 byte scale per 32 elements) */
    KV_CACHE_TQ3,   /* TurboQuant 3-bit: 3.5 bits/element (WHT + Lloyd-Max) */
    KV_CACHE_TQ4,   /* TurboQuant 4-bit: 4.5 bits/element (WHT + Lloyd-Max) */
} kv_cache_type_t;

/* ---- Runtime state (pre-allocated buffers) ---- */

typedef struct {
    float *x;            /* current activation [n_embd] */
    float *xb;           /* buffer after norm / attention output [n_embd] */
    float *xb2;          /* second buffer [n_embd] */
    float *q;            /* query vector [n_embd] (also used as qkv for fused QKV) */
    /* att buffer REMOVED - flash attention uses online softmax */
    float *spark_gate;    /* Spark-X2.5: head-wise gate output [n_heads] */
    float *hb;           /* FFN hidden buffer [n_ffn] */
    float *hb2;          /* FFN hidden buffer 2 [n_ffn] */
    float *logits;       /* output logits [vocab_size] */

    /* KV cache - can be FP16, Q8_0, or Q4_0 */
    uint8_t *key_cache;    /* quantized key cache */
    uint8_t *val_cache;    /* quantized val cache */

    /* KV cache metadata */
    kv_cache_type_t kv_type_k;
    kv_cache_type_t kv_type_v;
    size_t kv_row_size_k;   /* bytes per GQA row of K (all KV heads concatenated) */
    size_t kv_row_size_v;   /* bytes per GQA row of V (all KV heads concatenated) */
    size_t kv_head_stride_k;/* bytes per head within a GQA row (for attention reads) */
    size_t kv_head_stride_v;/* bytes per head within a GQA row (for attention reads) */

    /* KV cache Hadamard rotation */
    int kv_hadamard_k;      /* apply Walsh-Hadamard rotation to K cache before quant */
    int kv_hadamard_v;      /* apply Walsh-Hadamard rotation to V cache before quant */
    int kv_hadamard_size;   /* block size for Hadamard (64, 128, etc.) */

    float *dequant_scratch; /* scratch for matmul dequant [max(n_embd, n_ffn)] */

    /* Pre-computed RoPE cos/sin tables [max_seq_len * head_dim/2] */
    float *rope_cos;
    float *rope_sin;
    /* SWA-specific RoPE tables (for Gemma-3n, freq_base=10000 vs 1000000) */
    float *rope_cos_swa;
    float *rope_sin_swa;
    /* LongRoPE: per-dimension freq_factors selected for this run (NULL or
     * points into layers[0]'s rope_freqs/rope_factors_long/rope_factors_short
     * tensor data -- these are duplicated identically across layers in GGUF). */
    const float *rope_freq_factors;
    /* Final resolved YaRN magnitude scale, applied to cos/sin tables (default 1.0). */
    float rope_mscale;

    /* Pre-dequantized norm weights (small, keep in RAM) */
    float *norm_weights;
    float *attn_norm_w[MAX_LAYERS];
    float *attn_norm_b[MAX_LAYERS];    /* GPT-2: LayerNorm bias for attn_norm */
    float *post_attn_norm_w[MAX_LAYERS]; /* post-attention norm (was ffn_norm) */
    float *post_attn_norm_b[MAX_LAYERS]; /* GPT-2: LayerNorm bias for post_attn_norm */
    float *attn_q_norm_w[MAX_LAYERS];  /* QK-norm (Qwen3) */
    float *attn_k_norm_w[MAX_LAYERS];  /* QK-norm (Qwen3) */
    float *output_norm_w;
    float *output_norm_b;              /* GPT-2: LayerNorm bias for output_norm */
    /* SSM runtime state (Qwen3.5) */
    float *ssm_conv_state[MAX_LAYERS]; /* [(d_conv-1) * conv_dim] per SSM layer */
    float *ssm_state[MAX_LAYERS];      /* [ssm_d_state * ssm_d_inner] per SSM layer */
    float *ssm_tmp;                    /* scratch for ssm_forward */
    /* SenseNova-Loop mHC (manifold Hyper-Connections) streams. str_b is the
     * second residual stream [n_embd]; str_a lives in s->x (the residual).
     * mhc_packed is the router scratch [2*n_embd + 8]: branch + 6 gates. */
    float *mhc_str_b;                  /* [n_embd] second mHC stream */
    float *mhc_packed;                 /* [2*n_embd + 8] router output scratch */
    int mhc_sublayer_only;             /* SenseNova mHC: ssm_forward stops after the SSM out-proj; caller merges + FFNs */
    int ssm_no_input_norm;             /* Qwen4: input already normalised by the HC mixer; skip attn_norm */
    int ssm_gate_sigmoid;              /* Qwen4: gated-norm uses sigmoid(z) instead of silu(z) */
    int ssm_skip_residual;             /* Qwen4: caller handles residual (HC combine); skip steps 10-11 */
    float *ssm_norm_w[MAX_LAYERS];     /* [head_v_dim] F32 (Qwen) / [d_inner] F32 (Falcon-H1) */
    float *ssm_dt_w[MAX_LAYERS];       /* [dt_rank] F32 */
    float *ssm_a_w[MAX_LAYERS];        /* [dt_rank] F32 */
    float *ssm_d_w[MAX_LAYERS];        /* [dt_rank] F32 (Mamba2 D skip, Falcon-H1) */
    float *ssm_conv1d_w[MAX_LAYERS];   /* [d_conv * conv_dim] F32 */

    /* Gemma-3n runtime state */
    float *gemma3n_altup_state;        /* [n_altup * n_embd] for gen */
    float *gemma3n_per_layer_inp;      /* [n_embd_altup * n_layer] projected per-layer input */
    float *gemma3n_inp_gate_out;       /* [n_embd_altup] gated per-layer output */
    float *gemma3n_first_pred;         /* [n_embd] first prediction (corrected_active * altup_correct_scale) */
    float *gemma3n_laurel_out;         /* [n_embd] laurel output */
    float *gemma3n_predictions;        /* [n_altup * n_embd] saved predictions for correct step */
    float *gemma3n_router_out;         /* [n_altup] router output */
    float *gemma3n_norm_w[MAX_LAYERS]; /* extra norm weights for gemma3n */
    float *attn_post_norm_w[MAX_LAYERS];
    float *post_ffw_norm_w[MAX_LAYERS];
    float *per_layer_post_norm_w[MAX_LAYERS];
    float *laurel_post_norm_w[MAX_LAYERS];
    float *altup_router_norm_w[MAX_LAYERS];
    float *altup_correct_scale_w[MAX_LAYERS];
    /* Pre-dequantized small Gemma-3n arrays */
    float *altup_correct_coef_w[MAX_LAYERS];  /* [n_altup * n_altup] */
    float *altup_predict_coef_w[MAX_LAYERS];  /* [n_altup * n_altup * n_altup] */
    float *laurel_l_w[MAX_LAYERS];
    float *laurel_r_w[MAX_LAYERS];
    float *altup_router_w[MAX_LAYERS];     /* [n_embd * n_altup] dequantized router weights */
    /* MoE runtime state */
    float *expert_logits;     /* router logits [n_expert] */
    int *expert_ids;          /* selected expert indices [n_expert_used] */
    float *expert_weights;    /* routing weights [n_expert_used] */
    float *moe_out;           /* MoE output accumulator [n_embd] */
    float *hb_exp;            /* per-expert hidden buffer [n_ff_exp] */
    float *hb2_exp;           /* second per-expert hidden buffer [n_ff_exp] */
    float *gate_batch;        /* batched gate outputs [n_ff_exp][n_expert_used] */
    float *up_batch;          /* batched up outputs [n_ff_exp][n_expert_used] */
    /* Per-expert down-projection outputs [n_embd][n_expert_used].
     * The routed experts' down GEMMs are independent (same shape, different
     * weights and activations), so they are issued as one batched dispatch and
     * each needs its own destination. Only GLM-5's per-token MoE uses this. */
    float *down_batch;
    block_q8_0 *down_qx;      /* quantized SwiGLU for down projection */
    float *down_qx_d;         /* deltas */
    block_q8_0 *shared_qx;    /* quantized input for shared expert */
    float *shared_qx_d;       /* deltas */
    block_q8_0 *shared_down_qx; /* quantized SwiGLU for shared down */
    float *shared_down_qx_d;  /* deltas */

    /* Per-thread MoE scratch buffers for parallel dispatch (no malloc in workers).
     * Each thread gets: gate_buf[n_ff_exp], up_buf[n_ff_exp], xb2_buf[n_embd],
     * down_qx (Q8_0 row), down_qx_d (deltas), acc_buf[n_embd].
     * Allocated as [n_threads × per_thread_size] contiguous block. */
    void *moe_thread_scratch;  /* base pointer to per-thread scratch area */
    size_t moe_thread_stride;  /* bytes per thread */

    /* Pre-allocated batch buffers for weight-centric MoE path:
     * gate_batch_exp[n_ff_exp] — gate output for one expert (single token or batched)
     * up_batch_exp[n_ff_exp] — up output for one expert
     * down_qx_exp — Q8_0 quantized SwiGLU for down projection
     * down_qx_d_exp — deltas for down_qx_exp */
    float *gate_batch_exp;    /* [n_ff_exp] gate output buffer */
    float *up_batch_exp;      /* [n_ff_exp] up output buffer */
    block_q8_0 *down_qx_exp;  /* quantized SwiGLU for down projection */
    float *down_qx_d_exp;     /* deltas */

    /* Pre-allocated qx_all buffer: quantized Q8_0 inputs for all tokens.
     * Size: n_ctx × (q8_row_blocks + nb_deltas) floats. */
    float *moe_qx_all;
    int moe_qx_d_off;
    int moe_q8_buf_per_token;

    /* Shared expert batch buffers (gate+up for all tokens) */
    float *sh_gate;   /* [n_ff_shexp × n_ctx] */
    float *sh_up;     /* [n_ff_shexp × n_ctx] */

    /* Per-token accumulator for MoE: [n_embd × n_ctx].
     * Used by weight-centric path to accumulate expert outputs
     * in Top-K order (matching single-token moe_forward). */
    float *moe_acc_batch;

    /* mm_id buffers: per-token, per-slot expert outputs
     * mm_gate_out: [n_tokens * n_used * n_ff] — gate projections
     * mm_up_out:   [n_tokens * n_used * n_ff] — up projections
     * mm_down_out: [n_tokens * n_used * n_embd] — down projections (post-SwiGLU) */
    float *mm_gate_out;
    float *mm_up_out;
    float *mm_down_out;
    size_t mm_gateup_alloc;  /* allocated size of mm_gate_out/mm_up_out in bytes */
    size_t mm_down_alloc;    /* allocated size of mm_down_out in bytes */

    /* Scratch Q8_0 buffer for mm_id down projection (single-token) */
    block_q8_0 *mm_scratch_qx;
    float *mm_scratch_qx_d;

    /* Per-expert down quantization buffers for mm_id batching.
     * mm_down_qx_all: per-thread × per-token Q8_0 scratch for parallel expert dispatch
     * mm_down_qx_d_all: NULL (deltas embedded in Q8_0 buffer) */
    block_q8_0 *mm_down_qx_all;
    float *mm_down_qx_d_all;

    /* Precomputed routing map for mm_id dispatch.
     * expert_assignments: [n_expert × max_tokens] packed (token << 8 | slot)
     * expert_counts: [n_expert] number of assigned tokens per expert */
    int *expert_assignments;
    int *expert_counts;

    /* Single allocation base */
    void *mem_block;
    size_t mem_size;
    int mem_block_alloc_type; /* 0=calloc, 1=VirtualAlloc/mmap */

    /* Separate allocation for KV cache. LAZY: kv_block is NULL until
     * kv_mirror_ensure() runs, and is never created at all when the GPU owns
     * the KV cache and nothing falls back to a CPU attention path. */
    void *kv_block;
    size_t kv_size;
    /* Bytes kv_mirror_ensure() must allocate when it is first called, and the
     * number of KV layers the mirror holds. Set by allocate_run_state(). */
    size_t kv_mirror_bytes;
    int kv_layers_mirror;

    /* KV cache layer mapping (for SSM/mixed models).
     * kv_layer_map[l] = 1 if layer l has KV cache (attention layer), 0 if SSM layer.
     * kv_layer_ordinal[l] = ordinal within KV layers (0..kv_layer_count-1), or -1 if SSM.
     * kv_layer_count = number of layers with KV cache data. */
    int kv_layer_count;
    uint8_t kv_layer_map[MAX_LAYERS];
    int kv_layer_ordinal[MAX_LAYERS];

    /* Hieronymus-2.4M runtime state (allocated lazily by hieronymus_state_ensure) */
    hieronymus_state_t hiero;
    /* Daughter (EIM1) runtime state */
    daughter_state_t daughter;

    /* GLM-5 KDA recurrent state + MLA latent cache (allocated in model_core.c) */
    glm5_state_t glm5;
    /* DeepSeek V3 MLA latent cache + scratch */
    ds2_state_t ds2;
    /* Qwen4 (hyper-connections / QSA / PLE) */
    qwen4_state_t q4;
    /* DeepSeek V4.1-Flash runtime state */
    float *dsv41_x;          /* [S][D] HC streams */
    float *dsv41_cur;        /* [D] */
    float *dsv41_ffn_out;    /* [D] */
    float *dsv41_attn_out;   /* [D] */
    float *dsv41_scratch;    /* HC mix + attn + MoE scratch */
    float *dsv41_kv_raw;     /* [nlayers][n_swa][head_dim] raw KV cache */

    /* Compressed KV (V4.1). One shared CSA store (ratio 2) plus one HCA store
     * (ratio 1); a layer reads whichever its compress_ratio selects, through
     * dsv41_kv_src[] (compressed rows live in the SOURCE layer's store).
     * Row layout per compressed position: [kv head_dim | index-K idx_dim].
     * The index-K tail is only present on layers that own an indexer
     * (dsv41_idx_src[il] == il), otherwise row_wide == head_dim. */
    float *dsv41_comp_csa;   /* [n_layers][csa_cap][row_wide] */
    float *dsv41_comp_hca;   /* [n_layers][hca_cap][row_wide] */
    int    dsv41_csa_cap;    /* compressed rows per layer for ratio-2 layers */
    int    dsv41_hca_cap;    /* ... for ratio-1 layers */
    int    dsv41_comp_rows;  /* rows emitted so far (shared by all layers) */

    /* Compressor state: a ring of `ratio` (or 2*ratio for ratio==4) rows of
     * `width` floats each, per layer that owns its own KV (dsv41_kv_src[il]==il). */
    float *dsv41_comp_state_kv;    /* [n_layers][state_rows][width] */
    float *dsv41_comp_state_score; /* [n_layers][state_rows][width] */
    int    dsv41_state_rows;       /* 2*ratio for ratio==4 (V4), ratio otherwise */
    int    dsv41_state_width;      /* coff*head_dim, coff = 2 for ratio 4 else 1 */

    /* Engram needs the last (ngram-1) tokens of the sequence, including
     * across prefill chunks, so keep a small ring of them. */
    int   *dsv41_hist;             /* [DSV41_HIST_LEN] token ids by position% */
    float *dsv41_eng_scratch;      /* see dsv41_engram_floats() */

    /* Batched-prefill arena (see dsv41_pf_arena_t in model_deepseek41.c). Kept
     * separate from dsv41_scratch so that neither layout has to describe the
     * other; both are sized by their own single-source-of-truth function. */
    float *dsv41_pf;               /* [dsv41_pf_floats(c, nt)] */
    int    dsv41_pf_nt;            /* tokens the arena was carved for */
} run_state_t;

/* ---- Split GGUF mmap entries ---- */

/* Engram token-history ring. Only (ple.ngram_size - 1) entries are ever read
 * (< 8 in practice); the ring is generous so a long prompt cannot wrap it in
 * a way that matters. */
#define DSV41_HIST_LEN 64

#define MAX_SPLIT_FILES 64

typedef struct {
    void  *mmap_addr;
    size_t mmap_size;
#ifdef _WIN32
    void  *file_handle;
    void  *map_handle;
#elif !defined(PICOLM_DOS)
    int    fd;
#endif
} split_mmap_t;

/* ---- Model ---- */

typedef struct {
    model_config_t  config;
    model_weights_t weights;
    run_state_t     state;

    /* SSM batching: 0=per-token, 1=batched (default) */
    int             ssm_batched_prefill;
    /* SSM chunk size for batched prefill (default 64, 0=auto) */
    int             ssm_chunk_size;

    /* mmap bookkeeping - array for split files, legacy fields for compat */
    void     *mmap_addr;      /* kept for backward compat, points to splits[0].mmap_addr */
    size_t    mmap_size;
#ifdef _WIN32
    void     *file_handle;
    void     *map_handle;
#else
    int       fd;
#endif
    split_mmap_t splits[MAX_SPLIT_FILES]; /* one per split file */
    int        n_splits;                   /* number of split files (1 = non-split) */
    int        split_count;                /* split.count from metadata (0 if not split) */
    int        split_no;                   /* split.no of first split (0 if not split) */
    int        split_tensors_count;        /* split.tensors.count total (0 if not split) */
    size_t     tensor_data_base[MAX_SPLIT_FILES]; /* tensor data base per split */
    char       first_split_path[512];      /* path to first split file */
    int        be_preprocessed;            /* 1 if .ffug (pre-swapped for BE) */

    /* Tokenizer data offsets (filled by GGUF parser, used by tokenizer_load) */
    const void *tok_tokens_data;
    uint64_t    tok_n_tokens;
    const void *tok_scores_data;
    uint64_t    tok_n_scores;
    const void *tok_merges_data;
    uint64_t    tok_n_merges;
    const void *tok_token_type_data;
    uint64_t    tok_n_token_type;
    uint32_t    tok_bos_id;
    uint32_t    tok_eos_id;
    /* Pre-tokenizer type: 0=U+2581 (default), 1=U+0100 (smollm), 2=literal space, 3=qwen35 */
    int         tok_space_marker;
    int         tok_unknown_model; /* non-zero if tokenizer.ggml.model is unsupported (e.g. gpt2) */
    int         tok_is_llama_spm;  /* 1 if tokenizer.ggml.model == "llama" (SentencePiece/SPM).
                                    * Forces the old tokenizer.c SPM path even for architectures
                                    * that otherwise default to the native GPT-2 BPE tokenizer
                                    * (e.g. llama.cpp-converted Ergo GGUFs ship an "llama" SPM
                                    * vocab; the antirez/ds4 Ergo ships a "bpe" vocab). */
    /* GGUF tokenizer flags */
    int         tok_add_bos;          /* tokenizer.ggml.add_bos_token (default: 1) */
    int         tok_add_bos_set;      /* 1 if the GGUF explicitly set add_bos_token */
    int         tok_add_space_prefix; /* tokenizer.ggml.add_space_prefix (default: 1) */
    char        *tok_eos_str;

    /* Runtime repacked weight buffers (for AVX2 Q4_0_8x8 optimization) */
/* ri = 2 + layer * 9, max ri+6 for 64 layers = 577, so 580 is safe */
#define MAX_REPACK_SLOTS  580
    void       *repack_buffers[MAX_REPACK_SLOTS]; /* per-layer repacked data + output norms */
    int         repack_used[MAX_REPACK_SLOTS];    /* 1 if repacked, 0 if not */

    /* Weight pinning */
    int         locked_layers;   /* number of layers pinned in RAM (0=disabled) */
    /* Whether model was loaded from safetensors (norm weights need +1.0) */
    int         from_safetensors;
#ifdef PICOLM_GPU
    /* GPU-resident weight tensors */
    gpu_weights_t gpu;
#endif
    int _wdbg_done; /* debug flag */
    struct gemma4_s *gemma4; /* Gemma 4 private state (model_gemma4.c), NULL otherwise */
} model_t;

/* --- RoPE scaling CLI overrides ---
 * picolm.c populates this from --rope-scale/--rope-type/--rope-base/--yarn-*
 * and calls model_set_rope_overrides() before model_load(). model_load()
 * applies the overrides on top of whatever parse_gguf() read from the
 * model's metadata, before the RoPE tables are built. Each "set_*" flag
 * says whether the corresponding field was actually given on the command
 * line (0.0/unset values are otherwise indistinguishable from "not given"). */
typedef struct {
    int set_type;         int type;          /* rope_scaling_type: 0=none,1=linear,2=yarn,3=longrope */
    int set_scale;        float scale;       /* rope_freq_scale (0=auto from model, per usage text) */
    int set_base;         float base;        /* rope_freq_base override (0=from model) */
    int set_ext_factor;   float ext_factor;  /* --yarn-ext */
    int set_attn_factor;  float attn_factor; /* --yarn-attn */
    int set_beta_fast;    float beta_fast;   /* --yarn-beta-fast */
    int set_beta_slow;    float beta_slow;   /* --yarn-beta-slow */
    int set_orig_ctx;     uint32_t orig_ctx; /* --yarn-orig-ctx */
} rope_cli_overrides_t;
void model_set_rope_overrides(const rope_cli_overrides_t *ov);
extern void apply_rope_cli_overrides(model_config_t *cfg);

/* CLI -ngl: number of GPU layers. Call before model_load().
 * 0 or negative = all layers on GPU (same as PICOLM_NGL unset).
 * Positive value = upload that many layers to GPU, rest on CPU. */
void model_set_ngl(int ngl);
/* The -ngl value model_set_ngl() was given, or -9999 when unset. */
int model_cli_ngl(void);

/* Load a GGUF model file. Returns 0 on success. */
int model_scan_neg128(const char *path);
int model_load(model_t *m, const char *path, int max_seq_len, kv_cache_type_t kv_type_k, kv_cache_type_t kv_type_v,
               int k_cache_hadamard, int v_cache_hadamard, int n_threads);
/* List all tensors in a GGUF file (name, dims, type) and exit. Returns 0 on success. */
int model_list_tensors(const char *path);
/* Dump a tensor dequantized straight from the raw file bytes (no BE swap
 * applied). spec = "name[:row[:nrows[:nelem]]]". Returns 0 on success. */
int model_dump_tensor(const char *path, const char *spec);
/* List all KV metadata entries in a GGUF file and exit. Returns 0 on success. */
int model_list_kv(const char *path);
int model_load_safetensors(model_t *m, const char *model_dir, int max_seq_len, kv_cache_type_t kv_type_k, kv_cache_type_t kv_type_v,
                           int k_cache_hadamard, int v_cache_hadamard, int n_threads);

/* Pin layer weights in RAM. Given a budget in bytes, locks the maximum
 * number of consecutive layers (starting from 0) plus global tensors.
 * Returns the number of layers locked, or 0 on failure. */
int model_lock_layers(model_t *m, size_t mem_bytes);

/* Enable prefaulting: touch every mmap page at load time to bring the
 * model into the page cache before inference begins. Call before model_load. */
void model_set_prefault(int v);
/* Unconditionally prefault model pages (for server mode, bypasses g_do_prefault). */
void model_prefault(model_t *m);

/* Unlock previously pinned weight layers. Returns 0 on success. */
int model_unlock_layers(model_t *m);

/* Benchmark layer callback: called at end of each layer during forward/prefill.
 * Set via model_set_bench_callback(). Parameters: layer index, 1=prefill 0=gen,
 * wall-clock ms elapsed in this layer, page fault counts (minflt + majflt). */
typedef void (*bench_layer_cb_t)(int layer, int is_prefill, double elapsed_ms, long minflt, long majflt, void *user_data);
void model_set_bench_callback(bench_layer_cb_t cb, void *user_data);
size_t layer_weight_size(model_t *m, int l);

/* Run one forward pass. Returns pointer to logits[vocab_size]. */
int allocate_run_state(model_t *m, kv_cache_type_t kv_type_k, kv_cache_type_t kv_type_v,
                       int k_cache_hadamard, int v_cache_hadamard, int n_threads);

/* Create the host KV mirror (s->key_cache / s->val_cache) on first use.
 *
 * The mirror is lazy because in pure GPU mode nothing reads it: the device KV
 * cache is authoritative and the host copy is deliberately not kept up to date
 * per token. Only CPU-attention paths need it -- CPU prefill/decode, the
 * GPU->CPU handover flush, slot save/restore, PICOLM_KV_COMPARE -- and each of
 * those calls this first. Idempotent; returns 1 on success (including the
 * already-created case), 0 on OOM. */
int kv_mirror_ensure(model_t *m);

float *model_forward(model_t *m, int token, int pos);

/* Run only layers [l_lo, l_hi), optionally skipping the embedding lookup and
 * the final norm + output projection. Used by the GPU hybrid (PICOLM_NGL) path
 * to run the tail of the model on the CPU with the residual already in s->x.
 * The host KV ordinal is derived from l_lo, so a partial range writes the same
 * rows a full run would. model_forward() is the full-model wrapper. */
float *model_forward_range(model_t *m, int token, int pos, int l_lo, int l_hi,
                           int do_embed, int do_output);

#ifdef PICOLM_GPU
/* Upload one layer's quantized matmul tensors into *gl (model_core.c). With a
 * stream slot bound (picolm_gpu_stream_begin) this yields non-owning slot views
 * instead of resident copies. *attempted/*uploaded are accumulated (may be NULL). */
void model_gpu_upload_layer(model_t *m, int l, gpu_layer_weights_t *gl, int device,
                            int *attempted, int *uploaded);
#endif

/* Batched-prefill equivalent of model_forward_range. Runs layers [l_lo, l_hi)
 * for n_tokens; do_embed==0 takes the residual from x_in ([n_tokens][stride])
 * and do_output==0 returns the per-token residuals in x_out instead of logits.
 * Needed by the GPU hybrid split so the CPU can finish a prefill the GPU
 * started. */
float *model_forward_prefill_range(model_t *m, const int *tokens, int n_tokens, int start_pos,
                                   volatile int *interrupt, int l_lo, int l_hi,
                                   int do_embed, int do_output,
                                   const float *x_in, int x_in_stride, float *x_out);
float *model_forward_prefill(model_t *m, const int *tokens, int n_tokens, int start_pos, volatile int *interrupt);

/* Batched forward that writes logits for EVERY position into
 * out_logits[n_tokens][vocab_size] (position i predicts the token at
 * start_pos + i + 1). Returns 0 on success, -1 on error. For
 * architectures whose batched prefill only returns last-position
 * logits, this falls back to per-token model_forward() calls.
 * Used by batched speculative decoding, which must sample from every
 * draft position, not just the last. */
int model_forward_prefill_logits(model_t *m, const int *tokens, int n_tokens,
                                 int start_pos, float *out_logits);

/* ---- Gemma 4 (model_gemma4.c): self-contained load and forward ---- */
int    gemma4_parse_meta(model_t *m);        /* from parse_gguf(): fills config from the gemma4.* keys */
int    gemma4_load(model_t *m);              /* from model_load(): tensors, state, KV cache */
float *gemma4_forward(model_t *m, int token, int pos);
float *gemma4_forward_prefill(model_t *m, const int *tokens, int n_tokens, int start_pos);
float *gemma4_forward_gpu(model_t *m, int token, int pos);              /* NULL = use the CPU */
float *gemma4_forward_prefill_gpu(model_t *m, const int *tokens, int n_tokens, int start_pos);
void   gemma4_free(model_t *m);

/* GPU-pipelined forward pass (Phase 2).
 * Keeps activations on-device across layers, eliminating per-layer H2D/D2H
 * for the residual stream. Falls back to model_forward on unsupported models.
 * Returns pointer to logits[vocab_size] on host. */
float *model_forward_gpu(model_t *m, int token, int pos);
float *model_forward_prefill_gpu(model_t *m, const int *tokens, int n_tokens, int start_pos, volatile int *interrupt);
/* GPU all-logits prefill: like model_forward_prefill_logits() but on the
 * GPU pipeline. Returns 0 on success. */
int model_forward_prefill_logits_gpu(model_t *m, const int *tokens, int n_tokens, int start_pos, float *out_logits);
void picolm_ssm_state_sync_to_device(model_t *m, int device);
void picolm_ssm_state_sync_to_host(model_t *m, int device);

/* ---- Qwen4 (qwen4exp) ---- */
float *model_forward_qwen4(model_t *m, int token, int pos);
int    qwen4_validate_config(const model_config_t *c, char *err, size_t errlen);
void   qwen4_state_free(model_t *m);

/* ---- Hieronymus-2.4M (Windows-3.1 transformer, safetensors) ---- */
float *model_forward_hieronymus(model_t *m, int token, int pos);
int    hieronymus_state_ensure(model_t *m);
void   hieronymus_state_free(model_t *m);
/* Daughter (EIM1): char-level poetry transformer, full-window recompute
 * forward (no KV cache). See model_daughter.c. */
float *model_forward_daughter(model_t *m, int token, int pos);
int    daughter_state_ensure(model_t *m);
void   daughter_state_free(model_t *m);
/* Falcon-H1: hybrid attn + Mamba2 (every layer) */
float *model_forward_falconh1(model_t *m, int token, int pos);
/* Muse Glimmer 1.5: dense SwiGLU + SWA/GQA + QK-norm + attention gate,
 * per-token decode (see model_muse_glimmer.c). Prefill is the per-token
 * loop in model_forward_prefill_range() for now. */
float *model_forward_muse_glimmer(model_t *m, int token, int pos);
float *model_forward_prefill_falconh1(model_t *m, const int *tokens,
                                      int n_tokens, int start_pos,
                                      volatile int *interrupt);
/* Positional token log used by PLE hashing (rewind-safe). Call after loading a
 * KV cache that carries tokens so predecessors of the next token are known. */
void   qwen4_set_token_log(model_t *m, const int *tokens, int n);
/* PLE conv history: extra recurrent state beyond the GDN state. */
size_t qwen4_extra_state_size(const model_t *m);
size_t qwen4_extra_state_save(const model_t *m, uint8_t *buf, size_t buf_size);
size_t qwen4_extra_state_restore(model_t *m, const uint8_t *buf, size_t buf_size);
void   qwen4_extra_state_reset(model_t *m);

/* Free all resources. */
void model_free(model_t *m);

/* ---- DeepSeek V3 (deepseek2) MLA helpers ----
 * ds2_prepare_mla() derives the per-head wk_b/wv_b matrices from the combined
 * attn_kv_b tensor for GGUFs that do not ship them split. Called by
 * model_load(); ds2_free_mla() releases the derived buffers. */
int  ds2_prepare_mla(model_t *m);
int  ds2_init_rope(model_t *m);
/* Build a RoPE table with an explicit magnitude/ext factor (DeepSeek V3's
 * YaRN convention differs from resolve_rope_mscale()'s). */
void rope_build_table_ext(const model_config_t *c, float *cos_tbl, float *sin_tbl,
                          float mscale, float ext_factor);
void ds2_free_mla(void);

/* ---- KV cache persistence ---- */

/* Save KV cache state for positions [0, n_pos) to a file.
 * tokens: pointer to token array (optional, NULL if not saving tokens).
 * Returns 0 on success. On failure returns -1 and, when out_errno is not NULL,
 * stores the errno of the failing open()/_write() call so callers can report
 * the real cause (ENOSPC, EACCES, ...) instead of a bare "failed". */
int kvcache_save(const model_t *m, const char *path, int n_pos, const int *tokens);
int kvcache_save_ex(const model_t *m, const char *path, int n_pos, const int *tokens,
                    int *out_errno);

/* Load KV cache state from a file. Returns the number of positions
 * loaded (0 on failure). *tokens_out is set to a malloc'd token array
 * (free by caller), or NULL if no tokens were saved. */
int kvcache_load(model_t *m, const char *path, int **tokens_out);

/* Count attention layers in the model. For SSM models only layers with
 * is_attn_layer set are counted; for pure-attention models this equals
 * n_layers. Used to determine how many layer-slots the GPU KV cache holds. */
int picolm_count_attn_layers(const model_t *m);

/* ---- SSM state checkpointing (Qwen3.5/3.6) ---- */

/* Returns total bytes needed for a full SSM state snapshot (all SSM layers).
 * Returns 0 if model has no SSM layers. */
size_t model_ssm_snapshot_size(const model_t *m);

/* Save current SSM state into pre-allocated buffer. Returns bytes written.
 * buf must be >= model_ssm_snapshot_size(m). */
size_t model_ssm_state_save(const model_t *m, uint8_t *buf, size_t buf_size);

/* Restore SSM state from buffer. Returns bytes read.
 * buf must contain a valid snapshot (matching model config). */
size_t model_ssm_state_restore(model_t *m, const uint8_t *buf, size_t buf_size);

/* ---- Generic recurrent-state checkpointing (any model with recurrence) ----
 *
 * Dispatches to the Qwen SSM blob or the GLM-5 KDA blob, so server-side
 * rewind/stepback and checkpointing work for both without the caller knowing
 * which architecture it is holding.
 *
 * What is in a checkpoint, and why it is only this:
 *   - the RECURRENT state (SSM state, or GLM-5's KDA conv + recurrent state).
 *     This is the only thing that cannot be rebuilt from lower positions.
 *   - NOT the attention/latent KV cache. That is positional: rewinding to pos N
 *     leaves rows 0..N-1 untouched, exactly like ordinary KV, so it needs no
 *     snapshot. Including it would make every checkpoint grow with context
 *     (GLM-5 MLA latents alone are 46 MB at 2K) for no benefit.
 *
 * Consequences worth knowing:
 *   - the payload size is POSITION-INDEPENDENT for both architectures, so a
 *     checkpoint is a fixed cost regardless of how far into the sequence it is
 *   - restore requires the KV cache to be rewound to >= the checkpoint's
 *     position separately (the server already does), because we do not
 *     restore past that point
 *   - GLM-5's payload is ~152 MB (34 layers x 64 heads x 128x128 KDA state,
 *     dominant). Keep --checkpoint-max small for that model; the server caps
 *     it by memory, see checkpoint_.*
 */
size_t model_recurrent_state_size(const model_t *m);
size_t model_recurrent_state_save(const model_t *m, uint8_t *buf, size_t buf_size);
size_t model_recurrent_state_restore(model_t *m, const uint8_t *buf, size_t buf_size);
void   model_recurrent_state_reset(model_t *m);

/* True when the model has state that must be checkpointed to rewind. */
int model_has_recurrent_state(const model_t *m);

/* Reset all SSM state to zero (fresh start). No-op for non-SSM models. */
void model_ssm_state_reset(model_t *m);
void model_ssm_state_reset_gpu(model_t *m);
void picolm_gpu_kv_cache_clear(int device);

/* GLM-5 (glm5next) state snapshot: MLA latent caches + KDA states.
 * Snapshot covers n_pos positions of each MLA latent cache plus all KDA
 * conv/recurrent states. Returns 0 for non-GLM5 models. */
/* KDA-only recurrent state (no MLA latents) -- what the generic checkpoint
 * layer uses; see model_recurrent_state_size() above for why. */
/* GPU decode state hand-over (no-op without it): call before the host reads
 * the GLM-5 state (write = 0) or after it rewrote it (write = 1; kv_from = the
 * first latent cache row that changed, or a large value). */
void model_glm5_gpu_state_sync(model_t *m, int write, int kv_from);
size_t model_glm5_kda_state_size(const model_t *m);
size_t model_glm5_kda_state_save(const model_t *m, uint8_t *buf, size_t buf_size);
size_t model_glm5_kda_state_restore(model_t *m, const uint8_t *buf, size_t buf_size);

/* Positions [0,n_pos) of the private attention caches that a KV cache file
 * must carry besides key/value rows: GLM-5 and DeepSeek-V2/V3 latents. */
size_t model_latent_cache_size(const model_t *m, int n_pos);
size_t model_latent_cache_save(const model_t *m, uint8_t *buf, size_t buf_size, int n_pos);
size_t model_latent_cache_restore(model_t *m, const uint8_t *buf, size_t buf_size, int n_pos);
size_t model_glm5_snapshot_size(const model_t *m, int n_pos);
size_t model_glm5_state_save(const model_t *m, uint8_t *buf, size_t buf_size, int n_pos);
size_t model_glm5_state_restore(model_t *m, const uint8_t *buf, size_t buf_size, int n_pos);

#endif /* MODEL_H */
