#!/usr/bin/env python3
"""Generate a tiny DeepSeek V4.1-Flash (deepseek41) GGUF for PicoLM correctness work.

Mirrors the real model's tensor layout with scaled-down dimensions.
Every tensor name and shape is taken from llama.cpp's src/models/deepseek41.cpp
create_tensor() calls and src/llama-arch.cpp tensor name constants.

Key V4.1 features exercised:
  - Low-rank Q: attn_q_a -> rmsnorm -> attn_q_b (per-head rmsnorm_no_weight)
  - Plain MQA KV (no MLA), head_dim 512 (scaled down to HEAD_DIM here)
  - attn_sinks (per-head attention sinks)
  - Tail-RoPE (rope on dims [nope, nope+rope_dim), not [0, rope_dim))
  - De-rope on attention output
  - Grouped output projection: wo_a [n_head*head_dim/o_groups, o_lora, o_groups]
  - Hyper-connection (mHC) with sinkhorn, single-pass lag schedule
  - Compressed KV: CSA (ratio 2) and HCA (ratio 1) with cross-layer sharing
  - Lightning indexer (top-k compressed row selection)
  - MoE: sqrt-softplus gating, SwiGLU clamp 10, shared expert (ungated)
  - Engram/PLE: ngram hash -> per_layer_token_embd lookup -> gate

All weights F32 and random; byte-level GPT-2 vocab so arbitrary text
tokenizes identically in ik and PicoLM.

Run ik:  llama-cli -m T0.gguf -p "test" -n 4 -c 64
Run PicoLM: ./picolm T0.gguf -p "test" -c 64 -n 4
"""
import argparse, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                'jani', 'ik_old', 'gguf-py'))
from gguf import GGUFWriter

# ======================================================================
# Dimensions (scaled-down from the real 748B model)
# ======================================================================
# Real: n_embd=5120, n_head=64, head_dim=512, nope=192, rope=64
#       q_lora=1280, o_groups=8, o_lora=1024, hc=4
#       experts=384 top6, ff_exp=2304, ple_heads=8, ple_hdim=256
p = argparse.ArgumentParser()
p.add_argument('-o', '--output', default='dsv41_t0.gguf')
p.add_argument('--seed', type=int, default=42)
args = p.parse_args()
rng = np.random.default_rng(args.seed)

N_EMBD      = 128       # embedding_length (real: 5120)
N_HEAD      = 4         # attention.head_count (real: 64)
HEAD_DIM    = 128       # attention.key_length == value_length (real: 512)
NOPE        = 64        # non-RoPE dims; rope applies on [NOPE, HEAD_DIM) (real: 192..512)
ROPE_DIM    = HEAD_DIM - NOPE  # = 64 (real: 64)
Q_LORA      = 64        # attention.q_lora_rank (real: 1280)
O_GROUPS    = 2         # attention.output_group_count (real: 8)
O_LORA      = 32        # attention.output_lora_rank (real: 1024)
HC          = 4         # hyper_connection.count (real: 4)
HC_MIX_DIM  = (2 + HC) * HC  # = 24
N_LAYERS    = 6
N_EXP       = 8         # expert_count (real: 384)
N_USED      = 3         # expert_used_count (real: 6)
FF_EXP      = 256       # expert_feed_forward_length (real: 2304)
VOCAB       = 258       # 256 bytes + 2 specials (</s>, <pad>)
CTX         = 2048

# Compress ratios. Layers 0-1 are raw sliding-window only; 2 and 4 are CSA
# (ratio 2); 3 and 5 are HCA (ratio 1).
#
# 4 and 5 are CONSUMERS: they read the compressed rows of the last layer with
# the same ratio (2 and 3 respectively) instead of owning a store. 4 and 5 are
# nevertheless their own INDEX SOURCE, which is the real model's shape for
# layers 24/28/32/36 -- index sources that are NOT KV owners, so they own
# indexer.attn_q_b + indexer.proj but *not* indexer.attn_k. T0 without such a
# layer silently left that branch of the indexer untested.
# NOTE the ratios must not ALTERNATE. llama.cpp derives the sources as
#   last_kv  = last layer at or before il listed in kv_source_layers
#   last_idx = last layer at or before il listed in indexer.source_layers
# and then requires compress_ratios[last_kv] == compress_ratios[last_idx] ==
# ratio (deepseek41.cpp load_arch_hparams). Interleaving a ratio-1 layer between
# two ratio-2 layers makes last_kv point at the ratio-1 layer and llama.cpp
# refuses to load the model at all -- which is exactly what the real model
# avoids by running 2x18 then 1x20.
RATIOS      = [0, 0, 2, 2, 1, 1]
# kv_source_layers: the layers that own a compressed store (one per ratio run).
KV_SRC_LAYERS = [2, 4]
# indexer.source_layers: which layers own the indexer projections. 3 and 5 are
# index sources that are NOT kv owners: they own indexer.attn_q_b + indexer.proj
# but no indexer.attn_k, and read the index key from their source's rows.
IDX_SRC_LAYERS = [2, 3, 4, 5]

# Indexer params
IDX_NH      = 2         # attention.indexer.head_count (real: 32)
IDX_DIM     = 64        # attention.indexer.key_length (real: 128); must be >= ROPE_DIM
IDX_TOPK    = 4         # attention.indexer.top_k (real: 512)

# Engram / PLE
ENG_LAYERS  = [1]       # ple.layers
PLE_NGRAM   = 4         # ple.ngram_size (real: 4)
PLE_HEADS   = 2         # ple.heads_per_ngram (real: 8)
PLE_HDIM    = 256       # embedding_length_per_layer_input (real: 256)
# ple_n_heads = (ngram-1) * heads_per_ngram = 3 * 2 = 6
PLE_N_HEADS = (PLE_NGRAM - 1) * PLE_HEADS  # = 6
ENG_VOCAB   = VOCAB     # engram.vocab_size == compressed_vocab_size

# Tokenizer
BOS         = 0
EOS         = 1
PAD         = 2

# ======================================================================
# Helpers
# ======================================================================
def rq(*ne, scale=0.05):
    """Random F32 weight. GGUF ne[] order (ne0=innermost/row_len/input).
    numpy shape is reversed since gguf-py reverses."""
    shape = tuple(reversed(ne))
    return (rng.uniform(-1, 1, shape) * scale).astype(np.float32)

def ones(*ne):
    return np.ones(ne if len(ne) > 1 else ne[0], dtype=np.float32)

def zeros(*ne):
    return np.zeros(ne if len(ne) > 1 else ne[0], dtype=np.float32)

def u32arr(key, vals):
    """Write a uint32 array."""
    from gguf.gguf_writer import GGUFValueType
    w.add_key_value(key, vals, GGUFValueType.ARRAY, GGUFValueType.UINT32)

def i32arr(key, vals):
    """Write an int32 array."""
    from gguf.gguf_writer import GGUFValueType
    w.add_key_value(key, vals, GGUFValueType.ARRAY, GGUFValueType.INT32)

def u64arr(key, vals):
    """Write a uint64 array (for PLE multipliers/offsets/vocab_sizes only)."""
    from gguf.gguf_writer import GGUFValueType
    w.add_key_value(key, vals, GGUFValueType.ARRAY, GGUFValueType.UINT64)

def f32arr(key, vals):
    """Write a float32 array."""
    from gguf.gguf_writer import GGUFValueType
    w.add_key_value(key, vals, GGUFValueType.ARRAY, GGUFValueType.FLOAT32)

# ======================================================================
# GGUF writer
# ======================================================================
w = GGUFWriter(args.output, 'deepseek41')

# -- Architecture keys --
w.add_uint32('deepseek41.block_count', N_LAYERS)
w.add_uint32('deepseek41.context_length', CTX)
w.add_uint32('deepseek41.embedding_length', N_EMBD)
w.add_uint32('deepseek41.attention.head_count', N_HEAD)
w.add_uint32('deepseek41.attention.head_count_kv', 1)  # MQA
w.add_uint32('deepseek41.attention.key_length', HEAD_DIM)
w.add_uint32('deepseek41.attention.value_length', HEAD_DIM)
w.add_uint32('deepseek41.attention.q_lora_rank', Q_LORA)
w.add_uint32('deepseek41.attention.output_group_count', O_GROUPS)
w.add_uint32('deepseek41.attention.output_lora_rank', O_LORA)
w.add_uint32('deepseek41.attention.sliding_window', 128)
w.add_float32('deepseek41.attention.compress_rope_freq_base', 160000.0)
w.add_float32('deepseek41.attention.layer_norm_rms_epsilon', 1e-20)
w.add_uint32('deepseek41.rope.dimension_count', ROPE_DIM)
w.add_float32('deepseek41.rope.freq_base', 10000.0)

# YaRN scaling (for compressed layers; ratio-0 layers ignore scaling)
w.add_string('deepseek41.rope.scaling.type', 'none')
w.add_float32('deepseek41.rope.scaling.factor', 1.0)
# No yarn_beta_fast/slow needed for type=none

# MoE
w.add_uint32('deepseek41.expert_count', N_EXP)
w.add_uint32('deepseek41.expert_used_count', N_USED)
w.add_uint32('deepseek41.expert_gating_func', 4)  # sqrt_softplus
w.add_uint32('deepseek41.expert_feed_forward_length', FF_EXP)
w.add_uint32('deepseek41.expert_shared_count', 1)
w.add_float32('deepseek41.expert_weights_scale', 1.5)
w.add_bool('deepseek41.expert_weights_norm', True)

# SwiGLU clamp (per-layer arrays)
f32arr('deepseek41.swiglu_clamp_exp', [10.0] * N_LAYERS)
f32arr('deepseek41.swiglu_clamp_shexp', [10.0] * N_LAYERS)

# Compress ratios
u32arr('deepseek41.attention.compress_ratios', RATIOS)
u32arr('deepseek41.attention.kv_source_layers', KV_SRC_LAYERS)
u32arr('deepseek41.attention.indexer.source_layers', IDX_SRC_LAYERS)

# Indexer
w.add_uint32('deepseek41.attention.indexer.head_count', IDX_NH)
w.add_uint32('deepseek41.attention.indexer.key_length', IDX_DIM)
w.add_uint32('deepseek41.attention.indexer.top_k', IDX_TOPK)
w.add_int32('deepseek41.attention.indexer.candidate_source_layer', -1)
w.add_uint32('deepseek41.attention.indexer.candidate_top_k_blocks', 0)
w.add_uint32('deepseek41.attention.indexer.candidate_block_size', 0)

# Hyper-connection
w.add_uint32('deepseek41.hyper_connection.count', HC)
w.add_uint32('deepseek41.hyper_connection.sinkhorn_iterations', 20)
w.add_float32('deepseek41.hyper_connection.epsilon', 1e-6)
w.add_uint32('deepseek41.embedding_length_out', N_EMBD * HC)  # hc*D

# PLE / Engram
u32arr('deepseek41.ple.layers', ENG_LAYERS)
w.add_uint32('deepseek41.ple.ngram_size', PLE_NGRAM)
w.add_uint32('deepseek41.ple.heads_per_ngram', PLE_HEADS)
w.add_uint32('deepseek41.embedding_length_per_layer_input', PLE_HDIM)

# PLE hash params: layer_multipliers, head_offsets, head_vocab_sizes
# n_ple = len(ENG_LAYERS) = 1
# multipliers: [n_ple * ngram] = [1*4] = 4 uint64
_rng = np.random.default_rng(42)
u64arr('deepseek41.ple.layer_multipliers',
       [_rng.integers(2**40, 2**52) for _ in range(len(ENG_LAYERS) * PLE_NGRAM)])

# head_vocab_sizes: tiny per-head vocabs so per_layer_token_embd stays small
# n_heads_total = n_ple * (ngram-1) * heads_per_ngram = 1 * 3 * 2 = 6
n_ple_cols = len(ENG_LAYERS) * (PLE_NGRAM - 1) * PLE_HEADS
_head_vocabs = [30 + i for i in range(n_ple_cols)]
u64arr('deepseek41.ple.head_vocab_sizes', _head_vocabs)

# head_offsets: cumulative sums of vocabs (+1 padding)
_head_offsets = []
cur = 0
for vs in _head_vocabs:
    _head_offsets.append(cur)
    cur += vs + 1
u64arr('deepseek41.ple.head_offsets', _head_offsets)

# Engram vocab
w.add_uint32('deepseek41.engram.vocab_size', ENG_VOCAB)
w.add_uint32('deepseek41.engram.compressed_vocab_size', ENG_VOCAB)
w.add_uint32('deepseek41.engram.pad_token_id', PAD)
# token_map: identity mapping [0..VOCAB-1]
from gguf.gguf_writer import GGUFValueType
w.add_key_value('deepseek41.engram.token_map', list(range(VOCAB)),
                GGUFValueType.ARRAY, GGUFValueType.UINT32)

# hash_layer_count (0 = no hash-routed layers in V4.1)
w.add_uint32('deepseek41.hash_layer_count', 0)

# Embedding length out (hc * n_embd for mHC expansion)
# Already set above

# -- Tokenizer --
w.add_string('tokenizer.ggml.model', 'gpt2')
w.add_string('tokenizer.ggml.pre', 'joyai-llm')
w.add_uint32('tokenizer.ggml.bos_token_id', BOS)
w.add_uint32('tokenizer.ggml.eos_token_id', EOS)
w.add_uint32('tokenizer.ggml.padding_token_id', PAD)
w.add_bool('tokenizer.ggml.add_bos_token', False)

def _gpt2_byte_chars():
    keep = list(range(ord('!'), ord('~') + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    out = [None] * 256
    for b in keep:
        out[b] = chr(b)
    n = 0
    for b in range(256):
        if out[b] is None:
            out[b] = chr(256 + n)
            n += 1
    return out

_BYTES = _gpt2_byte_chars()
w.add_array('tokenizer.ggml.tokens', _BYTES + ['</s>', '<pad>'])
w.add_array('tokenizer.ggml.token_type', [1] * 256 + [3, 2])  # 3=eos, 2=pad
w.add_array('tokenizer.ggml.merges', [f'{_BYTES[0]} {_BYTES[1]}'])
w.add_array('tokenizer.ggml.scores', [0.0] * VOCAB)

# ======================================================================
# Tensors
# ======================================================================
def T(name, a):
    w.add_tensor(name, np.ascontiguousarray(a, dtype=np.float32))

def is_compressed(il):
    return RATIOS[il] != 0

def is_kv_owner(il):
    """Is this layer a kv_source for its ratio?"""
    if not is_compressed(il):
        return False
    # A layer is a kv owner if it appears in KV_SRC_LAYERS, OR
    # if no earlier layer with the same ratio is a kv owner.
    return il in KV_SRC_LAYERS

def is_idx_owner(il):
    """Is this layer an indexer source?"""
    if not is_compressed(il):
        return False
    return il in IDX_SRC_LAYERS

def is_idx_k_owner(il):
    """Does this layer own the index KEY tensor (indexer.attn_k)?

    Only layers that are BOTH a KV owner and an index source do: the index K
    is derived from the compressed latent that the KV owner produces, and is
    appended to that owner's compressed row. An index source that merely
    consumes another layer's store (4, 5 here; 24/28/32/36 in the real model)
    reads the key from those rows and creates no tensor at all."""
    return is_kv_owner(il) and is_idx_owner(il)

def is_engram(il):
    return il in ENG_LAYERS

# Global tensors
T('token_embd.weight', rq(N_EMBD, VOCAB))
T('output_norm.weight', ones(N_EMBD))
T('output.weight', rq(N_EMBD, VOCAB))

# per_layer_token_embd: [ple_hdim, max_row]
# max_row must cover all head offsets + vocabs for all engram layers
max_embd_row = _head_offsets[-1] + _head_vocabs[-1] + 1
T('per_layer_token_embd.weight', rq(PLE_HDIM, max_embd_row, scale=0.01))

# -- Per-layer tensors --
for il in range(N_LAYERS):
    p_ = f'blk.{il}.'

    # Norms (all layers)
    T(p_ + 'attn_norm.weight', ones(N_EMBD))
    T(p_ + 'ffn_norm.weight', ones(N_EMBD))

    # Low-rank Q projection (all layers)
    T(p_ + 'attn_q_a.weight', rq(N_EMBD, Q_LORA))
    T(p_ + 'attn_q_a_norm.weight', ones(Q_LORA))
    T(p_ + 'attn_q_b.weight', rq(Q_LORA, N_HEAD * HEAD_DIM))

    # KV projection: plain MQA, [n_embd, head_dim]
    T(p_ + 'attn_kv.weight', rq(N_EMBD, HEAD_DIM))
    T(p_ + 'attn_kv_a_norm.weight', ones(HEAD_DIM))

    # Attention sinks: [n_head]
    T(p_ + 'attn_sinks.weight', zeros(N_HEAD))

    # Output projection: grouped low-rank
    # wo_a: [n_head*head_dim / o_groups, o_lora, o_groups] = [4096, 1024, 8] real
    # Tiny: [N_HEAD*HEAD_DIM/O_GROUPS, O_LORA, O_GROUPS]
    WO_A_IN  = N_HEAD * HEAD_DIM // O_GROUPS  # = 4*128/2 = 256
    WO_A_FLAT = WO_A_IN * O_GROUPS  # = 256*2 = 512 = N_HEAD*HEAD_DIM
    # GGUF stores as [WO_A_IN, O_LORA*O_GROUPS] after TENSOR_ALLOW_RESHAPE
    # but llama.cpp reshapes to [WO_A_IN, O_LORA, O_GROUPS]
    # We write it as [WO_A_IN, O_LORA * O_GROUPS] (flat) matching the GGUF convention
    T(p_ + 'attn_output_a.weight', rq(WO_A_IN, O_LORA * O_GROUPS))
    T(p_ + 'attn_output_b.weight', rq(O_LORA * O_GROUPS, N_EMBD))

    # mHC tensors (all layers)
    T(p_ + 'hc_attn_fn.weight', rq(N_EMBD * HC, HC_MIX_DIM))
    T(p_ + 'hc_attn_base.weight', zeros(HC_MIX_DIM))
    T(p_ + 'hc_attn_scale.weight', np.array([1.0, 1.0, 1.0], dtype=np.float32))
    T(p_ + 'hc_ffn_fn.weight', rq(N_EMBD * HC, HC_MIX_DIM))
    T(p_ + 'hc_ffn_base.weight', zeros(HC_MIX_DIM))
    T(p_ + 'hc_ffn_scale.weight', np.array([1.0, 1.0, 1.0], dtype=np.float32))

    # Compressor tensors (only on compressed layers, owned by kv owners)
    if is_compressed(il) and is_kv_owner(il):
        T(p_ + 'attn_compressor_kv.weight', rq(N_EMBD, HEAD_DIM))
        T(p_ + 'attn_compressor_norm.weight', ones(HEAD_DIM))
        ratio = RATIOS[il]
        if ratio > 1:
            # CSA (ratio > 1) needs a gate
            T(p_ + 'attn_compressor_gate.weight', rq(N_EMBD, HEAD_DIM))

    # Indexer tensors
    if is_idx_k_owner(il):
        # indexer_attn_k: [head_dim, idx_dim] -- projects compressed kv to indexer space
        T(p_ + 'indexer.attn_k.weight', rq(HEAD_DIM, IDX_DIM))
        T(p_ + 'indexer.k_norm.weight', ones(IDX_DIM))
    if is_idx_owner(il):
        # indexer_attn_q_b: [q_lora, idx_nh * idx_dim]
        T(p_ + 'indexer.attn_q_b.weight', rq(Q_LORA, IDX_NH * IDX_DIM))
        # indexer_proj: [n_embd, idx_nh] -- weight per head for indexer scoring
        T(p_ + 'indexer.proj.weight', rq(N_EMBD, IDX_NH))

    # Engram tensors (only on engram layers)
    if is_engram(il):
        # engram_kv: [ple_n_heads * ple_hdim, n_embd * (hc + 1)]
        T(p_ + 'engram_kv.weight', rq(PLE_N_HEADS * PLE_HDIM, N_EMBD * (HC + 1), scale=0.01))
        # engram_gate: [n_embd, hc]
        T(p_ + 'engram_gate.weight', rq(N_EMBD, HC, scale=0.01))

    # MoE router (all layers)
    T(p_ + 'ffn_gate_inp.weight', rq(N_EMBD, N_EXP) * 0.01)
    T(p_ + 'exp_probs_b.bias', zeros(N_EXP))

    # MoE experts (all layers, every layer is MoE in V4.1)
    T(p_ + 'ffn_gate_exps.weight', rq(N_EMBD, FF_EXP, N_EXP))
    T(p_ + 'ffn_up_exps.weight', rq(N_EMBD, FF_EXP, N_EXP))
    T(p_ + 'ffn_down_exps.weight', rq(FF_EXP, N_EMBD, N_EXP))

    # Shared expert (ungated in V4.1)
    T(p_ + 'ffn_gate_shexp.weight', rq(N_EMBD, FF_EXP))
    T(p_ + 'ffn_up_shexp.weight', rq(N_EMBD, FF_EXP))
    T(p_ + 'ffn_down_shexp.weight', rq(FF_EXP, N_EMBD))

# ======================================================================
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()

n_tensors = 1 + 1 + 1 + 1 + N_LAYERS * (  # token_embd, output_norm, output, per_layer_embd
    2 + 3 + 2 + 1 + 2 + 6 +  # norms, q_a/q_a_norm/q_b, kv/kv_norm, sinks, output_a/b, hc
    0 +  # compressor (variable)
    0 +  # indexer (variable)
    0 +  # engram (variable)
    2 + 4 + 3  # router, probs_b, gate_exps/up_exps/down_exps, gate_sh/up_sh/down_sh
)
print(f'wrote {args.output}: {N_LAYERS} layers, {N_EMBD}D, {N_HEAD}x{HEAD_DIM} '
      f'(nope={NOPE} rope={ROPE_DIM}), q_lora={Q_LORA} o_groups={O_GROUPS} o_lora={O_LORA}, '
      f'hc={HC}, experts={N_EXP}(top{N_USED}), ff_exp={FF_EXP}')
print(f'  ratios={RATIOS}, kv_src={KV_SRC_LAYERS}, idx_src={IDX_SRC_LAYERS}')
print(f'  engram_layers={ENG_LAYERS}, ple_ngram={PLE_NGRAM}, ple_heads={PLE_HEADS}')
print(f'  vocab={VOCAB}, engram_vocab={ENG_VOCAB}')
