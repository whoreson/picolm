#!/usr/bin/env python3
"""Generate a tiny random SmolLM/Llama-shaped GGUF (Q8_0) -- a *dummy model*.

Mirrors the tensor inventory of SmolLM-1.7B-Instruct.Q8_0 (MHA, tied
embeddings = no output.weight, 24 layers, f32 norms, q8_0 matrices) at a size
that runs in seconds on llvmpipe. Weights are random: judge by AGREEMENT
between two configurations (CPU vs GPU, full vs PICOLM_NGL split), never by
fluency.  Compare per-step logits (PICOLM_DUMP_LOGITS + tools/ngl_check.sh).

  python3 tools/mk_smollm_tiny.py -o /tmp/smollm_tiny.gguf
  python3 tools/mk_smollm_tiny.py -o /tmp/smollm_tiny.gguf --layers 24 --embd 512

Defaults keep SmolLM's head_dim (64) and layer count (24) so layer-split
points behave like the real model.  Needs `pip install gguf`.
"""
import argparse, sys
import numpy as np
try:
    from gguf import GGUFWriter, GGMLQuantizationType as Q
    from gguf.quants import quantize
except ImportError:
    sys.exit("error: gguf-py not found.  pip install gguf")

ap = argparse.ArgumentParser()
ap.add_argument("-o", "--output", default="smollm_tiny.gguf")
ap.add_argument("--layers", type=int, default=24)
ap.add_argument("--embd", type=int, default=256)
ap.add_argument("--ffn", type=int, default=1024)
ap.add_argument("--head-dim", type=int, default=64)
ap.add_argument("--vocab", type=int, default=512)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--wscale", type=float, default=0.06, help="matrix weight stddev")
ap.add_argument("--escale", type=float, default=0.5, help="embedding/output stddev")
a = ap.parse_args()
E, F, HD, V, NL = a.embd, a.ffn, a.head_dim, a.vocab, a.layers
assert E % HD == 0 and V > 258 and E % 32 == 0 and F % 32 == 0
H = KV = E // HD
rng = np.random.default_rng(a.seed)

w = GGUFWriter(a.output, "llama")
w.add_string("general.name", "smollm-tiny-random")
w.add_uint32("llama.block_count", NL)
w.add_uint32("llama.context_length", 2048)
w.add_uint32("llama.embedding_length", E)
w.add_uint32("llama.feed_forward_length", F)
w.add_uint32("llama.attention.head_count", H)
w.add_uint32("llama.attention.head_count_kv", KV)
w.add_float32("llama.rope.freq_base", 10000.0)
w.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
w.add_uint32("llama.vocab_size", V)
w.add_uint32("llama.rope.dimension_count", HD)

keep = list(range(33, 127)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
B = [None] * 256
for b in keep: B[b] = chr(b)
n = 0
for b in range(256):
    if B[b] is None: B[b] = chr(256 + n); n += 1
toks = B + ["<|endoftext|>", "<|im_start|>"] + [f"<f{i}>" for i in range(V - 258)]
toks[2:3] = ["<|im_end|>"] if False else toks[2:3]
w.add_string("tokenizer.ggml.model", "gpt2")
w.add_string("tokenizer.ggml.pre", "smollm")
w.add_uint32("tokenizer.ggml.bos_token_id", 256)
w.add_uint32("tokenizer.ggml.eos_token_id", 257)
w.add_array("tokenizer.ggml.tokens", toks)
w.add_array("tokenizer.ggml.token_type", [1] * 256 + [3, 3] + [1] * (V - 258))
w.add_array("tokenizer.ggml.merges", [f"{B[0]} {B[1]}"])

def Tq(name, rows, cols, scale):
    m = (rng.standard_normal((rows, cols)) * scale).astype(np.float32)
    w.add_tensor(name, quantize(m, Q.Q8_0), raw_dtype=Q.Q8_0)
def Tf(name, arr): w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))

Tq("token_embd.weight", V, E, a.escale)            # tied: also the output head
Tf("output_norm.weight", np.ones(E))
for l in range(NL):
    p = f"blk.{l}."
    Tf(p + "attn_norm.weight", np.ones(E)); Tf(p + "ffn_norm.weight", np.ones(E))
    Tq(p + "attn_q.weight", H * HD, E, a.wscale); Tq(p + "attn_k.weight", KV * HD, E, a.wscale)
    Tq(p + "attn_v.weight", KV * HD, E, a.wscale); Tq(p + "attn_output.weight", E, H * HD, a.wscale)
    Tq(p + "ffn_gate.weight", F, E, a.wscale); Tq(p + "ffn_up.weight", F, E, a.wscale)
    Tq(p + "ffn_down.weight", E, F, a.wscale)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print(f"wrote {a.output}: {NL} layers, E={E} F={F} H=KV={H} HD={HD} V={V} (tied embeddings)")
