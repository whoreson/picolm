# q4probe — logit & layer-intermediate differencing for PicoLM vs llama.cpp

## One command

```sh
tools/q4probe/qprobe.sh -m MODEL.gguf -p "The capital of France is"
```

Output (real, from Qwen4-35B-A3B on 2026-12-07):

```
per-layer residual drift (test_rms / ref_rms; 1.00 = perfect)
   l0    0.676  #########################
   l3    0.421  ########################################
   l7    0.297  ########################################
   l39   0.605  ###############################
   worst layer: l0 (ratio 0.676)
FIRST DIVERGENCE: l0_res_in pos=4  max|d|=0.0276  max_rel=1.999
logits pos=4: top-5 overlap 5/5, rms ref=2.469 test=2.147 (0.87x)
```

That says, in one screen: the port has a systematic magnitude deficit that
starts at layer 0 and deepens through the middle of the network. That is a
scaling bug, not a per-layer algorithmic one — which is the direction that
actually saves time.

## Why this exists

Four separate attempts at the same port lost days to the absence of this tool.
The failure modes were always the same three:

1. **Eyeballing generated text.** `"**Paris.**"` looks perfect while logits are
   13% off and layer 7 is at 0.30x. Text can hide arbitrary numeric damage.
2. **A hand-written Python reimplementation as the reference.** Three of the
   five biggest false leads in one effort were bugs *in the Python*, not in the
   engine: wrong input buffer chosen, double-applied `1/sqrt(d)`, wrong reshape
   of a `[256, 8192]` weight. Each cost 30–60 minutes chasing a phantom.
3. **Comparing against the wrong reference.** One effort diffed a Qwen4 port
   against *Qwen3.6* logits and spent hours interpreting the noise as a bug.

`qprobe.sh` structurally prevents all three: it runs both engines with one
parameter set, uses the real reference implementation, and refuses to diff
dumps that aren't comparable.

## Components

| File | Role |
|---|---|
| `qprobe.h` | The on-disk format + canonical tensor names. Both sides include it. |
| `qprobe_ref.c` | Reference dumper. Links `libllama`. Emits logits + per-layer inputs. |
| `qprobe_picolm.c` | PicoLM-side writer. Enabled by `PICOLM_QPROBE=/path`. |
| `qprobe_cmp.py` | Comparator. Refuses invalid diffs; prints first divergence + drift table. |
| `qprobe.sh` | Glue. Builds the ref tool, guards a stale `libllama`, runs both, compares. |

## Design decisions that matter

**The format is text and line-oriented** so it can be inspected with `head`,
diffed with `diff`, and parsed in ten lines of anything. `%.9g` round-trips
float32 exactly, so no tolerance arithmetic happens on the writer side.

**`l%d_res_in` is not the mixer input.** For hyper-connection models
(Qwen4/GLM-5/SenseNova) llama.cpp's `llama_get_embeddings_layer_inp(il)` is the
*stream mean of the hc residual before PLE and before hc_mix*
(`qwen4exp.cpp:509`). Conflating it with the post-mix vector produced a 111x
"divergence" during development of this tool that was purely a capture-point
mismatch. Hence two distinct names: `l%d_res_in` (both engines) and `l%d_mix`
(PicoLM only, since llama.cpp does not expose it — the comparator downgrades
"only in test" to a warning rather than an error).

**The comparability gate is the most valuable part.** `arch`, `n_vocab` and a
prompt hash must match, or the tool exits 3 without printing a diff. This is the
single check that would have saved the most time historically.

**Logits get top-k set overlap, not just elementwise tolerance.** Two correct
implementations agree to ~1e-3 but can still flip a greedy token at a near tie.
Reporting that as a bug wastes time; top-k overlap is what "same beliefs" means.

**Stale-reference guard.** If `libllama.so` is older than the model source the
script warns loudly. A stale lib silently produces plausible-looking wrong
numbers — that exact trap cost a full day.

## Porting it to another architecture

1. Build `qprobe_ref` (see the compile line in `qprobe.sh`).
2. Add three calls to your `model_forward_*`:
   - `qprobe_begin(arch, model, prompt, n_vocab, pos)`
   - `qprobe_layer(l, "in"|"mix"|"attn"|"ffn", buf, n, pos)` around each stage
   - `qprobe_final(...)` / `qprobe_logits(...)` before returning
3. Compare. Work down the drift table.

Emit the buffer your code *actually uses*. The hook takes an explicit pointer
rather than assuming `s->x` precisely because every architecture keeps its
residual somewhere different; a dumper that guesses silently reports the wrong
buffer for exactly the models that need debugging most.

## Known limits

- llama.cpp exposes only per-layer *residual* inputs. Per-stage intermediates
  (`hc_mix`, `ple_gate`, `indexer_sel`, ...) exist in its graph as named `cb()`
  nodes but there is no public API to read them; getting those needs a patched
  reference. The drift table plus first-divergence is usually enough to narrow
  to a layer, after which targeted PicoLM-side dumps finish the job.
- Only the last prompt position is captured (extend `PICOLM_QPROBE_POS`).
- No reuse across runs: each invocation re-runs the reference (~2s on a 35B
  model at 4 threads for a 5-token prompt).
