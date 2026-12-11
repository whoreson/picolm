# GPU KV streaming (CUDA, experimental)

Keeps only part of the KV cache in VRAM and streams the rest from page-locked host RAM, so context can exceed
what fits next to the weights. Off by default; nothing changes unless you set `PICOLM_KV_STREAM_MIB`.

```
PICOLM_KV_STREAM_MIB=<MiB of VRAM for KV> | auto
```
`auto` = free VRAM after the weights, minus `PICOLM_KV_STREAM_RESERVE_MIB` (default 1536; prefill buffers are
allocated after the KV cache, so leave room). If the whole cache fits in the budget it says so and uses the normal
path. Needs: CUDA sm_80+, no sliding-window layers, full-attention layers only. FA3 prefill is now ON by default
(`PICOLM_FA3_ATTN=0` turns it off); streaming requires it.

Layout per attention layer: `[0,R)` resident prefix | cold middle streamed from the host mirror in waves through a
shared ring | the last T tokens in a circular tail. Every KV row is written through to the host mirror
(`s->key_cache/val_cache`, same layout as before), which stays authoritative; `--cache`/slot save, CPU fallback and
prefix reuse keep reading it.

Knobs: `PICOLM_KV_STREAM_SLOTS` (ring slots, default 3), `PICOLM_KV_STREAM_WAVE` (tokens per wave, default 8192;
keep it large on Windows/WDDM), `PICOLM_KV_STREAM_POISON=1` (fill device buffers with NaN bytes so any unfenced
or stale read corrupts output loudly), `PICOLM_KV_STREAM_STATS=1` (waves, H2D/D2H bytes, refilled pages at exit).

## Correctness check (the only thing you need to run first)
Force streaming at a small context with a tiny budget, greedy, and diff against the normal path:
```
./picolm model.gguf -c 8192 -t 0 -n 64 --prompt-file long.txt                                   > ref.txt
PICOLM_KV_STREAM_MIB=64 PICOLM_KV_STREAM_STATS=1 ./picolm model.gguf -c 8192 -t 0 -n 64 --prompt-file long.txt > str.txt
PICOLM_KV_STREAM_MIB=64 PICOLM_KV_STREAM_POISON=1 ./picolm ...                                  # must still match
```
`long.txt` should be several thousand tokens so the middle really streams (check the INFO line and `waves=` in the
stats). Try your real `-ctk/-ctv` types, including mixed (`-ctk q8_0 -ctv q4_0`). Expect identical text, or a small
late divergence from float summation order; NaNs/garbage mean a bug.

## Tests (no GPU needed)
`make test-attn-fa3-emu && ./fa3_emu`       FA3 wave/chained-state mode against a double reference
`make test-kv-stream && ./test_kv_stream`   planner/spans/fence schedule (`--mutate` must be detected)
`make test-kv-stream-mock && ./kvstream_mock`  the real runtime on a mock GPU with exact stream/event semantics
GPU: `make test-attn-decode-gpu && ./test_attn_decode_gpu` (now also checks spans + mixed K/V types).

## Page-locked host mirror, and the pageable fallback
The host mirror should be page-locked so copies are truly async. With `PICOLM_KV_STREAM_MIB` set it is allocated with
`cudaMallocHost` right after the GPU is initialised (before the weights are uploaded); whole-block and chunked
`cudaHostRegister` are fallbacks. If the driver refuses, the log shows the CUDA error plus a `[KVS diag]` block: free
VRAM, free RAM and commit headroom (Windows), and how many GiB the driver would page-lock in 128 MiB pieces.

Some Windows setups cap page-locked memory per process (seen: exactly 1.00 GiB with 30 GiB RAM free). Then streaming
switches to **pageable mode**: the mirror stays ordinary memory and two copy threads (host->device waves, device->host
write-through) do all mirror traffic, letting the driver stage it through its own small buffers. The main thread keeps
enqueueing kernels and waits only where correctness needs it. It works at any context size but is slower than pinned
(roughly CPU-memcpy speed instead of full PCIe). The startup line says `host mirror ... PAGEABLE (copy threads)`.
`PICOLM_KV_STREAM_PAGEABLE=1` forces it (to compare speeds); `PICOLM_KV_STREAM_NO_PAGEABLE=1` makes a failed
page-lock a hard "streaming unavailable" instead. A context whose mirror fits under your cap (about 60k tokens for
27B TQ4/TQ4 here) still gets the fully pinned path.
