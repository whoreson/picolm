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

Some Windows setups cap page-locked memory per process (seen: ~1 GiB with 30 GiB RAM free). Then streaming switches to
**pageable mode**: the mirror stays ordinary memory and two copy threads handle all mirror traffic.
* host->device (the cold waves, i.e. the decode cost): a few threads copy mirror -> a small pinned *bounce ring*
  in parallel (CPU memory bandwidth is far above PCIe), then the DMA to the VRAM ring is a real async copy. This is
  "PAGEABLE (staged ...)" in the startup line. If the bounce buffers cannot be pinned either, it falls back to
  driver-staged copies, which are single-threaded (~7 GB/s measured) - "PAGEABLE (driver-staged copies)".
* device->host write-through of new rows runs on the second thread.
`PICOLM_KV_STREAM_STAGE_THREADS` (default 4; 0 = driver-staged), `PICOLM_KV_STREAM_BOUNCE_SLOTS` (default 4, each one
wave of K+V), `PICOLM_KV_STREAM_PAGEABLE=1` forces pageable mode, `PICOLM_KV_STREAM_NO_PAGEABLE=1` makes a failed
page-lock a hard "streaming unavailable".

## `PICOLM_KV_STREAM_MIB`: `auto` or a number
* `auto` (recommended): streams **only if the whole KV cache would not fit** in free VRAM (minus
  `PICOLM_KV_STREAM_RESERVE_MIB`, default 1536, for buffers still to be allocated); otherwise it says "not needed" and uses
  the normal cache. When it streams it starts from the *minimal* arena (tail + ring, nothing resident) and, after every
  other GPU buffer exists, **grows the resident prefix into the VRAM that is really left** minus
  `PICOLM_KV_STREAM_MARGIN_MIB` (default 512, kept for lazily allocated scratch): "resident prefix grown to N tokens".
  Every resident token is one that no longer crosses PCIe per decode step. It can no longer end up with "no VRAM budget".
* a number = MiB of VRAM for the arena, taken literally. If that exceeds the VRAM that is free, Windows may silently spill
  buffers into system memory (cudaMalloc succeeds) and everything gets slower - a warning is printed. In benchmarks a
  2048 MiB arena on a 24 GB card with a 22 GB model slowed prefill by ~25% from the first token for this reason.
If you see GPU alloc OOMs at first prefill with `auto`, raise `PICOLM_KV_STREAM_MARGIN_MIB`.

`PICOLM_KV_STREAM_STATS=1` prints, at exit, waves/bytes and (pageable mode) the staging memcpy rate, time waiting for a
free bounce slot, and how long the main thread waited on the copy threads: that shows where decode time goes.

## Where the VRAM goes, and why the resident prefix may stay small
After the weights, the pipeline/prefill-batch/scratch buffers and the margin, whatever is left becomes resident KV. The
startup log now always says what it found: `VRAM free after all buffers were allocated: X MiB (margin Y MiB)` and either
`resident prefix grown to N tokens` or `NO spare VRAM to grow ...` with the options. Rough capacity per GiB of VRAM
(16 attention layers, 4 KV heads x 256): q8_0/q8_0 ~30k tokens, q8_0/q4_0 ~39k, tq4/tq4 ~58k, tq3/tq3 ~75k.
With a 22 GB model on a 24 GB card there is typically only ~0.5 GiB of spare, i.e. a few thousand tokens at q8_0/q8_0:
the cold part of the context is then streamed on every decode step, and decode speed is set by the copy path, not by
how big the arena is. A smaller quant (Q5_K_M leaves ~1.5 GiB more) or tq4/tq4 moves the knee a long way.
The context length itself also costs VRAM (RoPE/runtime tables): a run that grew by 60 MiB at `-c 60000` can have nothing
left at `-c 200000`.

## Forced sizes that exceed free VRAM
`PICOLM_KV_STREAM_MIB=<n>` larger than the free VRAM prints a warning. Windows then lets `cudaMalloc` succeed and silently
places later allocations (the prefill buffers) in system memory: decode looks fine, prefill gets slower from the very
first token. Check: Task Manager -> GPU -> "Shared GPU memory" rising during the run; or set NVIDIA Control Panel ->
Manage 3D settings -> "CUDA - Sysmem Fallback Policy" = "Prefer No Sysmem Fallback" so oversubscription fails loudly.

At startup the log shows `measured pinned host->VRAM copy rate: X GB/s on a warm link` (the link is kept busy for ~250 ms first; a
PCIe link idles at a low speed and ramps up, so the "first copy on the idle link" figure is much lower and not meaningful). That is the ceiling for decode once the context
outgrows the resident prefix (Gen4 x16 ~22-25, Gen3 x16 or Gen4 x8 ~11-13, Gen3 x8 or Gen4 x4 ~6-7). Cross-check with
`nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv` while the GPU is busy.

`PICOLM_KV_STREAM_STATS=1` also prints, per 64 passes, `host: main thread spent X ms/pass inside the streaming attention calls`
and `GPU: first->last attention layer spans Y ms/pass`: host time vs GPU time of the same stretch of the token.
With `PICOLM_GPU_PROF=1` the streaming path reports its own kernel classes (`kvs decode kernel: resident|wave|tail`,
`kvs decode merge`, `kvs decode attn layer (stream time)`) in the `[GPROF]` table; `PICOLM_KV_STREAM_PROF_EVERY=N` prints that
cumulative table every N passes so no clean shutdown is needed (diff two tables to isolate a decode run).
`PICOLM_KV_STREAM_STATS=1` also prints, under each rate line, a GPU-side view from CUDA events around every 5th wave: how
long the compute stream stalled waiting for a wave's copy, and how long the DMA itself took (= its real GB/s).
`PICOLM_KV_STREAM_STATS=1` also prints a rate line every 64 passes (MiB streamed, GB/s, and where the copy threads and the
main thread spend their time), so a benchmark log shows the copy-path bottleneck without a clean shutdown.

## Slots (`/slots` save/restore, `--cache`)
Save flushes into the host mirror and `kvcache_save` reads it; restore rewrites the mirror and the device copies are
refilled lazily. Covered by the mock test on both mirror kinds and all three restore paths.

## Checks
`make check-kvs-wrappers` statically verifies every `kvs_active()` branch in `backend_gpu_host_misc.cu` is in the right
function and dispatches to the right `kvs_*` implementation (a misplaced `return 0` once broke /slots save).

## Proposal (not implemented): attend over the cold KV on the CPU instead of streaming it
Per attention layer the GPU already has the query q (24 heads x 256 floats, ~24 KB). Instead of copying that layer's cold KV
rows (tens of MB) over PCIe, copy q to the CPU, let the CPU read the host mirror ONCE at DRAM speed and return per query head
an online-softmax partial over the cold tokens: (max score, sum exp, acc[256]) = ~25 KB - the exact (max, sum, acc) triple the
GPU split-K merge kernel already consumes, merged as one extra split. Cost per decode token: 16 hand-offs (D2H q, CPU compute,
H2D partial) instead of 1.25 GiB over PCIe; the GPU waits for the CPU each layer (no overlap inside a token).
Two measurements decide whether it pays on a given machine, both standalone:
* `tests/cpuattn_bench.cpp` - the CPU kernel (Q8_0 K/V in the host-mirror layout, GQA, AVX-512 with a scalar fallback) with a
  correctness check against a double reference. `g++ -O3 -march=native -std=c++14 -pthread tests/cpuattn_bench.cpp -o cpuattn_bench`,
  `./cpuattn_bench --check`, then `./cpuattn_bench --n 40000 --distinct 4 --threads 16`.
* `tests/gpu_handoff_bench.cu` - the pure per-layer CPU<->GPU hand-off latency (`nvcc -O2 ...`; try the `spin` and `yield` modes).

## Micro-benchmarks on Windows/MSVC (one command)
`make msvc-bench-gpu` builds and runs both benchmarks with your detected SIMD tier, nvcc and MSVC setup (`tools/msvc_build.bat --bench --gpu`):
the CPU cold-attention kernel (correctness check, then cost per decode token at 40k/100k cold tokens, at full and half thread count)
and the CPU<->GPU hand-off latency. `make msvc-bench` = the CPU part only. Copy the whole printed block.
