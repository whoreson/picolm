#!/usr/bin/env python3
"""Cross-request KV coherence check for partial -ngl / weight streaming.

  tools/ngl_server_check.py MODEL.gguf [--ngl 12] [--bin ./picolm]

Scenario (what a chat client does): request 1 generates a few tokens -- with a
split model the CPU tail writes those rows to the HOST cache only -- then request
2 sends the same prompt + generated tokens + more, so the server reuses the prefix
and prefills only the new tokens at start_pos > 0. The device copy of the tail
layers' KV is stale for the generated rows unless it is refreshed first.

For each prompt it prints the median |dlogit| of request 2's prefill logits against
a COLD run of the identical token sequence, for:
  refresh     streaming ngl split (normal behaviour)
  no refresh  same, with PICOLM_STREAM_NO_KV_REFRESH=1   (should be WORSE)
  full-GPU    reference: shows the inherent warm-vs-cold numerical floor
Pass = 'refresh' tracks 'full-GPU' and 'no refresh' sits above both.

Uses PICOLM_SERVER_DUMP_LOGITS (server.c).  Run it from the directory containing
shaders/ if the binary is a Vulkan build.
"""
import argparse, json, os, signal, subprocess, sys, tempfile, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--bin", default="./picolm")
ap.add_argument("--ngl", default="12"); ap.add_argument("--port", type=int, default=8301)
ap.add_argument("--bos", type=int, default=256,
                help="BOS token id the server prepends (256 for tools/mk_smollm_tiny.py models, 1 for SmolLM2); -1 = none")
a = ap.parse_args()

tmp = tempfile.mkdtemp(); procs = {}
def start(tag, port, env):
    e = dict(os.environ, PICOLM_GPU="1", PICOLM_SERVER_DUMP_LOGITS=f"{tmp}/{tag}.txt", **env)
    procs[tag] = subprocess.Popen([a.bin, "--server", a.model, "--host", "127.0.0.1", "--port", str(port),
                                   "-c", "512", "-j", "1"], env=e, stdout=subprocess.DEVNULL,
                                  stderr=open(f"{tmp}/{tag}.log", "w"), start_new_session=True)
def post(port, obj, ep="completion"):
    r = subprocess.run(["curl", "-s", "-m", "600", f"localhost:{port}/{ep}", "-d", json.dumps(obj)],
                       capture_output=True, text=True)
    return json.loads(r.stdout)
def blocks(tag):
    out, cur = [], None
    try: lines = open(f"{tmp}/{tag}.txt").read().split("\n")
    except FileNotFoundError: return out
    for l in lines:
        if l.startswith("pos="): cur = []; out.append(cur)
        elif l and cur is not None: cur.append(float(l.split()[1]))
    return [np.array(b) for b in out]

P = {"W": a.port, "X": a.port + 1, "C": a.port + 2, "G": a.port + 3}
try:
    start("W", P["W"], {"PICOLM_NGL": a.ngl})
    start("X", P["X"], {"PICOLM_NGL": a.ngl, "PICOLM_STREAM_NO_KV_REFRESH": "1"})
    start("C", P["C"], {"PICOLM_NGL": a.ngl})
    start("G", P["G"], {})
    for t, port in P.items():
        for _ in range(240):
            if subprocess.run(["curl", "-s", "-m", "2", f"localhost:{port}/health"], capture_output=True).returncode == 0 \
               and "ok" in subprocess.run(["curl", "-s", "-m", "2", f"localhost:{port}/health"], capture_output=True, text=True).stdout: break
            time.sleep(0.5)
        else: sys.exit(f"server {t} did not come up; see {tmp}/{t}.log")
    base = {"temperature": 0, "stream": False, "return_tokens": True}
    prompts = ["The quick red fox jumped over the", "Once upon a time there was a little", "In the beginning the world was",
               "def fibonacci(n): return", "Dear Sir or Madam, I am writing", "The capital of France is a city"]
    print(f"{'prompt':28s} {'cache hit':>9s}  {'refresh':>8s} {'no refresh':>10s} {'full-GPU':>9s}   (median |dlogit| vs cold)")
    tot = {"W": 0.0, "X": 0.0, "G": 0.0}
    for ptxt in prompts:
        gens = {}
        for t in "WXG":
            gens[t] = post(P[t], {**base, "prompt": ptxt, "n_predict": 8, "cache_prompt": False})["tokens"]
            post(P[t], {**base, "prompt": ptxt, "n_predict": 8, "cache_prompt": True})
        pt = post(P["C"], {"content": ptxt}, "tokenize")["tokens"]
        tail = post(P["C"], {"content": " and then"}, "tokenize")["tokens"]
        ids = ([] if a.bos < 0 else [a.bos]) + pt + gens["W"] + tail
        # sanity: the cached sequence must really contain the generated rows, else this
        # tests nothing (wrong --bos makes the server's prefix match stop after the prompt)
        n0 = {t: len(blocks(t)) for t in "WXCG"}; hits = {}
        for t, cp in (("W", True), ("X", True), ("C", False), ("G", True)):
            hits[t] = post(P[t], {**base, "prompt": ids, "n_predict": 1, "cache_prompt": cp})["timings"]["cache_n"]
        if hits["W"] <= len(pt) + 1:
            sys.exit(f"prefix hit {hits['W']} did not cover the generated tokens (prompt is {len(pt)}+BOS): "
                     f"wrong --bos, or the servers' greedy generations diverged; this run proves nothing")
        first = {t: blocks(t)[n0[t]] for t in "WXCG"}
        m = {t: float(np.median(np.abs(first[t] - first["C"]))) for t in "WXG"}
        for t in m: tot[t] += m[t]
        print(f"{ptxt[:28]:28s} {hits['W']:4d}/{len(ids):<4d} {m['W']:8.3f} {m['X']:10.3f} {m['G']:9.3f}")
    n = len(prompts)
    print(f"{'mean':28s} {'':9s} {tot['W']/n:8.3f} {tot['X']/n:10.3f} {tot['G']/n:9.3f}")
    ok = tot["W"] <= tot["X"] and tot["W"] <= tot["G"] * 1.5 + 0.1
    print("PASS" if ok else "FAIL", "- refresh", "tracks full-GPU and beats no-refresh" if ok else "does not behave as expected")
    sys.exit(0 if ok else 1)
finally:
    for p in procs.values():
        try: os.killpg(p.pid, signal.SIGTERM)
        except Exception: pass
