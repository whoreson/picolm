#!/usr/bin/env python3
"""PICOLM_NGL regression harness: CPU vs GPU-full vs hybrid-split, per decode step.

  tools/ngl_check.py MODEL.gguf [--ngl 1,6,12,23] [--steps 6] [--prompt TEXT]
                     [--env K=V ...] [--tol 3.0] [--bin ./picolm]

Runs the binary once on the CPU (reference) and once per configuration with
PICOLM_GPU=1 [PICOLM_NGL=k], dumps logits with PICOLM_DUMP_LOGITS, and prints the
median |delta logit| vs the CPU run for every step (col 0 = last prompt position,
col 1.. = decode steps).  Judge by the SHAPE of the row, not absolute values:
a correct configuration stays flat at the CPU<->GPU noise floor; a state bug
(stale KV, wrong position, lost recurrent state) jumps by 10x at one step and
stays up.  Rows after the first argmax mismatch are flagged '*' because the
inputs have diverged and later columns are no longer comparable.
Exit status 1 if any configuration exceeds --tol before its first mismatch.
"""
import argparse, os, subprocess, sys, tempfile
import numpy as np

def read(p):
    out, cur = [], None
    for l in open(p):
        l = l.strip()
        if l.startswith("pos="): cur = []; out.append(cur)
        elif l and cur is not None: cur.append(float(l.split()[1]))
    return [np.array(c) for c in out]

def run(binp, model, prompt, steps, env, tag, extra):
    d = tempfile.mkdtemp(); path = os.path.join(d, "l.txt")
    e = dict(os.environ); e.update(env); e["PICOLM_DUMP_LOGITS"] = path
    r = subprocess.run([binp, model, "-p", prompt, "-n", str(steps), "-t", "0",
                        "-c", "256", "-j", "1"] + extra, env=e,
                       capture_output=True, text=True, timeout=3600)
    if r.returncode != 0 or not os.path.exists(path):
        print(f"[{tag}] FAILED rc={r.returncode}\n{r.stderr[-800:]}"); return None, r.stderr
    return read(path), r.stderr

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--bin", default="./picolm")
ap.add_argument("--ngl", default="1,6,12,23"); ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--prompt", default="The quick red fox jumped over the")
ap.add_argument("--tol", type=float, default=3.0)
ap.add_argument("--env", action="append", default=[])
ap.add_argument("--extra", default="")
a = ap.parse_args()
user = dict(kv.split("=", 1) for kv in a.env)
extra = a.extra.split()

ref, _ = run(a.bin, a.model, a.prompt, a.steps, user, "cpu", extra)
if ref is None: sys.exit(2)
cfgs = [("gpu-full", {"PICOLM_GPU": "1"})] + \
       [(f"ngl={k}", {"PICOLM_GPU": "1", "PICOLM_NGL": k}) for k in a.ngl.split(",") if k]
print(f"{'config':10s} " + " ".join(f"step{i:<3d}" for i in range(len(ref))) + "   (median |dlogit| vs CPU)")
bad = 0
for tag, env in cfgs:
    env = {**user, **env}
    got, err = run(a.bin, a.model, a.prompt, a.steps, env, tag, extra)
    if got is None: bad += 1; continue
    cells, tainted = [], False
    for r, g in zip(ref, got):
        m = float(np.median(np.abs(r - g)))
        cells.append(f"{m:7.2f}{'*' if tainted else ' '}")
        if not tainted and r.argmax() != g.argmax(): tainted = True
        elif not tainted and m > a.tol: bad += 1; tainted = True
    print(f"{tag:10s} " + " ".join(cells))
sys.exit(1 if bad else 0)
