#!/usr/bin/env python3
"""qcmp.py -- compare two qprobe dumps tensor by tensor, per named tap.

qprobe_cmp.py is the "did the port converge" gate: it refuses invalid
comparisons and stops at the first divergence in *layer input* order. This is
the surgical companion for tap dumps, where the interesting tensors are named
ad-hoc ("comp_latent-2", "attn_mass-2", ...) and where the two engines often
emit a DIFFERENT number of elements for the same name (llama.cpp dumps all 20
compressed rows, PicoLM only the one it just wrote). Refusing those is worse
than slicing them, so here a length mismatch compares the common prefix and
says so.

    ./qcmp.py ref.qprobe test.qprobe [name-substring ...]

Prints, per tensor: cosim, rms ratio, max|d|, and -- for the sign of the bug
that matters most -- the index of the worst element. A tensor whose cosim is
1.000 but whose rms ratio is 0.88 is a *scaling* error (a missing weight, a
mask term); one whose cosim is 0.9 at ratio 1.00 is a *mixing* error (wrong
data, right magnitude). qprobe_cmp.py cannot tell you which; this can.
"""
import sys

STOP_AT_FIRST = False


def parse(path):
    tensors = {}
    cur = None
    vals = []
    expect = 0
    with open(path) as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line or line.startswith("#") or line.startswith("@meta") or line.startswith("@tok"):
                continue
            if line.startswith("@tensor "):
                if cur is not None:
                    tensors.setdefault(cur, []).append(vals)
                parts = line.split()
                cur = parts[2]
                expect = int(parts[3])
                vals = []
            else:
                vals.extend(float(x) for x in line.split())
    if cur is not None:
        tensors.setdefault(cur, []).append(vals)
    return tensors


def cosim(a, b):
    n = min(len(a), len(b))
    sa = sb = sab = 0.0
    for i in range(n):
        sa += a[i] * a[i]
        sb += b[i] * b[i]
        sab += a[i] * b[i]
    if sa <= 0 or sb <= 0:
        return 0.0
    return sab / (sa ** 0.5 * sb ** 0.5)


def rms(v):
    return (sum(x * x for x in v) / len(v)) ** 0.5 if v else 0.0


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    ref = parse(sys.argv[1])
    tst = parse(sys.argv[2])
    want = sys.argv[3:]

    names = sorted(set(ref) | set(tst))
    hdr = "%-22s %5s %8s %8s %8s %6s" % ("tensor", "n", "cosim", "ratio", "max|d|", "argmax")
    print(hdr)
    print("-" * len(hdr))
    nbad = 0
    for nm in names:
        if want and not any(w in nm for w in want):
            continue
        if nm not in ref:
            print("%-22s %5s  (test only)" % (nm, len(tst[nm][0])))
            continue
        if nm not in tst:
            print("%-22s %5s  (ref only, n=%d)" % (nm, "", len(ref[nm][0])))
            continue
        # first occurrence wins: a probe emitted once per layer appears many
        # times, and taking the last silently compares two different layers.
        a, b = ref[nm][0], tst[nm][0]
        cs = cosim(a, b)
        ra, rb = rms(a), rms(b)
        n = min(len(a), len(b))
        worst, wi = 0.0, -1
        for i in range(n):
            d = abs(a[i] - b[i])
            if d > worst:
                worst, wi = d, i
        ratio = (rb / ra) if ra > 1e-12 else 0.0
        flag = ""
        if cs < 0.9999:
            flag = "  <-- DIVE"
            nbad += 1
        print("%-22s %5d %8.5f %8.4f %8.5f %6d%s" % (nm, n, cs, ratio, worst, wi, flag))
        if len(a) != len(b):
            print("%-22s       len ref=%d test=%d (prefix compared)" % ("", len(a), len(b)))
    print("\n%d tensors diverge (cosim < 0.9999)" % nbad)
    return 0


if __name__ == "__main__":
    sys.exit(main())
