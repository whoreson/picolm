#!/usr/bin/env python3
"""qprobe_cmp.py -- compare two qprobe dumps and localise the first divergence.

Design notes (why it looks like this)
-------------------------------------
1. IT REFUSES INVALID COMPARISONS. The single most expensive mistake observed in
   this repo was comparing against the wrong reference (a Qwen3.6 dump used as a
   Qwen4 oracle) and then spending hours interpreting noise. Vocab size, arch and
   prompt hash must match or this exits 3 without printing any diff.

2. IT REPORTS THE FIRST DIVERGENCE PER TENSOR NAME, not just the logits. Final
   logits tell you *that* something is wrong; the per-layer inputs tell you
   *where*. For a port, "layer 17 is the first layer whose input exceeds
   tolerance" is the whole answer.

3. TOLERANCE IS ON RELATIVE ERROR *AND* A FLOOR. A pure relative test explodes on
   near-zero activations; a pure absolute test hides errors on large ones. We
   use  rel <= rtol  OR  abs <= atol, with atol scaled to the tensor's own RMS so
   one setting works for unit-scale activations and 20-scale logits alike.

4. LOGITS GET A SEPARATE, MORE FORGIVING CHECK: top-k set overlap and rank
   agreement. Two implementations that agree to 1e-3 in logits can still flip a
   greedy token at a near-tie; that is not a bug, and reporting it as one wastes
   time. Rank/top-k agreement is what "same beliefs" actually means.

Exit codes: 0 = agree (within tolerance and top-k), 1 = numeric divergence,
            2 = usage/parse error, 3 = dumps not comparable, 4 = structure differs.
"""
import argparse
import math
import sys

FIRST_DIVERGENCE_ONLY = True


class Dump:
    def __init__(self):
        self.meta = {}
        self.tokens = []
        self.tensors = {}          # (pos, name) -> list[float]

    def get(self, pos, name):
        return self.tensors.get((pos, name))


def parse(path):
    d = Dump()
    cur = None                 # (pos, name)
    cur_vals = []
    expect = 0

    def finish():
        nonlocal cur, cur_vals, expect
        if cur is not None:
            if len(cur_vals) != expect:
                raise ValueError(
                    "%s: tensor %s pos %d declared %d values, got %d"
                    % (path, cur[1], cur[0], expect, len(cur_vals)))
            d.tensors[cur] = cur_vals
        cur, cur_vals, expect = None, [], 0

    with open(path, "r") as fh:
        first = True
        for ln, raw in enumerate(fh, 1):
            line = raw.rstrip("\n")
            if first:
                first = False
                if not line.startswith("# qprobe"):
                    raise ValueError("%s: not a qprobe dump (line 1 = %r)" % (path, line))
                continue
            if not line:
                continue
            if line.startswith("@meta "):
                k, _, v = line[6:].partition("=")
                d.meta[k] = v
                if k == "tokens":
                    d.tokens = [(i, int(x)) for i, x in enumerate(v.split())]
            elif line.startswith("@tok "):
                if not any(t[0] == int(line.split()[1]) for t in d.tokens if len(t) == 2):
                    parts = line.split(None, 3)
                    d.tokens.append((int(parts[1]), int(parts[2]),
                                     parts[3].strip('"') if len(parts) > 3 else ""))
            elif line.startswith("@tensor "):
                finish()
                parts = line.split()
                pos, name, n = int(parts[1]), parts[2], int(parts[3])
                cur, expect = (pos, name), n
            else:
                if cur is None:
                    raise ValueError("%s:%d: data line outside a tensor block" % (path, ln))
                cur_vals.extend(float(x) for x in line.split())
    finish()
    return d


def rms(v):
    if not v:
        return 0.0
    return math.sqrt(sum(x * x for x in v) / len(v))


def compare_vec(a, b, atol, rtol):
    """Return (ok, worst_abs, worst_rel, worst_index, n_bad)."""
    if len(a) != len(b):
        return (False, float("inf"), float("inf"), -1, len(a))
    worst_abs = worst_rel = 0.0
    worst_i = -1
    n_bad = 0
    scale = max(rms(a), 1e-9)
    for i, (x, y) in enumerate(zip(a, b)):
        d = abs(x - y)
        r = d / max(abs(x), abs(y), 1e-9)
        if d > worst_abs:
            worst_abs, worst_i = d, i
        worst_rel = max(worst_rel, r)
        if d > atol * scale and r > rtol:
            n_bad += 1
    return (n_bad == 0, worst_abs, worst_rel, worst_i, n_bad)


def cosim(a, b):
    """Cosine similarity. This is the signal that tells a WRONG VECTOR apart
    from a SCALED one: quantisation noise and harmless reassociation keep
    cosim > 0.999, while a wrong row / wrong position / wrong layout lands far
    below 1. Reporting only an RMS ratio invites the reader to dismiss a
    genuinely unrelated vector as 'just a magnitude difference'."""
    if len(a) != len(b):
        return 0.0
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def topk(v, k):
    idx = sorted(range(len(v)), key=lambda i: -v[i])[:k]
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("test")
    ap.add_argument("--rtol", type=float, default=2e-3,
                    help="relative tolerance per element (default 2e-3)")
    ap.add_argument("--atol", type=float, default=1e-3,
                    help="absolute tolerance as a fraction of the tensor RMS "
                         "(default 1e-3)")
    ap.add_argument("--topk", type=int, default=5,
                    help="top-k overlap required for logits (default 5)")
    ap.add_argument("--all", action="store_true",
                    help="report every diverging tensor, not just the first")
    ap.add_argument("--quiet", action="store_true", help="only the verdict")
    ap.add_argument("--table", action="store_true",
                    help="per-layer RMS ratio table (localises a drift)")
    args = ap.parse_args()

    try:
        R = parse(args.ref)
        T = parse(args.test)
    except (OSError, ValueError) as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 2

    # ---- comparability gate -------------------------------------------------
    # PicoLM prepends a BOS token when the GGUF says add_bos_token, so its
    # prompt_tokens are [BOS] + the raw sequence while the reference dumps the
    # raw sequence.  That shifts every captured position by one: the two
    # dumps then report different `pos` values for the SAME token.  Detect
    # that (test tokens == ref tokens with one extra leading id) and re-key
    # the test dump's tensors by pos-1, instead of refusing -- or worse,
    # diffing two different tokens.  If the token sequences differ any other
    # way, the pos mismatch is still a refusal.
    def _ids(d):
        return [t[1] for t in d.tokens] if d.tokens else None
    r_ids, t_ids = _ids(R), _ids(T)
    bos_shift = False
    if r_ids is not None and t_ids is not None and r_ids != t_ids \
            and len(t_ids) == len(r_ids) + 1 and t_ids[1:] == r_ids:
        print("NOTE: test dump has one extra leading token (BOS prepended); "
              "shifting test positions by -1 to align on token id", file=sys.stderr)
        T.tensors = {(p - 1, n): v for (p, n), v in list(T.tensors.items()) if p > 0}
        bos_shift = True

    # The prompt STRING hash can match while the TOKENIZERS disagree.  Two
    # engines given identical text can split it into different pieces: the
    # 14-token prompt "Robert Boulter is ..." came out as
    #   llama.cpp: Robert | B | oul | ter | is ...
    #   PicoLM   : Robert | <3 different ids> | is ...
    # i.e. the SAME word got tokenized two ways (different BPE merge set /
    # vocab ordering).  Both dumps then have the same n_prompt, the same
    # prompt hash and the same pos, so nothing in the old gate fired -- but
    # the two engines were asked to predict from DIFFERENT token sequences,
    # and the resulting per-layer "divergence" (ratio 0.99, cosim 0.97 at
    # l28) is an artifact of that, not a port bug.  This is the same failure
    # mode the comparability gate exists to prevent, so it must be a
    # refusal, not a warning: there is no way to diff two token sequences.
    tokbad = None
    if r_ids is not None and t_ids is not None and not bos_shift \
            and r_ids != t_ids:
        if len(r_ids) != len(t_ids):
            tokbad = ("prompt token COUNT differs: ref=%d test=%d"
                      % (len(r_ids), len(t_ids)))
        else:
            first = next(i for i, (a, b) in enumerate(zip(r_ids, t_ids))
                         if a != b)
            tokbad = ("prompt token ids differ from index %d on:\n"
                      "    ref : ... %s ...\n"
                      "    test: ... %s ...\n"
                      "    (identical text, different tokenization -- the two\n"
                      "     engines are not predicting from the same tokens)"
                      % (first,
                         " ".join(str(x) for x in r_ids[max(0, first - 2):first + 4]),
                         " ".join(str(x) for x in t_ids[max(0, first - 2):first + 4])))
    bad = []
    if tokbad:
        bad.append(tokbad)
    for k in ("n_vocab", "arch", "prompt"):
        rv, tv = R.meta.get(k), T.meta.get(k)
        if rv != tv:
            bad.append("%s: ref=%r test=%r" % (k, rv, tv))
    if bad:
        print("NOT COMPARABLE -- refusing to diff:", file=sys.stderr)
        for b in bad:
            print("  " + b, file=sys.stderr)
        print("  (a diff here would be noise; check you dumped the same model,\n"
              "   the same prompt and the same architecture)", file=sys.stderr)
        return 3

    if not args.quiet:
        print("ref : %s  engine=%s arch=%s dtype=%s"
              % (args.ref, R.meta.get("engine"), R.meta.get("arch"), R.meta.get("dtype", "?")))
        print("test: %s  engine=%s arch=%s dtype=%s"
              % (args.test, T.meta.get("engine"), T.meta.get("arch"), T.meta.get("dtype", "?")))

    # ---- structure ----------------------------------------------------------
    rnames = set(n for (_, n) in R.tensors)
    tnames = set(n for (_, n) in T.tensors)
    only_r, only_t = rnames - tnames, tnames - rnames
    def brief(names):
        n = sorted(names)
        if len(n) <= 6:
            return ", ".join(n)
        return "%d tensors (%s, ... %s)" % (len(n), ", ".join(n[:3]), n[-1])
    if only_r:
        print("only in ref : %s" % brief(only_r), file=sys.stderr)
    if only_t:
        print("only in test: %s" % brief(only_t), file=sys.stderr)
    if only_r or only_t:
        # not fatal: a partial dump is still useful, but say so loudly
        print("WARNING: dumps are not structurally identical; "
              "comparing the intersection only", file=sys.stderr)

    # ---- layer-ordered walk -------------------------------------------------
    # order: embd, then l0_in, l0_attn, l0_ffn, l0_res, l1_in, ... final, logits
    def order_key(name):
        if name.startswith("l") and "_" in name:
            head, _, tail = name.partition("_")
            try:
                return (0, int(head[1:]), {"in": 0, "attn": 1, "ffn": 2, "res": 3}.get(tail, 9))
            except ValueError:
                pass
        return (1, {"embd": -2, "final": 0, "logits": 1}.get(name, 9), 0)

    if R.meta.get("pos") != T.meta.get("pos") and not bos_shift:
        print("NOT COMPARABLE -- refusing to diff: captured positions differ "
              "(ref pos=%s test pos=%s) and the token sequences do not differ "
              "only by a leading BOS." % (R.meta.get("pos"), T.meta.get("pos")),
              file=sys.stderr)
        return 3
    common = sorted(rnames & tnames, key=order_key)
    first_bad = None
    n_bad_tensors = 0
    logits_report = None

    for name in common:
        rkeys = [k for k in R.tensors if k[1] == name]
        tkeys = [k for k in T.tensors if k[1] == name]
        for k in sorted(set(rkeys) & set(tkeys), key=lambda kk: kk[0]):
            a, b = R.tensors[k], T.tensors[k]
            ok, wabs, wrel, widx, nbad = compare_vec(a, b, args.atol, args.rtol)
            if name == "logits":
                ta, tb = topk(a, args.topk), topk(b, args.topk)
                overlap = len(set(ta) & set(tb))
                logits_report = (k[0], ok, wabs, wrel, ta, tb, overlap, a, b)
                if overlap < args.topk or wrel > 0.05:
                    n_bad_tensors += 1
                    if first_bad is None:
                        first_bad = (name, k[0], wabs, wrel, widx, nbad)
                continue
            if not ok:
                n_bad_tensors += 1
                if first_bad is None:
                    first_bad = (name, k[0], wabs, wrel, widx, nbad)
                if args.all and not args.quiet:
                    print("  DIVERGE %-10s pos=%-3d max|d|=%.4g max_rel=%.4g bad=%d/%d"
                          % (name, k[0], wabs, wrel, nbad, len(a)))
                if FIRST_DIVERGENCE_ONLY and not args.all:
                    break
        if first_bad and FIRST_DIVERGENCE_ONLY and not args.all:
            break

    # ---- per-layer drift table ----------------------------------------------
    # A correct port has ratio ~1.0 for every layer. A systematic drift is far
    # more informative than any single max|d|, because it shows WHERE the port
    # starts losing magnitude. This is the view that localises a bug fastest.
    if args.table or not args.quiet:
        rows = []
        for name in common:
            k = ("res_in",)
            if not name.startswith("l") or not name.endswith("_res_in"):
                continue
            try:
                l = int(name[1:name.index("_")])
            except ValueError:
                continue
            a = R.tensors.get((list(R.tensors and [kk for kk in R.tensors if kk[1] == name]) or [None])[0]) \
                if False else None
            rk = [kk for kk in R.tensors if kk[1] == name]
            tk = [kk for kk in T.tensors if kk[1] == name]
            if not rk or not tk:
                continue
            a, b = R.tensors[rk[0]], T.tensors[tk[0]]
            ra, rb = rms(a), rms(b)
            if ra <= 0:
                continue
            ok, wabs, wrel, widx, nbad = compare_vec(a, b, args.atol, args.rtol)
            rows.append((l, rb / ra, wabs, ok, cosim(a, b)))
        if rows:
            print("")
            print("per-layer residual drift (test_rms / ref_rms; 1.00 = perfect)")
            worst = min(rows, key=lambda r: abs(r[1] - 1.0))
            shown = rows if (args.table or len(rows) <= 14) else (
                rows[:8] + [("...", 0.0, 0.0, True, 0.0)] + rows[-4:])
            print("   %-4s %7s %8s %7s" % ("l", "ratio", "cosim", "max|d|"))
            for l, ratio, wabs, ok, cs in shown:
                if l == "...":
                    print("   ...")
                    continue
                # a cosim below ~0.99 means the vectors are not the same thing,
                # which is a much stronger statement than a magnitude mismatch
                flag = ""
                if not ok:
                    flag = "  <-- diverged"
                if cs < 0.99:
                    flag += "  <== NOT THE SAME VECTOR"
                print("   l%-3d %7.3f %8.5f %7.4f%s" % (l, ratio, cs, wabs, flag))
            print("   worst layer by magnitude: l%d (ratio %.3f)" % (worst[0], worst[1]))

    # ---- verdict ------------------------------------------------------------
    if first_bad is None:
        if not args.quiet:
            print("first divergence: none (all %d tensors within rtol=%g atol=%g*rms)"
                  % (len(common), args.rtol, args.atol))
    else:
        name, pos, wabs, wrel, widx, nbad = first_bad
        print("FIRST DIVERGENCE: %s pos=%d  max|d|=%.5g  max_rel=%.5g  "
              "(worst element %d, %d values over tolerance)"
              % (name, pos, wabs, wrel, widx, nbad))
        if name.startswith("l") and name.endswith("_in"):
            print("  -> layer %s input already differs: the bug is in layer %d "
                  "or earlier (embedding, or the previous layer's output)"
                  % (name[1:name.index("_")], int(name[1:name.index("_")]) - 1))
        print("  total diverging tensors: %d" % n_bad_tensors)

    if logits_report:
        pos, ok, wabs, wrel, ta, tb, overlap, a, b = logits_report
        print("logits pos=%d: top-%d overlap %d/%d, max_rel=%.4g, rms ref=%.3f test=%.3f (%.2fx)"
              % (pos, args.topk, overlap, args.topk, wrel, rms(a), rms(b),
                 (rms(b) / rms(a)) if rms(a) else float("nan")))
        if not args.quiet:
            print("  ref  top-%d: %s" % (args.topk, " ".join(str(i) for i in ta)))
            print("  test top-%d: %s" % (args.topk, " ".join(str(i) for i in tb)))
        if overlap < args.topk:
            print("  WARNING: top-%d set differs -- this WILL change generated text"
                  % args.topk)

    # ---- verdict, last line so it is what the reader remembers -------------
    if first_bad is None:
        print("VERDICT: AGREE  (all %d compared tensors within rtol=%g atol=%g*rms)"
              % (len(common), args.rtol, args.atol))
    else:
        name, pos, wabs, wrel, widx, nbad = first_bad
        cs = ""
        rkeys2 = [kk for kk in R.tensors if kk[1] == name]
        tkeys2 = [kk for kk in T.tensors if kk[1] == name]
        if rkeys2 and tkeys2:
            cs = ", cosim=%.4f" % cosim(R.tensors[rkeys2[0]], T.tensors[tkeys2[0]])
        print("VERDICT: DIVERGE at %s pos=%d%s -- do not trust any conclusion "
              "drawn from generated text for this model" % (name, pos, cs))

    return 0 if first_bad is None else 1


if __name__ == "__main__":
    sys.exit(main())
