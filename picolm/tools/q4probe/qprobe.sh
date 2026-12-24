#!/bin/sh
# qprobe.sh -- one command: dump the reference AND picolm for the same prompt,
# then report the first diverging tensor.
#
#   ./qprobe.sh -m MODEL.gguf -p "The capital of France is" [-c CTX] [-L]
#
# WHY A WRAPPER
# -------------
# The failure mode this prevents is the one that has cost the most time in this
# repo: comparing two dumps that were taken with different prompts, different
# models, or different architectures. Those produce a diff that looks like a bug
# and is not. This script builds ONE parameter set and hands the identical values
# to both engines, then gates on the comparability check in qprobe_cmp.py.
#
# It also refuses to run if the reference binary is older than the reference
# source, because a stale libllama silently produces wrong tokens (that exact
# trap cost a full day on Qwen4).
#
# Environment:
#   QPROBE_LCPP   path to llama.cpp (default /home/jani/llama.cpp)
#   QPROBE_PICOLM path to the picolm binary (default ./picolm)
#   QPROBE_POS    token position to capture (default: last prompt token)
#   QPROBE_KEEP   keep dumps even on success (default: keep on failure only)
#   QPROBE_NOFA   set to run the reference with flash attention OFF.  llama.cpp's
#                 FA path rounds Q to f16 (and f16-accumulates the score) before
#                 the kq dot, so it disagrees with an f32-Q implementation by
#                 ~1e-3 in the attention output -- enough to put the first
#                 "divergence" at layer 1 on any model.  Use it to judge a port
#                 against the exact reference math rather than against llama's
#                 FA approximation.  (BF16-weight models have the same effect
#                 from llama's bf16 activation type; not switchable.)
#   QPROBE_LOG    set to see the reference's own llama.cpp log
set -u

LCPP=${QPROBE_LCPP:-/home/jani/llama.cpp}
PICOLM_BIN=${QPROBE_PICOLM:-./picolm}
DIR=$(cd "$(dirname "$0")" && pwd)
REF_BIN="$DIR/qprobe_ref"
CMP="$DIR/qprobe_cmp.py"

MODEL=""; PROMPT=""; CTX=512; LAYERS=1; BOS=""; TAPS=""

while [ $# -gt 0 ]; do
    case "$1" in
        -m) MODEL=$2; shift 2 ;;
        -p) PROMPT=$2; shift 2 ;;
        -c) CTX=$2; shift 2 ;;
        -L) LAYERS=1; shift ;;
        -b) BOS=-b; shift ;;
        -T) TAPS=$2; shift 2 ;;
        -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done
[ -n "$MODEL" ] || { echo "error: -m MODEL required" >&2; exit 2; }
[ -n "$PROMPT" ] || { echo "error: -p PROMPT required" >&2; exit 2; }
[ -x "$PICOLM_BIN" ] || { echo "error: no picolm binary at $PICOLM_BIN" >&2; exit 2; }

# ---- build the reference tool if needed, and refuse a stale lib -------------
LIB=$(ls "$LCPP"/build/bin/libllama.so.1.* 2>/dev/null | sort -V | tail -1)
[ -n "$LIB" ] || { echo "error: no libllama.so under $LCPP/build/bin" >&2; exit 2; }
# qprobe_ref.c calls ggml_* directly (ggml_nelements, ggml_backend_tensor_get for
# the -T tap), and current linkers no longer resolve those through libllama.so's
# own dependencies: you get "undefined reference to ggml_backend_tensor_get ...
# DSO missing from command line". List ggml explicitly.
#
# This was broken, and it is why a badly wrong DeepSeek-V4.1 port went unnoticed:
# the one-command checker could not build its oracle, so nobody ran it. Keep this
# build line working -- it is the gate, not a convenience.
LIB_GGML=$(ls "$LCPP"/build/bin/libggml.so 2>/dev/null | head -1)
LIB_GGML_BASE=$(ls "$LCPP"/build/bin/libggml-base.so 2>/dev/null | head -1)
if [ -z "$LIB_GGML" ] || [ -z "$LIB_GGML_BASE" ]; then
    echo "error: need libggml.so and libggml-base.so under $LCPP/build/bin" >&2
    exit 2
fi
if [ ! -x "$REF_BIN" ] || [ "$DIR/qprobe_ref.c" -nt "$REF_BIN" ]; then
    echo "== building qprobe_ref" >&2
    cc -O2 -o "$REF_BIN" "$DIR/qprobe_ref.c" -I"$DIR" \
       -I"$LCPP/include" -I"$LCPP/ggml/include" "$LIB" "$LIB_GGML" "$LIB_GGML_BASE" \
       -Wl,-rpath,"$LCPP/build/bin" -lm -lstdc++ || exit 2
fi
# qwen4exp is recent; if the lib predates the model file, the oracle is wrong.
if [ "$LCPP/src/models/qwen4exp.cpp" -nt "$LIB" ]; then
    echo "WARNING: libllama is OLDER than qwen4exp.cpp -- rebuild it:" >&2
    echo "  cmake --build $LCPP/build --target llama -j" >&2
fi

REF_OUT=${TMPDIR:-/tmp}/qprobe_ref.$$.qprobe
PIC_OUT=${TMPDIR:-/tmp}/qprobe_pico.$$.qprobe
trap 'rm -f "$REF_OUT" "$PIC_OUT"' EXIT

echo "== reference (llama.cpp)" >&2
"$REF_BIN" "$MODEL" -p "$PROMPT" $BOS -o "$REF_OUT" $( [ "$LAYERS" = 1 ] && echo -L ) $( [ -n "$TAPS" ] && echo "-T $TAPS" ) 2>&1 \
    | sed 's/^/   /' >&2

# Capture position.
#
# PicoLM resolves "the last prompt token" ITSELF (qprobe_set_last_pos(), called
# when it prints the prompt token count), so this wrapper does NOT probe for it.
# Probing was the source of a real bug: a separate dry run + an optional env
# forward meant the value could fail to reach the capturing process, and the
# dump silently landed on position 0 while the reference reported position N-1.
# A position mismatch looks exactly like a broken embedding lookup, so it cost a
# session. Never resolve it out-of-band again.
#
# QPROBE_POS remains as an explicit override for multi-token captures.
echo "== picolm (capture pos=${QPROBE_POS:-last prompt token})" >&2
PICOLM_QPROBE="$PIC_OUT" \
  PICOLM_QPROBE_PROMPT="$PROMPT" \
  PICOLM_QPROBE_POS="${QPROBE_POS:-}" \
    "$PICOLM_BIN" "$MODEL" -c "$CTX" -p "$PROMPT" -n 1 -t 0 2>&1 \
    | sed 's/^/   /' >&2

if [ ! -s "$PIC_OUT" ]; then
    echo "error: picolm produced no dump (PICOLM_QPROBE unsupported for this arch?)" >&2
    exit 2
fi

echo "== compare" >&2
python3 "$CMP" "$REF_OUT" "$PIC_OUT"
rc=$?

if [ $rc -ne 0 ]; then
    echo "" >&2
    echo "dumps kept: $REF_OUT $PIC_OUT" >&2
    trap - EXIT
elif [ "${QPROBE_KEEP:-0}" = 1 ]; then
    echo "dumps: $REF_OUT $PIC_OUT" >&2
    trap - EXIT
fi
exit $rc
