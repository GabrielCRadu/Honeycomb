#!/usr/bin/env bash
# Phase 0 baseline: stock llama.cpp (Hexagon backend) on the phone.
#
# Usage:
#   bench/baseline.sh push <pkg_dir>                 push the llama.cpp package (bin/ lib/) once
#   bench/baseline.sh run <config> <model_on_device> run one configuration
#
# Configs:
#   cpu           all on the CPU (-dev none)
#   htp-dense     NPU for dense layers; routed experts and Engram stay on the CPU (mmap from UFS)
#   htp-moecache  htp-dense plus the upstream MoE cache in NPU memory (MOE_MIB, default 3072)
#   htp-all       everything except the Engram on the NPU (may not fit in 12 GB)
#   small-cpu / small-htp   small model sanity check, no tensor overrides
#
# Tunables (env): THREADS (6), CTX (4096), NGEN (128), MOE_MIB (3072), POWER (burst)
# Every run writes bench/logs/<ts>_<config>.log with the exact command and both git hashes.
source "$(dirname "$0")/common.sh"
need_device
LDIR="$DEV_DIR/llama.cpp"

case "${1:-}" in
push)
    PKG="${2:?pkg dir}"
    ash mkdir -p "$LDIR" "$DEV_DIR/models"
    "$ADB" push "$PKG/bin" "$PKG/lib" "$LDIR/" >/dev/null
    [ -f "$PKG/BUILD_INFO" ] && "$ADB" push "$PKG/BUILD_INFO" "$LDIR/" >/dev/null
    "$ADB" push "$HCOMB_ROOT/bench/device_run.sh" "$HCOMB_ROOT/bench/prompts/p512.txt" "$DEV_DIR/" >/dev/null
    ash chmod 755 "$LDIR/bin/"'*' "$DEV_DIR/device_run.sh"
    echo "pushed to $LDIR"
    exit 0 ;;
run) ;;
*) sed -n 2,18p "$0"; exit 2 ;;
esac

CFG="${2:?config}"
MODEL="${3:?model path on device}"
THREADS="${THREADS:-6}"; CTX="${CTX:-4096}"; NGEN="${NGEN:-128}"; MOE_MIB="${MOE_MIB:-3072}"; POWER="${POWER:-burst}"

COMMON="-m $MODEL -f $DEV_DIR/p512.txt -n $NGEN -c $CTX -b 512 -ub 512 -t $THREADS --temp 0 --seed 1 -no-cnv -fa on -lm mmap --no-repack"
OT_ENGRAM="per_layer_token_embd=CPU"
OT_EXPERTS="per_layer_token_embd=CPU,ffn_(gate|up|down)_exps=CPU"
case "$CFG" in
    cpu)          ARGS="$COMMON -dev none" ;;
    htp-dense)    ARGS="$COMMON -dev HTP0 -ngl 99 -ot '$OT_EXPERTS'" ;;
    htp-moecache) ARGS="$COMMON -dev HTP0 -ngl 99 -ot '$OT_EXPERTS' --moe-cache-mib $MOE_MIB" ;;
    htp-all)      ARGS="$COMMON -dev HTP0 -ngl 99 -ot '$OT_ENGRAM'" ;;
    small-cpu)    ARGS="$COMMON -dev none" ;;
    small-htp)    ARGS="$COMMON -dev HTP0 -ngl 99" ;;
    *) echo "unknown config $CFG" >&2; exit 2 ;;
esac

ENV="LD_LIBRARY_PATH=$LDIR/lib ADSP_LIBRARY_PATH='$LDIR/lib;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp' GGML_HEXAGON_POWER_MODE=$POWER"
CMD="cd $DEV_DIR && $ENV ./device_run.sh $LDIR/bin/llama-completion $ARGS"
out="$LOG_DIR/$(ts)_$CFG.log"
{
    echo "honeycomb_git=$(hcomb_git)"
    echo "llama_build=$(ash cat "$LDIR/BUILD_INFO" 2>/dev/null | tr -d '\r' | head -1)"
    echo "device=$(ash getprop ro.product.model | tr -d '\r') soc=$(ash getprop ro.soc.model | tr -d '\r')"
    echo "config=$CFG"
    echo "cmd: $CMD"
    ash "$CMD"
} 2>&1 | tee "$out"
echo
echo "== summary ($out)"
grep -E 'prompt eval time|^.*eval time|peak_vmhwm|min_memavailable|meminfo_before|exit_code|ggml-hex.*(arch|vtcm|VTCM)' "$out" | grep -v 'load time' || true
