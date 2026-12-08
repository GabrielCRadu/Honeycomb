#!/usr/bin/env bash
# Random-read UFS benchmark on the phone (brief: 4 KB, 64 KB, 1 MB at QD 1 and 8).
# Usage: bench/ufs_run.sh [file_mib] [seconds]
# Uses $UFSBENCH, else build/android/ufsbench (tools/ufsbench/build_android.sh).
source "$(dirname "$0")/common.sh"
need_device
FILE_MIB="${1:-8192}"
SECS="${2:-10}"
BIN="${UFSBENCH:-$HCOMB_ROOT/build/android/ufsbench}"
[ -x "$BIN" ] || { echo "missing $BIN, run tools/ufsbench/build_android.sh" >&2; exit 1; }
out="$LOG_DIR/$(ts)_ufsbench.txt"
ash mkdir -p "$DEV_DIR"
"$ADB" push "$BIN" "$DEV_DIR/ufsbench" >/dev/null
ash chmod 755 "$DEV_DIR/ufsbench"
{
    echo "honeycomb_git=$(hcomb_git) file_mib=$FILE_MIB seconds=$SECS"
    echo "cmd: ufsbench create $DEV_DIR/ufs.dat $FILE_MIB"
    ash "$DEV_DIR/ufsbench" create "$DEV_DIR/ufs.dat" "$FILE_MIB"
    for bk in 4 64 1024; do
        for qd in 1 8; do
            echo "cmd: ufsbench read $DEV_DIR/ufs.dat $bk $qd $SECS direct"
            ash "$DEV_DIR/ufsbench" read "$DEV_DIR/ufs.dat" "$bk" "$qd" "$SECS" direct
        done
    done
    # one buffered pass: first touch after dropping the file from the page cache
    echo "cmd: ufsbench read $DEV_DIR/ufs.dat 64 8 $SECS buffered"
    ash "$DEV_DIR/ufsbench" read "$DEV_DIR/ufs.dat" 64 8 "$SECS" buffered
    echo "battery_temp_decic=$(ash cat /sys/class/power_supply/battery/temp | tr -d '\r')"
} 2>&1 | tee "$out"
ash rm -f "$DEV_DIR/ufs.dat"
echo "saved $out"
