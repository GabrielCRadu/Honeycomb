#!/usr/bin/env bash
# Phone facts listed in the brief. Read-only, no root.
source "$(dirname "$0")/common.sh"
need_device
out="$LOG_DIR/$(ts)_phone_recon.txt"
{
    echo "== adb";        "$ADB" devices -l
    for p in ro.product.model ro.soc.manufacturer ro.soc.model ro.board.platform ro.build.version.release \
             ro.build.version.sdk ro.build.fingerprint ro.hardware ro.vendor.qti.soc_model; do
        printf '%s = ' "$p"; ash getprop "$p" | tr -d '\r'
    done
    echo "== meminfo";    ash cat /proc/meminfo | head -8
    echo "== cpuinfo";    ash cat /proc/cpuinfo | grep -E 'processor|CPU part|CPU variant|Features' | sort | uniq -c
    echo "== cpufreq max (kHz)"
    ash 'for c in /sys/devices/system/cpu/cpu[0-9]*; do echo "$(basename $c) $(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null)"; done'
    echo "== /data free"; ash df -h /data
    echo "== fastrpc";    ash ls -la /vendor/lib64/libcdsprpc.so /vendor/dsp/cdsp/ 2>&1 | head -30
    echo "== ufs";        ash 'cat /sys/block/sda/queue/scheduler /sys/block/sda/queue/read_ahead_kb 2>&1; ls /sys/class/ufs* 2>&1 | head'
    echo "== thermal";    ash 'cat /sys/class/power_supply/battery/temp 2>&1'
} 2>&1 | tee "$out"
echo "saved $out"
