#!/system/bin/sh
# Runs on the phone (pushed by bench/baseline.sh). Starts a command, samples its
# memory every 200 ms, and prints the peaks when it exits. No root needed.
# Usage: device_run.sh <cmd> [args...]
echo "meminfo_before: $(grep -E 'MemAvailable' /proc/meminfo)"
echo "battery_temp_decic_before=$(cat /sys/class/power_supply/battery/temp 2>/dev/null)"
"$@" &
pid=$!
hwm=0; rss_anon=0; rss_file=0
min_avail=$(grep MemAvailable /proc/meminfo | tr -s ' ' | cut -d' ' -f2)
while kill -0 $pid 2>/dev/null; do
    if [ -r /proc/$pid/status ]; then
        h=$(grep VmHWM /proc/$pid/status | tr -s ' ' | cut -d' ' -f2)
        a=$(grep RssAnon /proc/$pid/status | tr -s ' ' | cut -d' ' -f2)
        f=$(grep RssFile /proc/$pid/status | tr -s ' ' | cut -d' ' -f2)
        [ -n "$h" ] && [ "$h" -gt "$hwm" ] && hwm=$h
        [ -n "$a" ] && [ "$a" -gt "$rss_anon" ] && rss_anon=$a
        [ -n "$f" ] && [ "$f" -gt "$rss_file" ] && rss_file=$f
    fi
    m=$(grep MemAvailable /proc/meminfo | tr -s ' ' | cut -d' ' -f2)
    [ -n "$m" ] && [ "$m" -lt "$min_avail" ] && min_avail=$m
    sleep 0.2
done
wait $pid
rc=$?
echo "exit_code=$rc"
echo "peak_vmhwm_kib=$hwm peak_rss_anon_kib=$rss_anon peak_rss_file_kib=$rss_file min_memavailable_kib=$min_avail"
echo "note: dma-buf (rpcmem) memory used by the NPU is not in RSS; compare min_memavailable with meminfo_before"
echo "battery_temp_decic_after=$(cat /sys/class/power_supply/battery/temp 2>/dev/null)"
