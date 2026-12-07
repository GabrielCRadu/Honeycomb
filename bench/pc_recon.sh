#!/usr/bin/env bash
# Report host facts for docs/FACTS.md. Read-only.
source "$(dirname "$0")/common.sh"
out="$LOG_DIR/$(ts)_pc_recon.txt"
{
    echo "== os";      cat /etc/os-release 2>/dev/null | head -4; uname -a
    echo "== cpu";     lscpu 2>/dev/null | grep -E 'Model name|^CPU\(s\)|Thread|Flags' | cut -c1-200
    echo "== ram";     free -h
    echo "== disk";    df -h "$HCOMB_ROOT" "$HOME"
    echo "== tools";   for t in adb docker git python3 cmake; do printf '%-8s ' "$t"; command -v "$t" >/dev/null && "$t" --version 2>&1 | head -1 || echo MISSING; done
} | tee "$out"
echo "saved $out"
