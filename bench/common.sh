#!/usr/bin/env bash
# Shared settings for the Phase 0 scripts. Runs on the PC, talks to the phone over adb.
# Never uses adb root: everything runs as the shell user in /data/local/tmp.
set -euo pipefail
HCOMB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEV_DIR="${DEV_DIR:-/data/local/tmp/hcomb}"
ADB="${ADB:-adb}"
LOG_DIR="$HCOMB_ROOT/bench/logs"
mkdir -p "$LOG_DIR"
ts() { date -u +%Y%m%dT%H%M%SZ; }
hcomb_git() { git -C "$HCOMB_ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown; }
ash() { "$ADB" shell "$@"; }
need_device() {
    if ! "$ADB" get-state >/dev/null 2>&1; then
        echo "no adb device: connect the phone, enable USB debugging and accept the prompt" >&2
        exit 1
    fi
}
