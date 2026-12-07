#!/usr/bin/env bash
# Download Phase 0 models on the PC, check sha256 where known, and push them to the phone.
# Sizes are from the Hugging Face API (2026-12-07). The big set is over the 5 GB rule:
# run it only after the owner approved.
#
# Usage: bench/get_models.sh small|big [dest_dir]
source "$(dirname "$0")/common.sh"
SET="${1:?small|big}"
DEST="${2:-$HCOMB_ROOT/models}"
mkdir -p "$DEST"
HF=https://huggingface.co

fetch() { # repo path sha256_or_dash
    local url="$HF/$1/resolve/main/$2" out="$DEST/$(basename "$2")"
    echo "== $1/$2 -> $out"
    curl -L --fail --retry 5 -C - -o "$out" "$url"
    if [ "$3" != "-" ]; then echo "$3  $out" | sha256sum -c -; fi
}

case "$SET" in
small) # 563,036,064 bytes: GDN-family sanity model for the NPU path
    fetch ggml-org/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-Q4_0.gguf - ;;
big)   # 9,550,749,792 + 11,520,258,240 bytes = about 21.1 GB
    fetch th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF Full40-HMX-Compact/Qwen4-35B-A3B-Full40-HMX-Compact-00001-of-00002.gguf \
          4660d28add2946488d443c0c460ffda453f5a1741cbd4d626b95cdfc030d9c04
    fetch th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF Full40-HMX-Compact/Qwen4-35B-A3B-Full40-HMX-Compact-00002-of-00002.gguf \
          419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 ;;
*) echo "small|big" >&2; exit 2 ;;
esac

if "$ADB" get-state >/dev/null 2>&1; then
    ash mkdir -p "$DEV_DIR/models"
    ash df -h /data
    for f in "$DEST"/*.gguf; do
        case "$SET:$(basename "$f")" in small:Qwen3.5*|big:Qwen4*) "$ADB" push "$f" "$DEV_DIR/models/" ;; esac
    done
else
    echo "phone not connected: models kept in $DEST"
fi
