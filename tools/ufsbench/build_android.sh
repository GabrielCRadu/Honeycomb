#!/usr/bin/env bash
# Build ufsbench for aarch64 Android. Uses $ANDROID_NDK_ROOT if set,
# otherwise the snapdragon-toolchain Docker image (which bundles NDK r29).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$ROOT/build/android"
SRC=tools/ufsbench/ufsbench.c
OUT=build/android/ufsbench
CFLAGS="-O2 -Wall -Wextra -static-libgcc"
if [ -n "${ANDROID_NDK_ROOT:-}" ]; then
    CC="$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android34-clang"
    (cd "$ROOT" && "$CC" $CFLAGS -o "$OUT" "$SRC")
else
    docker run --rm -u "$(id -u):$(id -g)" -v "$ROOT:/w" -w /w ghcr.io/snapdragon-toolchain/arm64-android:v0.8 \
        bash -lc "\$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android34-clang $CFLAGS -o $OUT $SRC"
fi
file "$ROOT/$OUT" 2>/dev/null || ls -la "$ROOT/$OUT"
