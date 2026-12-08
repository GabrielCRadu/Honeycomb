# Phase 0 - Recon and baseline (runbook)

Goal: a measured baseline on the Galaxy S24 Ultra (SM8650, Hexagon v75)
using stock llama.cpp with the Hexagon backend. Honeycomb must beat these
numbers. Exit: tok/s logged in `bench/RESULTS.md`.

Everything below runs on the PC with the phone on USB. No root. Every file
goes to `/data/local/tmp/hcomb` on the phone.

## What is already prepared (cloud session)

- llama.cpp `aa16847d7c49` cross-built for Android with `GGML_HEXAGON=ON`
  (skels v73/v75/v79/v81) inside `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`
  (Hexagon SDK 6.7.0.0, NDK r29). Delivered as `honeycomb-phase0-llamacpp.tar.gz`
  with a `BUILD_INFO` file and `ufsbench` next to `llama.cpp/`. The v75 skel
  was checked: ELF e_flags 0x75.
- `tools/ufsbench` (C, built for aarch64 Android as `build/android/ufsbench`).
- Scripts in `bench/`: `pc_recon.sh`, `phone_recon.sh`, `ufs_run.sh`,
  `get_models.sh`, `baseline.sh`, `device_run.sh`.

## Steps

1. Host and phone facts:
   ```
   bench/pc_recon.sh
   bench/phone_recon.sh
   ```
2. UFS random reads (writes an 8 GiB test file and deletes it afterwards.
   Needs 8 GiB free on /data):
   ```
   tar xzf honeycomb-phase0-llamacpp.tar.gz
   UFSBENCH=pkg-adb/ufsbench bench/ufs_run.sh 8192 10
   ```
3. Push the llama.cpp package (already extracted in step 2):
   ```
   bench/baseline.sh push pkg-adb/llama.cpp
   ```
4. NPU sanity with a small GDN-family model (563 MB):
   ```
   bench/get_models.sh small
   bench/baseline.sh run small-cpu /data/local/tmp/hcomb/models/Qwen3.5-0.8B-Q4_0.gguf
   bench/baseline.sh run small-htp /data/local/tmp/hcomb/models/Qwen3.5-0.8B-Q4_0.gguf
   ```
5. Big model. This is 21.1 GB to download and needs 21 GB free on /data, so
   it needs owner approval first:
   ```
   bench/get_models.sh big
   M=/data/local/tmp/hcomb/models/Qwen4-35B-A3B-Full40-HMX-Compact-00001-of-00002.gguf
   bench/baseline.sh run cpu          $M
   bench/baseline.sh run htp-dense    $M
   bench/baseline.sh run htp-moecache $M
   bench/baseline.sh run htp-all      $M   # expected to fail on 12 GB, logged anyway
   ```
6. Copy the summary lines into `bench/RESULTS.md`, then commit the logs.

## Why this model file

th0rgal Full40-HMX-Compact. Every routed expert tensor is in a format that
upstream HTP repacks on v75 (IQ2_XXS, Q1_0, Q2_K, Q4_K). Unsloth UD files
contain IQ1_S, IQ1_M, IQ2_XS, IQ2_S or IQ3_XXS experts, which fall back to
the CPU. From the parsed header: routed experts for layers 0-39 are 6,864 MiB
and everything else is 2,234 MiB. The Engram shard is the unsloth IQ4_NL
table, byte for byte.

## Configs and what each one tests

| config | experts live in | NPU does | question answered |
|---|---|---|---|
| cpu | page cache (mmap) | nothing | the pure-CPU floor |
| htp-dense | page cache (mmap) | attention, GDN, shared expert, router | is a dense-only offload worth it |
| htp-moecache | NPU-mapped cache, 3 GiB, misses from UFS | everything but cache misses | does the upstream MoE cache work on HTP at all |
| htp-all | NPU-mapped (about 8.9 GiB) | everything but Engram | expected out of memory on 12 GB and 3.1 GiB VA per session |

## Known risks

- `--moe-cache-mib` was written for CUDA and has never been reported on HTP.
  If it errors out, that is a result: log it.
- NPU memory is rpcmem (dma-buf). It does not show up in process RSS, so the
  wrapper also records the lowest MemAvailable seen during the run.
- Samsung may kill a large process (lmkd). If a run dies, the log keeps
  `exit_code`.
