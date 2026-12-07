# Honeycomb journal

Short entries, newest last.

## 2026-12-07 - Cloud environment
- Created the personal cloud environment "honeycomb". Allowed hosts: the ghcr
  blob host, Hugging Face and its CDNs. Setup script: ccache plus a Python
  venv with gguf, numpy and safetensors.
- The Snapdragon toolchain image ghcr.io/snapdragon-toolchain/arm64-android:v0.8
  pulls and runs. It contains Hexagon SDK 6.7.0.0 (hexagon-clang, tools
  21.0.04, QuRT) and NDK r29. No Qualcomm login is needed.
- The phone is not reachable from the cloud. adb, the UFS bench and all
  on-device runs happen on the user's PC.

## 2026-12-07 - Phase -1 prior art
- The "Fold 8, v81, 6 GB, 22 tok/s" demo was not found. The closest match
  is the Kyoufi llama.cpp fork: v79, 24 GB, everything resident, 512+ t/s
  prefill and 18-20 t/s decode with MTP. Treated as unsupported for our
  budget.
- Upstream llama.cpp already has every Qwen4 op on HTP with a v75 skel, plus
  a MoE expert cache with O_DIRECT streaming. This triggers the brief's
  "ask before building" rule. Options A, B and C are in PRIOR_ART section 3.
  Recommended: C (own runtime, port upstream HTP kernels).
- The brief did not mention the 4-stream hyper-connections. Added to the
  kernel list.
- The Engram layer index differs: HF config says 2, GGUF says 1. Left open
  for Phase 1.
- v75 constraint: about 3.1 GiB of DSP VA per FastRPC session, and no
  extended mmap below v81. The expert cache must live in a bounded mapped
  window, or span several sessions.
- Dead end: the HF BF16 model (about 107 GB) cannot be the oracle on a 15 GB
  machine. Use llama.cpp CPU as the oracle instead.
