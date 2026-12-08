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

## 2026-12-07 - Decision: option C (hybrid)
- The owner picked C. Honeycomb keeps its own C host runtime, .hcb format and
  DSP skel (few FastRPC calls per token, fused MoE, our own expert cache and
  Engram reader). Upstream llama.cpp HTP kernels (MIT) are ported where they
  fit, with attribution. llama.cpp CPU is the oracle.

## 2026-12-07 - Phase 0 prep
- Baseline model: th0rgal Full40-HMX-Compact. All expert formats are
  HTP-repackable on v75 upstream. Unsloth UD files are not (they contain
  IQ1_S, IQ2_XS, IQ2_S or IQ3_XXS experts).
- ref/gguf_head.py had wrong ids for Q1_0/Q2_0 (they are 41/42; 40 is
  NVFP4). Fixed. No number in PRIOR_ART depended on them.
- The official scripts/snapdragon/run.py calls `adb root`. Our scripts never
  do (hard rule 4).
- RSS does not include rpcmem. device_run.sh also samples the lowest
  MemAvailable.
- No computer is attached to the cloud session, so phone steps wait for the
  owner (docs/PHASE0.md).

## 2026-12-08 - Baseline model downloaded (cloud)
- th0rgal Full40-HMX-Compact, both shards, sha256 OK, 21.07 GB. Owner
  approved the download. Stored in models/ (gitignored) in the cloud
  container, for the Phase 1 oracle. The phone still needs its own copy from
  the PC (bench/get_models.sh big).
- Sanity run with llama.cpp aa16847d7c49 CPU on the cloud container
  (4 vCPU, 15 GB RAM, mmap):
  - prompt: "The capital of France is", greedy, 24 tokens
  - output: "Paris, and the capital of Germany is Berlin. The capital of Italy
    is Rome. The capital of Spain is Madrid."
  - the model loads and is coherent, and mmap paging works with the files
    (21 GB) larger than RAM
  - container speed is not a phone number, so it does not go in RESULTS.md

## 2026-12-08 - Phase 1 started (owner asked to run it in parallel with Phase 0)
- Engram layer index resolved: HF modeling_qwen4_moe.py:1534 applies PLE at
  decoder layer idx when idx + 1 is in ple_layer_ids = [2]. That is 0-based
  layer 1, the same as llama.cpp ple.layers = [1]. The brief's "layer 2" is
  1-based.
- Design written in docs/ORACLE.md: own dumper (eval-callback only prints
  partial values), HCD1 format, 3 prompts (one over 2,048 tokens for QSA),
  tdiff spec, exit checks.
- Implementation not started: the Sonnet subagent was stopped at end of day
  before writing any file. Next session: rerun it with the ORACLE.md spec.
- The cloud model copy and llama.cpp builds live in the container only and
  may be gone next session. Re-download with bench/get_models.sh big (owner
  already approved) and rebuild per docs/PHASE0.md.
