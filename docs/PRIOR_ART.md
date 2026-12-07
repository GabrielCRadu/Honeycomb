# Honeycomb - Prior Art (Phase -1)

Date: 2026-12-07. Status: draft for review.

Rules for this file:

- Every number here is quoted from its source and marked with who measured it.
  None of them were measured by us. Our own numbers go to `bench/RESULTS.md` only.
- "Read" means we downloaded and read the code or file. "Card" means we only
  read a model card or README. "Search" means we only saw a search snippet.
- Snapshots that were read:
  - llama.cpp `ggml-org/llama.cpp` master `aa16847d7c49` (2026-12-07)
  - `Kyoufi/llama.cpp-sm8750-hexagon` at `d4d9021` (2026-12-07)
  - Hugging Face repos as served on 2026-12-07

---

## 0. Summary

1. **The "Fold 8 / v81 / 6 GB" demo was not found.** No repo, write-up or
   author. The closest match is the Kyoufi llama.cpp fork (entry 3): 512 to
   539 tok/s prefill and 18 to 20 tok/s decode with MTP for this model. That
   was on a RedMagic 10 Pro (SM8750, Hexagon **v79**, **24 GB** RAM), with the
   whole 21.8 GiB quant resident, not 6 GB. We treat the 6 GB claim as
   unsupported.
2. **Upstream llama.cpp already runs every Qwen4 op on the Hexagon NPU,
   including on v75.** It builds a v75 skel. It has HTP kernels for Gated
   DeltaNet, the QSA lightning indexer, top-k mask, the hyper-connection ops,
   MUL_MAT_ID (MoE), ssm_conv, HMX matmul and flash attention. It uses the
   unsigned PD and VTCM. It also has a MoE expert cache that streams cold
   experts from disk with O_DIRECT.
   This is the "a project already does most of this" case from the brief. A
   fork-or-build decision is needed before Phase 0 (section 3).
3. **Nobody has published a run of this model on v75 or on a 12 GB phone.**
   The published runs are on 16 GB v79 (th0rgal), 24 GB v79 (Kyoufi) and
   SM8850 through the closed QAIRT stack (Omko, 10.5 GB peak). Our target,
   6 GB resident on v75, is still open.
4. **The brief is missing some model details** (section 4). The main ones:
   - every layer has 4-stream hyper-connections
   - the Engram is llama.cpp's PLE `per_layer_token_embd`: 16 hash heads, 128
     values per row
   - the GGUF and the HF config disagree on the Engram layer index

---

## 1. Entries

### 1.1 Qwen/Qwen4-35B-A3B (official weights) - Read

- Link: https://huggingface.co/Qwen/Qwen4-35B-A3B (Apache-2.0, created 2026-12-03)
- What: BF16 safetensors (33 shards, about 107 GB), `config.json`, tokenizer
  (tiktoken plus a compat `tokenizer.json`). There is no modeling `.py` in the
  repo. The architecture lives in transformers (`qwen4_moe`), vLLM, SGLang and
  llama.cpp.
- Card: "35B with 3B activated, plus 20B n-gram embedding and 2B MTP". Hidden
  layout is 10 x (3 x (Gated DeltaNet -> MoE) -> 1 x (QSA -> MoE)). Gated
  residual with 4 branches and bottleneck rank 256.
- Reuse: `config.json` and the tensor index are the source of truth for
  `docs/FACTS.md`. The BF16 model (about 107 GB) cannot run as an oracle on a
  15 GB machine.

### 1.2 unsloth/Qwen4-35B-A3B-GGUF - Read (headers parsed by us)

- Link: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF (Apache-2.0)
- What: GGUFs from BF16 down to UD-IQ1_S. The Engram ships as its own shard
  `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` (11,520,258,240 bytes,
  10986.6 MiB of tensor data). Standalone MTP heads (Q4_K 1.5 GB to BF16 3.6 GB).
- From the parsed headers (`ref/gguf_head.py`, first 32 MB of each file only):
  - Engram tensor: `per_layer_token_embd.weight`, IQ4_NL, shape [128, 160003584].
    One row is 72 bytes (4 blocks of 18 B).
  - The hash constants are in the file:
    - 16 heads (2 n-gram orders x 8 heads per n-gram)
    - one prime vocab size and one offset per head
    - 3 multipliers, EOS 248044
  - UD-IQ2_XXS shard 1 mixes routed-expert formats: IQ2_XXS (gate/up, 24
    layers), IQ2_XS, IQ2_S and IQ3_XXS. Layer 40 (MTP) is Q4_K. Dense
    weights are Q4_K/Q6_K/Q8_0/BF16. The router is F32. token_embd is IQ4_NL
    and the output head is Q5_K.
- Card (MTP README): measured on one NVIDIA B200, the updated MTP head gives a
  mean accepted length of 3.07 with 3 draft tokens (1.51x to 1.63x).
- Reuse: our converter input. The exact tensor sizes feed MEMORY_PLAN.

### 1.3 Kyoufi/llama.cpp-sm8750-hexagon - Read (README, git log)

- Link: https://github.com/Kyoufi/llama.cpp-sm8750-hexagon (llama.cpp fork, MIT)
- What: 9 PRs on top of upstream, all dated 2026-12-07. They cover:
  - an HVX miscompile fix for HEXAGON_Tools 21.0.04
  - native v79 IQ2_XS/IQ2_S/IQ3_XXS kernels
  - a flattened cross-expert HVX MoE decode with async DMA
  - fused FP16-HMX gate/up
  - an INT8 KV layout with full-VTCM tiling
  - an O(1) sparse QSA HMX kernel ("TileWeave")
  - an unrolled PLE conv
- Author-reported numbers (RedMagic 10 Pro, SM8750 v79, 24 GB, 6 HVX threads,
  1 HMX, 8 MB VTCM), all on UD-IQ2_XXS fully resident:
  - pure CPU: about 60 t/s prefill, 11.25 t/s decode
  - HTP0 + MTP: 512 to 539 t/s prefill, 18 to 20 t/s decode
  - no MTP at 55K context: 15.2 t/s decode
  - quality: "same top p" 95.5% between NPU and CPU
- Not verified by us. Every commit landed the same day. v79 only.
- Reuse: the most advanced Hexagon kernels for this exact model. Their v75
  behaviour is untested: v75 lacks some v79 HVX float instructions, per the
  `__HVX_ARCH__ < 79` paths upstream. The toolchain miscompile note is worth
  keeping.

### 1.4 th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF - Read (card, patch, scripts)

- Link: https://huggingface.co/th0rgal/Qwen4-35B-A3B-Hexagon-HMX-GGUF (Apache-2.0)
- What: re-spliced unsloth GGUFs. The 72 routed-expert tensors in formats
  upstream HTP rejects (IQ1_S, IQ1_M, IQ2_XS) were replaced by HMX-native
  IQ2_XXS/Q2_K/Q1_0, so the graph stops bouncing back to the CPU. Tensor bytes
  were pulled with HTTP Range requests. Also includes:
  - a llama.cpp patch (`tri-v2.patch`): POSIX_FADV_RANDOM for the mmapped
    Engram, async split overlap, shared-expert overlap
  - an anti-OOM launcher script
- Author-reported numbers (Motorola Razr 60 Ultra, SM8750 v79, 16 GB):
  - CPU only: pp512 6.9 to 11.3 tok/s, decode 6.2 to 7.3
  - all-HMX "Compact" (8.89 GiB backbone + mmapped Engram): pp512 103 tok/s,
    decode 6.9 tok/s at about 1.7 W
- Lessons for us:
  - the default llama.cpp mmap readahead faults 256 KiB windows across the
    Engram and blows the RAM budget, so use random advice
  - format coverage matters: one unsupported tensor type forces a CPU round
    trip per layer
- Caveat: the README's `-ot` regex says `per_layer_tok_embd`, which does not
  match the real tensor name `per_layer_token_embd`. Either the README is
  wrong or the Engram ended up pinned. Not verified.

### 1.5 expedient-ai/CTRL-35B-A3B-NPU-Preview - Read (card)

- Link: https://huggingface.co/expedient-ai/CTRL-35B-A3B-NPU-Preview (Apache-2.0)
- What: a fine-tune of this model, packed as Q4_0 plus Q8_0 only (36.2 GB).
  Those are the two formats original upstream HTP supported. The Engram stays
  IQ4_NL on the CPU.
- Card: "has not yet been run on Snapdragon hardware". Author-measured on the
  base model: all-Q4_0 gave KL 0.40 against BF16, too lossy. Their mixed
  Q4_0/Q8_0 gave KL 0.095 on mixed text.
- Reuse: one data point for the quant plan. Plain Q4_0 for everything is not
  good enough on this model.

### 1.6 omko-ai/Qwen4-35B-A3B-QNN - Read (card)

- Link: https://huggingface.co/omko-ai/Qwen4-35B-A3B-QNN (Omko Open Model
  License, not OSI. Closed runtime `omko` on QAIRT 2.51.200)
- Vendor-reported numbers (SM8850, Snapdragon 8 Elite Gen 5), for a 2-bit
  build of 12.2 GB plus the 11.5 GB Engram:
  - decode 17.6 tok/s
  - 49.7 s to first token on a 2,000-token prompt (about 40 tok/s prefill)
  - peak memory 10.5 GB
  - KLD 0.189, same top token 86.9%
  - unsloth UD-IQ2_XS at 0.8 tok/s in their setup
- Reuse: a closed competitor. Their quality table is a useful yardstick for
  2-bit expert formats.

### 1.7 llama.cpp upstream, ggml-hexagon backend - Read (source)

- Link: https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-hexagon (MIT)
- Facts read in the source (`aa16847d7c49`):
  - **Skels:** built for v73, v75, v79 and v81 (`CMakeLists.txt`).
  - **Unsigned PD:** enabled with
    `remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE)`.
  - **VTCM:** acquired with `HAP_compute_res_acquire_cached`, with a release
    callback. Size can be overridden with `GGML_HEXAGON_VTCM_SIZE`.
  - **HMX on v75:** powered and clocked with `HAP_power_set_HMX_v2`, gated
    `__HVX_ARCH__ >= 75`.
  - **HTP ops:** MUL_MAT, MUL_MAT_ID (MoE), FLASH_ATTN_EXT,
    GATED_DELTA_NET (with a VTCM layout), LIGHTNING_INDEXER, TOP_K_MASK,
    SSM_CONV, the DSV4_HC hyper-connection ops, RMS_NORM fusions, SWIGLU,
    ROPE, GET_ROWS, and more.
  - **HMX paths:** f16 and int (w8a8) matmul and flash attention. There are
    generic DMA pipelines and online FWHT.
  - **Weight types repacked for HTP:** Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
    Q2_K..Q6_K, IQ2_XXS, IQ4_NL, MXFP4, Q1_0, Q2_0. IQ2_XS, IQ2_S, IQ3_XXS,
    IQ1_S and IQ1_M are not repacked upstream.
  - **v75 memory limit:** each DSP buffer is mapped with `HAP_mmap2` and
    capped at 4 GB. The default DSP VA budget per session is 3,355,443,200
    bytes (`HTP_OP_MAX_VMEM_DEFAULT`). Extended mapping
    (`HAP_MEM_FLAGS_EXTENDED_MAP`) exists only on v81 and newer. Several
    sessions (`GGML_HEXAGON_NDEV`) are allowed on v75 and newer, each with its
    own VA.
  - **Device type:** the HTP reports itself as a GPU-type device, so generic
    "GPU" features like the MoE cache can target it.
- Recent PRs (search plus titles):
  - #29974: HMX for batched decode and prefill
  - #29740: int HMX for Q4_0 and chunked HVX GDN prefill on v73
  - #32582: ggml-hexagon 2.0 (int HMX w8a8/w8a16, generic DMA pipelines)
  - #33166: int HMX correctness fix
  - #33347: FWHT-32
- Reuse: by far the largest body of working code for our exact target. Either
  as our base or as the kernel reference and oracle (section 3).

### 1.8 llama.cpp upstream, qwen4exp model and MoE cache - Read (source)

- `src/models/qwen4exp.cpp` (1,518 lines) is a complete C++ implementation of
  this model:
  - hyper-connection mix and combine
  - GDN with a sigmoid output gate ("the one numerical difference from
    Qwen3.5's GDN")
  - QSA: blocks of 4 keys mean-pooled, lightning-indexer scoring, top blocks
    plus the incomplete tail
  - the PLE/Engram hash on the host: xor of token times multiplier over the
    n-gram, mod the head's prime vocab, plus the head offset, with EOS
    resetting the window. A short conv follows (kernel 4, dilation = n-gram
    size).
  - MTP
- `src/llama-moe-cache.cpp` plus `docs/moe-cache.md`:
  - `--moe-cache-mib N` keeps the most used experts in device memory for
    small batches
  - when the experts exceed 1.2x the available RAM, misses are read with
    O_DIRECT on 8 threads into a ring of pinned 64 MiB slots, overlapped with
    the upload
  - `--moe-cache-cpu-share` computes part of the misses on the CPU
  - the latest commit (#33966) is dated 2026-12-07
- Caveat: written and tuned for CUDA. It requires a GPU or iGPU device type,
  which HTP reports. Nobody has published a run of it on HTP.
- Reuse: the reference oracle for Phase 1 (it runs on a PC CPU from a GGUF).
  The MoE cache is essentially our planned expert-streaming design and may
  work on HTP0 as is. That is a cheap Phase 0 experiment.

### 1.9 zhouwg / jeffzhou2000 ggml-hexagon fork - Search only

- Links: https://github.com/zhouwg/ggml-hexagon, llama.cpp PR #12326 (2025)
- What: an earlier fork with a QNN path and a direct cDSP path. The backend
  that actually merged upstream came from a CodeLinaro branch (#16547), not
  from this fork.
- Reuse: historical. Upstream has moved well past it. Not read.

### 1.10 RunAnywhere QHexRT - Card

- Links: https://huggingface.co/runanywhere (bundles), pub.dev `runanywhere_qhexrt`
- What: a proprietary runtime for LLM/VLM/STT/TTS on Hexagon v75/v79/v81.
  Bundles are tied to one arch. Built on QAIRT libraries. Small models only
  (Qwen3.5-0.8B/4B, Gemma, Whisper). Vendor-reported example: LFM2.5-230M on
  SM8850 at 12,540 tok/s prefill.
- Reuse: none. Closed source, and no MoE or Qwen4 support.

### 1.11 h2loop-ai Hexagon models - Search only

- Link: https://huggingface.co/h2loop-ai. The org page shows no public models.
  A third-party index lists `qwen3-0.6b-hexagon` and `gemma-4-e2b-hexagon`.
- Reuse: none found.

### 1.12 PowerInfer-2 - Search (paper snippets)

- Link: https://arxiv.org/abs/2406.06282
- What: neuron-cluster scheduling (dense clusters on the NPU, sparse ones on
  the CPU), a segmented neuron cache, and a fine-grained I/O-compute pipeline
  over UFS. Paper-reported: a 47B model at 11.68 tok/s on a smartphone.
  It also notes UFS reaches about half of PC NVMe sequential bandwidth.
- Reuse: the I/O-compute pipelining and the cache segmentation ideas. Its
  sparsity relies on ReLU-style activations, which this SwiGLU MoE does not
  have. Our "neuron cluster" is a whole expert.

### 1.13 LLM in a flash (Apple) - Search (paper snippets)

- Link: https://arxiv.org/abs/2312.11514
- What: "windowing" (reuse recently activated neurons) and "row-column
  bundling" (store the matching up column and down row together). Reads of
  32 KiB or more across several threads reach useful flash throughput.
- Reuse: lay each expert out contiguously in `.hcb` (gate, up and down
  together) so one expert is one large read. Measure 64 KB vs 1 MB reads on
  UFS (the brief already plans this).

### 1.14 MoE offload and caching papers - Search only

- MoE-Infinity (sequence-level expert tracking), Pre-gated MoE (adjacent-layer
  prefetch), ExpertFlow (predictive caching, reports a 91.96% hit ratio), FineMoE,
  DALI, ZIP-MoE (UMA edge), FlashMoE (ML-based cache replacement on SSD),
  "Paging the Experts" (flash-paged MoE on iPhone, arXiv 2609.29032).
- Reuse: start with LRU and LFU plus next-layer prefetch from the router
  logits of layer L applied to the hidden state at L. Log hit rates and
  compare. None of these were read in full. Read 2609.29032 before Phase 6.

### 1.15 Engram / n-gram embeddings offloaded to SSD - Search plus llama.cpp source

- vLLM docs `features/engram` and `qwen4_exp/common/ngram_embedding`: several
  hash heads, each a multiplicative-XOR hash over the n-gram suffix. Tables
  are offloaded to CPU memory by default.
- NVIDIA NeMo AutoModel `qwen3_8_flash_next/engram`: the same family.
- SemiAnalysis: Engram offload to DRAM or SSD via mmap (DeepSeek V4.1 Flash).
- Unsloth guide: the Engram goes to SSD on low-RAM machines.
- Reuse: our Engram path is per token 16 independent row reads of 72 bytes.
  Each read touches one 4 KB page, so it is latency-bound, not
  bandwidth-bound. Issue all 16 reads in parallel (io_uring or a thread pool)
  as soon as the token is known; they only need to finish by layer 1 or 2.

### 1.16 Gated DeltaNet kernels - Search plus llama.cpp source

- Papers: Gated Delta Networks (arXiv 2412.06464, extended WY form for
  chunkwise training), DeltaNet parallelization (2406.06484), GDN-2
  (2605.22791). Library: flash-linear-attention (fla).
- No mobile or DSP port found except upstream llama.cpp
  `htp/gated-delta-net-ops.c` (3,659 lines, with a VTCM layout) plus the
  chunked HVX prefill from PR #29740.
- Reuse: start from the upstream HTP GDN kernel. For decode, the per-layer
  state is 32 heads x 128 x 128 x 4 B = 2 MiB (f32), so the states of 3
  consecutive GDN layers (6 MiB) fit in 8 MB of VTCM only with almost nothing
  else. Must be measured.

### 1.17 Other runtimes: mllm, MNN, ExecuTorch with QNN, Qualcomm Genie / AI Hub - Search only

- No Qwen4 or MoE support found in any of them. mllm-NPU (2024) moves prefill
  to the NPU. MNN 3.6 supports Qwen3.5. ExecuTorch exports seen are dense
  Qwen3.5 on XNNPACK. Genie and QAIRT are the closed route that Omko uses.
- Reuse: none for this model.

---

## 2. What the numbers say (author-reported, not ours)

| Project | Chip | RAM | Resident | Prefill tok/s | Decode tok/s |
|---|---|---|---|---|---|
| Kyoufi fork | SM8750 v79 | 24 GB | about 22 GiB | 512 to 539 | 18 to 20 (MTP), 15 (no MTP, 55K) |
| Omko (closed) | SM8850 | n/a | 10.5 GB peak | about 40 | 17.6 |
| th0rgal Compact | SM8750 v79 | 16 GB | 8.9 GiB + mmap Engram | 103 (pp512) | 6.9 |
| Kyoufi CPU only | SM8750 | 24 GB | about 22 GiB | about 60 | 11.25 |

No row is on v75, and no row is close to 6 GB resident.

## 3. Decision needed: fork or build

The brief says: if a project already does most of this on v75, stop and ask.
Upstream llama.cpp does most of it. It builds for v75, has every Qwen4 op on
HTP, and has an expert cache that streams from disk. Options:

- **A. From scratch, as briefed.** Our own host runtime, `.hcb` format and DSP
  skel. llama.cpp is used only as the oracle and as reading material.
  - Most control: one FastRPC call per layer or token, a VTCM-resident fused
    MoE, our own expert scheduler.
  - Most work: we re-derive kernels that already exist (GDN, indexer, HMX
    tiling, DMA pipelines).
- **B. Fork llama.cpp.** Add a 6 GB mode to it: the expert cache in HTP
  rpcmem with UFS streaming and prefetch, v75 tuning, Engram I/O.
  - Fastest route to a working, measurable engine.
  - Bounded by ggml's graph model: many FastRPC ops per token and a generic
    scheduler, and a large C++ codebase that moves daily.
- **C. Hybrid (recommended).** Our own small C host runtime and DSP skel,
  shaped as in the brief. The DSP side ports or vendors upstream HTP kernels
  and helpers where they fit (MIT, with attribution): HVX/HMX matmul tiles,
  the GDN and lightning indexer, the DMA queue, VTCM handling. We write our
  own fused MoE layer, layer loop, expert cache and Engram reader.
  - Keeps the "few calls per token" design and the 6 GB memory model.
  - Avoids rewriting proven kernels.
  - Keeps llama.cpp as a bit-level oracle, since the same kernels are tested
    against the same CPU reference.

Whatever we pick, Phase 0 gets cheaper and stronger. The baseline can be
upstream llama.cpp with HTP0 and `--moe-cache-mib` on the S24 Ultra, a
configuration nobody has published.

## 4. Corrections to the brief (to carry into docs/FACTS.md)

| Brief says | Source says | Source |
|---|---|---|
| 40 layers, 3 GDN + 1 QSA | Same, plus MTP as layer 40 in GGUF (`block_count = 41`) | config.json, GGUF |
| 256 experts, top-8, 1 shared | Same. Expert and shared intermediate size 512. The shared expert has its own sigmoid gate | config, GGUF |
| (not mentioned) | **Hyper-connections**: 4 residual streams x 2048, low rank 256. Two mixers per layer (before the mixer and before the MoE) plus a final mixer that acts as the output norm. The residual is 4 x 2048 wide | config `hc_count`, card "Gated Residual", GGUF `hc_*` |
| Engram at layer 2 | HF config `ple_layer_ids: [2]`, GGUF `qwen4exp.ple.layers = [1]`. **Index base unresolved**; settle from the reference code in Phase 1 | config, GGUF |
| Engram = bigram/trigram hashed table | 16 hash heads (2 orders x 8 heads), rows of 128 values, total 160,003,584 rows, IQ4_NL 72 B per row. Per token: 16 row reads (2048 values). A short conv follows (kernel 4, dilation 3), with key/query norms and a gate | GGUF, qwen4exp.cpp |
| unsloth Engram file "about 11.5 GB" | 11,520,258,240 bytes (10,986.6 MiB of tensor data) | HF API, GGUF |
| Tensor `per_layer_token_embd` | Correct in GGUF. (th0rgal's README uses `per_layer_tok_embd`) | GGUF |
| about 3B active | Card says 3B. One third-party table says 3.8B. Compute it ourselves in FACTS | card |
| GDN | 16 QK heads, 32 V heads, head dim 128, conv kernel 4, sigmoid output gate | config, qwen4exp.cpp |
| QSA | 16 Q heads, 2 KV heads, head dim 256, partial RoPE 64 (interleaved M-RoPE 11/11/10). Indexer: 4 heads x 128, 1 shared key, mean pool of 4 keys, budget 2048 tokens (512 blocks) | config, card |
| Vocab | 248,320 (padded). token_embd and lm_head are untied | config |

## 5. Rough sizes from the UD-IQ2_XXS headers (to be redone exactly in FACTS and MEMORY_PLAN)

These are arithmetic on parsed tensor shapes and types, not measurements.

- **One routed expert:** gate IQ2_XXS 270,336 B + up IQ2_XXS 270,336 B +
  down IQ2_XS 303,104 B, about 0.80 MiB. At a uniform 4.5 bpw it would be
  about 1.69 MiB.
- **Routed experts, layers 0-39:** 8,880 MiB, about 8.67 GiB. The MTP
  layer's experts add 432 MiB (Q4_K).
- **Per decoded token at 0% hit rate:** 8 x 40 experts, about 257 MiB to
  read. Decode ceiling from I/O alone = UFS random-read bandwidth / (257 MiB
  x (1 - hit rate)). The bandwidth must be measured on the phone first.
- **Everything except routed experts and Engram** (dense, router F32, shared
  experts, hyper-connection weights, token_embd, output, MTP dense):
  2,003.5 MiB, about 1.96 GiB.
- **State:**
  - GDN state 30 x 2 MiB = 60 MiB (f32)
  - QSA KV 10 layers x 2 heads x 256 x 2 x 2 B = 20 KiB per token, so about
    80 MiB at 4k and about 640 MiB at 32k (f16)
- **Expert cache left in a 6 GB budget:** roughly 3 GiB, about 3,800 of
  10,240 experts (about 37%).
- **DSP-visible memory on v75:** about 3.1 GiB of VA per session. The expert
  cache plus resident weights must fit in the mapped window of one or more
  sessions, or be remapped.

## 6. Plan changes

1. **Phase 0 baseline:** run upstream llama.cpp (HTP0, v75 skel) on the S24
   Ultra in three configurations:
   - CPU only
   - HTP0 with experts mmapped from UFS (`-ot per_layer_token_embd=CPU`,
     `--no-repack -lm mmap`)
   - HTP0 plus `--moe-cache-mib` at about 3 GiB
   The quant must be HTP-repackable on v75 upstream, which rules out IQ2_XS,
   IQ2_S and IQ3_XXS. Candidates: th0rgal Compact (8.9 GiB) or our own
   re-quant of UD-IQ2_XXS's 48 non-native expert tensors to IQ2_XXS/Q2_K.
   Use the phone's 12 GB fully for the baseline and record RSS/PSS. The 6 GB
   cap applies to Honeycomb, not the baseline.
2. **Phase 1 oracle:** use llama.cpp CPU (`qwen4exp`) on the PC with
   `llama-eval-callback`, not the HF model: BF16 is about 107 GB and a 15 GB
   machine can't hold it. Use the same GGUF we deploy for kernel-level
   golden dumps. Use Q8_0 (57 GB via mmap, slow) or a remote
   reference only for quality numbers.
3. **New kernel:** the hyper-connection mix and combine (4 streams) is on the
   critical path twice per layer. Upstream has HTP ops for it
   (`dsv4-hc-ops.c`). Add it to Phase 5 between RMSNorm and GEMV.
4. **Expert format:** start with formats upstream HTP can already repack
   (IQ2_XXS, Q2_K, Q4_0, Q8_0, IQ4_NL). Evaluate IQ2_XS/IQ3_XXS (Kyoufi
   kernels, v79-only so far) later. Lay out each expert contiguously
   (gate, up, down) per "LLM in a flash" bundling.
5. **Engram I/O:**
   - use random-access advice on the mapping, or pread, never sequential
     readahead (th0rgal)
   - issue all 16 row reads at token start
   - keep a small LRU, since n-grams repeat
6. **Targets:** the "6 GB, 22 tok/s, v81" claim is unsupported.
   - The best published v79 number with everything resident is about 15
     tok/s without MTP (Kyoufi).
   - Our 12 tok/s target at 6 GB on v75 depends on the measured UFS random-read
     bandwidth and expert-cache hit rate. Re-check it after the Phase 0 UFS
     benchmark.
7. **Toolchain:** the `ghcr.io/snapdragon-toolchain/arm64-android:v0.8` image
   (Hexagon SDK 6.7.0.0, tools 21.0.04, NDK r29) works in the cloud
   environment. Kyoufi reports a qf32 miscompile in HEXAGON_Tools 21.0.04 and
   pins some files to -O2. Keep that in mind when kernels give wrong results.
