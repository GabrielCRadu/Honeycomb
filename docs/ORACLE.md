# Phase 1 - Reference oracle design

## Source of truth

- Weights: th0rgal Full40-HMX-Compact. Shard 1 sha256 `4660d28a...`, Engram
  shard sha256 `419b9385...`. These are the same bytes we convert to `.hcb`
  in Phase 2, so the oracle and Honeycomb see identical weights and the
  thresholds can be tight.
- Code: llama.cpp `aa16847d7c49c1094d076dc8e1cdd2413b485a98`, CPU backend
  only, built on an x86-64 host (for now the cloud container: 4 vCPU,
  15 GB RAM, model mmapped). The HF BF16 model (about 107 GB) does not
  fit our machines. HF modeling code is used only to settle semantics.
- Engram layer: HF `modeling_qwen4_moe.py:1534` applies PLE in decoder layer
  `layer_idx` when `layer_idx + 1` is in `ple_layer_ids` (1-based), and
  `ple_layer_ids = [2]`. llama.cpp `is_ple(1)` (0-based) applies it at the
  start of layer 1, before the hyper-connection mixer. These agree: the
  Engram is added to the input of 0-based layer 1.

## Dumper: `ref/hcomb_dump.cpp`

A small C++ program linked against libllama at the pinned commit. It sets
`cb_eval` and writes full tensors (not the few values that eval-callback
prints).

- Run: prefill the whole prompt in one batch, then greedy-decode `--n-gen N`
  tokens (default 128), one token per step.
- Tensors (regex, anchored on the ggml node name; `-<il>` is the layer
  suffix):

  | name | meaning |
  |---|---|
  | `hc_init` | embedding copied to 4 streams |
  | `ple_embd-1`, `ple_conv_out-1` | Engram gather (16 rows x 128) and PLE conv output |
  | `l_last-<il>` | hidden state (4 x 2048 hc-wide residual) after layer il |
  | `ffn_moe_logits-<il>`, `ffn_moe_topk-<il>`, `ffn_moe_weights-<il>` | router logits, top-8 ids, routing weights |
  | `indexer_top_k-<il>` | QSA block selection (QSA layers) |
  | `result_norm`, `result_output` | final norm, logits |

- Steps dumped: the prefill (step 0) and the first `--dump-steps K` decode
  steps (default 2). The decode steps exercise the n_tokens = 1 recurrent
  path, which is what the GDN decode kernel must match.
- For long prompts, `--rows-last R` keeps only the last R token rows of
  every per-token tensor, along the dimension whose size equals n_tokens.
- Always written:
  - `tokens.i32`: prompt ids
  - `gen.i32`: the greedy ids
  - `gen_top5.txt`: per decode step, top-5 ids and logprobs
- Repeated names in one layer get a `.k` occurrence suffix (k = 0, 1, ...)
  in order of evaluation.
- F16/BF16 become F32. Quantized tensors (weights) are never dumped.
  Non-contiguous views are copied element by element using `nb[]`.

## File format: HCD1

One file per tensor: `<out>/<prompt>/step<NN>/<name>.hcd`.

| offset | type | field |
|---|---|---|
| 0 | char[4] | magic "HCD1" |
| 4 | u32 | version = 1 |
| 8 | u32 | dtype: 0 = f32, 1 = i32 |
| 12 | u32 | ndim (1..4) |
| 16 | u64[4] | ne[0..3], ggml order (ne[0] fastest), unused = 1 |
| 48 | i32 | layer (-1 if none) |
| 52 | i32 | step |
| 56 | char[64] | ggml node name, NUL padded |
| 120 | u8[8] | reserved, zero |
| 128 | ... | data, little endian, contiguous |

A run also writes `MANIFEST.txt` with:
- one line per file: relative path, dtype, shape, sha256
- the exact command line
- the llama.cpp commit
- the model sha256 values
- the thread count

## Prompts (fixed, `ref/prompts/`)

1. `p1_story.txt`: English narrative, about 120 tokens.
2. `p2_code.txt`: Python source, about 200 tokens. Repeated identifiers
   exercise the n-gram hash.
3. `p3_long.txt`: about 2,600 tokens, so the QSA indexer must actually drop
   blocks (budget 2,048 tokens). Dumped with `--rows-last 64`.

Raw text, no chat template, no BOS (`add_bos_token = false` in the GGUF).

## tdiff: `tools/tdiff`

Plain C11, no dependencies.

```
tdiff [--rules FILE] [--quiet] <ref> <test>
```

- If ref and test are directories, files are matched by relative path. A
  file missing on either side is a failure.
- For f32: max_abs, rel_l2 = ||t - r|| / ||r||, cosine, plus NaN/Inf counts.
- For i32: exact match by default. Rules can select `set` mode, which
  compares rows as sets. Use it for top-k ids, where equal-probability ties
  may be ordered differently.
- Default pass: cosine >= 0.9999, rel_l2 <= 1e-3, and no NaN or Inf.
- A rules file overrides per glob. Format, one per line:
  `<glob> cos=<min> rel=<max> abs=<max> mode=<exact|set>`
- Output: one line per tensor (PASS/FAIL, metrics), then a summary. Exit 0
  only if all pass.

## Exit checks for Phase 1

1. **Reproducible:** two dumper runs with the same thread count give
   bit-identical files (tdiff max_abs = 0 everywhere, and identical sha256 in
   the manifests).
2. **Engram hash check:** `ref/engram_check.py`
   - reimplements the hash from the GGUF constants and the formula in
     llama.cpp `qwen4exp.cpp:1287` (xor of token times multiplier over the
     n-gram, mod head vocab, plus head offset, EOS resets the window)
   - dequantizes those rows from the Engram GGUF with gguf-py
   - must equal `ple_embd` exactly
3. **tdiff self-test:**
   - identical inputs pass
   - a perturbed copy (noise at 1e-2) fails
   - a swapped top-k row passes in set mode and fails in exact mode
