# Honeycomb - Results

Every number here comes from a run on the phone. Each row gives the exact
command (or script plus config), the Honeycomb git hash, and the llama.cpp
build, and links to the raw log in `bench/logs/`. No row is added without a
log.

## Device

To be filled from `bench/logs/*_phone_recon.txt`.

## Phase 0 - UFS random read (tools/ufsbench, O_DIRECT)

| block | QD | MB/s | IOPS | p50 us | p99 us | log |
|---|---|---|---|---|---|---|

## Phase 0 - Baseline: stock llama.cpp (Hexagon backend)

Model: th0rgal Full40-HMX-Compact (shard 1 sha256 4660d28a..., Engram shard 419b9385...).
Prompt: `bench/prompts/p512.txt`, greedy, 128 generated tokens.

| config | prefill tok/s | decode tok/s | peak VmHWM | min MemAvailable | honeycomb git | llama.cpp | log |
|---|---|---|---|---|---|---|---|

## Phase 0 - NPU sanity (Qwen3.5-0.8B Q4_0)

| config | prefill tok/s | decode tok/s | log |
|---|---|---|---|
