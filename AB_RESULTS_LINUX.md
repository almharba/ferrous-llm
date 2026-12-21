# FerrousLLM Linux port — A/B results (GTX TITAN X, sm_52 Maxwell, 12GB, 8 threads, greedy, ctx 512)

## Summary

| Model | FerrousLLM (Linux/sm_52) | llama.cpp | Notes |
|---|---|---|---|
| Qwen3-0.6B Q8_0 (dense, fully VRAM) | ~177 T/s (peak 179) | 129 T/s | FerrousLLM ~1.37x faster |
| Qwen3-30B-A3B Q2_K (MoE, 100% VRAM) | 42.3 T/s avg (peak 43.4) | 38.0 T/s | FerrousLLM ~1.1x faster |
| Qwen4-35B-A3B Q4_K_M (MoE + 14GB PLE shard, tiered) | raw ~10-16 T/s warm; MTP peak 31.0 T/s / steady 24.6 T/s | raw tuned 27.7 T/s; MTP tuned 37.8 T/s | llama.cpp ahead on 35B when tuned |

`scripts/ab_bench.sh` reproduces the 0.6B/30B A/B run on the same GGUF, ctx, threads, and
greedy sampling. For the 35B split model, point `--model`/`-m` at shard 1; both engines
auto-discover the shard 2 PLE table (FerrousLLM can also take it explicitly via `--ple`).

## Qwen4-35B-A3B Q4_K_M head-to-head (ctx 512, 8 threads, greedy)

The 35B model is 24.5 GB backbone + 14 GB PLE shard and does not fit in 12 GB VRAM +
23 GB RAM, so both engines use tiering/partial offload. Cold first requests are much
slower; the numbers below are warmed runs (`n_predict` 64, same prompt).

| Engine / config | Decode T/s | Prompt eval T/s | Notes |
|---|---|---|---|
| FerrousLLM, no spec (64 tok, run 3) | 10.3 (earlier 16-tok run peaked 15.9) | ~40 | 93% expert requests from VRAM, 3% NVMe |
| FerrousLLM `--spec mtp` (64 tok, run 3) | 31.0 peak | ~37 | 80% draft acceptance, 2.38 tok/step |
| FerrousLLM `--spec mtp` (128 tok, run 4) | 24.6 steady | ~40 | 93.9% VRAM, 5.3% RAM, 0.7% NVMe |
| llama.cpp auto-fit, no spec | 9.1 | 31.7 | default no `-ngl`, auto placement |
| llama.cpp auto-fit + `--spec-type draft-mtp` | 13.0 | 27.9 | 71% acceptance |
| llama.cpp `-ngl 99 -cmoe --moe-cache-mib 6500 --moe-cache-cpu-share 0.5`, no spec | 27.7 (rounds 2-3: 27.7 / 27.3) | ~45 | tuned MoE GPU cache; first cold round 6.9 |
| llama.cpp same cache + `--spec-type draft-mtp --spec-draft-n-max 2` | 37.8 (rounds 2-3: 37.8 / 37.8) | ~40 | 71% acceptance, 2.42 tok/step; first round 6.1 |

Reproduce the tuned llama.cpp run:

```bash
/home/a/apps/llama.cpp/build/bin/llama-server \
  -m /home/a/Downloads/Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf \
  --ctx-size 512 -t 8 -ngl 99 -cmoe --moe-cache-mib 6500 \
  --moe-cache-cpu-share 0.5 --spec-type draft-mtp --spec-draft-n-max 2 \
  --host 127.0.0.1 --port 8129
```

The ~20 T/s peak reported on llama.cpp is consistent with MTP speculation and a warm
MoE cache; tuning `--moe-cache-mib` plus MTP reaches ~38 T/s on this machine. On 35B,
FerrousLLM's MTP helps (~2.4x over raw) but llama.cpp is currently faster; the opposite
was true on the fully VRAM-resident 30B model.

## Why the initial 30B MoE port was ~9 T/s (4x slower) and the DP4A hypothesis was wrong

Initial 30B-A3B decode on sm_52 was ~9.0-9.3 T/s. The first suspect was the lack of
hardware DP4A on Maxwell (`__CUDA_ARCH__ < 610`), because FerrousLLM had to add a
software 4-way `__dp4a` fallback in `kernels/common.cuh`.

That hypothesis does **not** explain the 4x gap:

- llama.cpp's CUDA library on this machine is also built for `sm_52`, and
  `ggml_cuda_dp4a()` in `ggml/src/ggml-cuda/common.cuh` uses the exact same
  scalar/software fallback for `__CUDA_ARCH__ < 610`. Both engines pay the
  software-DP4A cost on this GPU.
- Nsight Systems (`nsys`) profiling of 30B decode showed the per-layer GPU MoE
  kernels (`moe_batch_gate_up_q2_K_q8_1`, `moe_batch_down_add_q3_K_q8_1`) were
  the dominant GPU work (~180 µs each, ~360 µs per MoE pass in the captured
  trace), while per-layer layer timing showed host-side routing/lookup/launch
  totalling only ~8 µs/layer. The GPU MoE sync measured ~1.95 ms/layer x 48
  layers ≈ 93 ms/token, matching the ~9 T/s decode rate.
- The real root cause was the MoE indirect-graph control block (`MoeIndirectCtrl`,
  ~520 bytes with expert pointers/weights/token ids): it lived in **mapped pinned
  host RAM**, and every block of every indirect MoE kernel read fields such as
  `n_jobs`, expert pointers, token ids, and weights from it across PCIe. With
  hundreds of blocks per kernel, 48 layers, and graph replays, those small
  host-mapped reads over PCIe serialized GPU execution. Moving the control block
  into device memory immediately raised 30B decode from ~9 to ~42 T/s, confirming
  this as the cause.
- A secondary portability bug: Qwen4 35B PLE projection weights are stored
  quantized (non-f32) in the downloaded shard; the PLE path assumed f32 until it
  was changed to quantize `ple_emb` to `Q8_1` and pass `cur_q8` as the GEMV
  activation pointer (`src/qwen4.rs`).

## Fix

Commit `d3d88e9` (`Fix MoE indirect graph control block PCIe reads + Qwen4 quantized PLE`):

- Allocate a device-resident copy of `MoeIndirectCtrl` (`moe_ctrl_dev`, ping-pong
  by slot) and stage the 520-byte control block with `cuMemcpyHtoDAsync` on the
  compute stream immediately before `cuGraphLaunch` in both `src/model.rs`
  (Qwen3 MoE/30B path) and `src/qwen4.rs` (Qwen4 35B path).
- Fix Qwen4 35B PLE: quantize `ple_emb` to `Q8_1` and use `cur_q8` as the GEMV
  input for quantized PLE projections.
- Keep optional diagnostics behind env vars: `FERROUS_LAYER_TIMING`,
  `FERROUS_SYNC_MOE`, `FERROUS_DISABLE_P0`, `FERROUS_TRACE_LAUNCH`.

Result on 30B-A3B Q2_K (all 2688 experts VRAM-resident, 6144 slots 100% Tier0):

- Before: ~9.0-9.3 T/s decode (GPU Trunk + Attn ~97% of wall time)
- After: ~40-43 T/s decode (`bench` avg 42.3 T/s, peak 43.4 T/s), ~1.1x faster
  than llama.cpp's 38.0 T/s on the same model/hardware
- TTFT/prompt eval improved from ~56 T/s to ~62-70 T/s in the bench harness

## Remaining caveats

- Maxwell sm_52 has no hardware DP4A/INT8 tensor cores; software `__dp4a`
  remains a throughput ceiling for both engines.
- `info` reports hardware ceilings from a previous machine profile (187.21 GB/s
  VRAM etc.), so the telemetry `Roofline/Util%` lines are not reliable on this
  TITAN X; measured achieved VRAM bandwidth in the 30B A/B run was ~53 GB/s.
- Disk `/home` is nearly full (~1.4 GB free), so avoid writing large benchmark
  artifacts there; use `/tmp/opencode` (tmpfs).
