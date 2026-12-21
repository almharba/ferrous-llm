# FerrousLLM Linux port — A/B results (GTX TITAN X, sm_52 Maxwell, 12GB, 8 threads, greedy, ctx 512)

## Summary

| Model | FerrousLLM (Linux/sm_52) | llama.cpp | Ratio |
|---|---|---|---|
| Qwen3-0.6B Q8_0 (dense, fully VRAM) | ~177 T/s (peak 179) | 129 T/s | ~1.37x faster |
| Qwen3-30B-A3B Q2_K (MoE, 100% VRAM) | 42.3 T/s avg (peak 43.4; llama.cpp A/B harness: Ferrous 40.8-42.3) | 38.0 T/s | ~1.1x faster |

`scripts/ab_bench.sh` reproduces the A/B run on the same GGUF, ctx, threads, and greedy sampling.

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
