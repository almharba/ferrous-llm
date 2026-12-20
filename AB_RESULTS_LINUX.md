# FerrousLLM Linux port — A/B results (GTX TITAN X, sm_52 Maxwell, 12GB, 8 threads, greedy, ctx 512)

## 0.6B dense (Qwen3-0.6B-Q8_0, fully VRAM-resident, no tiered)
| Engine | decode T/s |
|---|---|
| FerrousLLM (Linux/sm_52) | ~177 avg (peak 179) |
| llama.cpp | 129 |
=> FerrousLLM ~1.37x faster (dense, small, on-GPU)

## 30B-A3B MoE (Qwen3-30B-A3B-Q2_K, model fits VRAM fully 10.7GB)
| Engine | decode T/s |
|---|---|
| FerrousLLM (Linux/sm_52) | 9.26 (100% VRAM expert cache) |
| llama.cpp | 38.0 |
=> FerrousLLM ~4x SLOWER on MoE

NOTE: Maxwell sm_52 has NO hardware DP4A. The kernels use a SOFTWARE __dp4a fallback
(common.cuh), which is much slower than native DP4A used by llama.cpp on Pascal+.
The README's 3-6x claims are on RTX 3050 (sm_86, hardware DP4A) and do not transfer to Maxwell.
