# P5 repeat 1 (rep 1, seed 1100)

Second repeat of the E3 sweep (PD 1P1D vs 2 x data parallel, Kaggle 2 x T4, Qwen3-4B fp16, vLLM 0.35.0), run only at the points that decide the conclusions. Same prompts as rep 0 (`../sweep_20261219/workloads.json`, rebuilt deterministically); new arrival and routing seed.

`runs.csv` was transcribed from the notebook's printed run log: the per-request raw records and server logs of this repeat were lost when the Kaggle session ended before they were downloaded. Values are rounded as printed (TTFT/TPOT to 3 to 4 decimals). Throughput, end-to-end latency and offline SLO recomputation are therefore available for rep 0 only.

## Merged with rep 0 (mean attainment over the two repeats, relaxed tier)

| Point | rep 0 | rep 1 | Mean | >= 0.99 |
| --- | --- | --- | --- | --- |
| dp chat 1.5 | 1.00 | 0.99 | 0.995 | yes |
| dp chat 2.0 | 0.97 | 0.98 | 0.975 | no |
| pd chat 0.5 | 1.00 | 1.00 | 1.000 | yes |
| pd chat 1.0 | 0.93 | 0.60 | 0.765 | no |

Chat relaxed-tier goodput: dp 1.5 req/s, pd 0.5 req/s (same boundary in both repeats; true values lie within one grid step above).

RAG p99 TPOT (dp vs pd): 0.25 req/s 404/398 ms vs 57/58 ms; 0.5 req/s 771/515 ms vs 61/58 ms (rep 0/rep 1).
