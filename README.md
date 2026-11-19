# llm-serving-goodput-24gb

SLO-aware LLM serving study on a single 24 GB GPU: how to split memory across draft model, KV cache and batch to maximize goodput, with SGLang and vLLM.

> Status: in progress. Phase P0 (baseline) has started. No results yet.

## Question

On a single 24 GB GPU, the draft model's weights and its KV cache compete with the target model's KV cache and the batch for the same memory. Speculative decoding, KV cache compression and custom kernels each help in isolation, but they draw on one budget. This project asks how that budget should be split when the goal is to meet a latency SLO.

1. At what request rate and acceptance rate does speculation help, and when does it hurt?
2. Can memory saved by KV cache compression be given to a draft model or a larger batch?
3. How much of a custom kernel's speedup (fused RMSNorm + INT8) survives in end-to-end serving?

## Metric: goodput under SLO

Every optimization is judged by **goodput**: the highest request rate at which p99 of requests meet both the TTFT and TPOT thresholds.

| SLO tier | TTFT | TPOT | Reference |
| --- | --- | --- | --- |
| Relaxed | <= 2 s | <= 100 ms | MLPerf Inference server scenario |
| Strict | <= 450 ms | <= 40 ms | MLPerf Inference interactive scenario |

A second view scales the SLO as k times the unloaded single-request latency, to compare models and GPUs on equal terms.

## Scenario

- **Main: RAG / knowledge QA.** Long inputs, medium outputs. Stresses both KV memory and TTFT; reusable context gives speculation room to work.
- **Contrast: chat assistant or offline batch** (to be decided), to show that the best configuration changes with the workload.

24 GB is the cost-optimized inference tier that cloud providers offer for small and medium models (NVIDIA L4 on AWS G6 and GCP G2, A10G on AWS G5).

## Hardware

| Role | GPU |
| --- | --- |
| Main experiments | RTX A5000, 24 GB (Ampere) |
| Contrast | L4, 24 GB (Ada, FP8) |
| Reference | A100 |

## Plan

| Phase | Content |
| --- | --- |
| P0 Baseline | SGLang and vLLM on one GPU; sweep request rate; TTFT, TPOT, throughput and goodput; chunked prefill on/off and chunk size; roofline view of decode |
| P1 Custom kernels | Integrate fused RMSNorm + INT8 kernels into the serving path; measure end-to-end gain |
| P2 Speculative decoding | n-gram, draft model and EAGLE-style methods; acceptance rate and goodput vs. load |
| P3 Budget allocation | Combine with KV cache compression; goodput Pareto frontier over draft model, KV cache and batch |
| P4 Write-up | Per-optimization breakdown |

Possible extensions: prefill/decode disaggregation (needs multiple GPUs), KV cache offload to host memory, TPU comparison.

## Measurement rules

- Requests arrive as a Poisson process; the sweep variable is request rate, not batch size.
- Each result records KV cache usage, max concurrency, retract count and chunked prefill settings, along with GPU, driver, CUDA and framework versions.
- Latency is reported as p50 and p99, never the mean.
- Each configuration is warmed up and repeated at least 3 times.
