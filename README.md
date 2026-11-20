# llm-serving-goodput-24gb

SLO-aware LLM serving study on a single 24 GB GPU: how to split memory across model weights, draft model, KV cache and batch to maximize goodput, with SGLang and vLLM.

> Status: P0 (baseline) done on synthetic RAG-shaped load. P1 (weight quantization) in progress.

## Highlights (P0: NVIDIA A30 24 GB, Qwen3-4B, 2,048-token prompts, 256-token outputs)

- **KV budget, not the framework, sets goodput.** At the same KV budget (63k tokens), SGLang and vLLM reach the same goodput, 1.5 req/s. vLLM's higher default goodput comes from its 52% larger default KV pool.
- **+52% KV tokens gives at least +33% goodput.** Raising vLLM's KV pool from 63k to 96k tokens lifts goodput from 1.5 to at least 2 req/s.
- **The concurrency cap follows from memory arithmetic.** SGLang's 8.68 GiB KV pool holds 63,178 tokens, 27 requests of 2,304 tokens; the server ran at most 26 at once.

## Question

On a single 24 GB GPU, model weights, a draft model's weights and KV cache all draw on the same memory. Quantization, speculative decoding and KV cache compression each move memory between these uses. This project asks how the budget should be split when the goal is to meet a latency SLO.

1. How much goodput does each GB of KV budget buy, and where does it stop paying?
2. How much goodput does weight quantization buy once the freed memory goes to KV, and what does it cost in TTFT and answer quality?
3. At what request rate and acceptance rate does speculation help, and when does its memory cost make it hurt?

## Metric: goodput under SLO

Every optimization is judged by **goodput**: the highest request rate at which at least 99% of requests meet both the TTFT and TPOT thresholds.

| SLO tier | TTFT | TPOT | Reference |
| --- | --- | --- | --- |
| Relaxed | <= 2 s | <= 100 ms | MLPerf Inference server scenario |
| Strict | <= 450 ms | <= 40 ms | MLPerf Inference interactive scenario |

Every request's TTFT and TPOT are kept, so other SLO definitions (other thresholds, p95, or k times the unloaded latency) are recomputed offline with `analysis/recompute_slo.py`, without rerunning.

## P0 results

Relaxed-tier goodput, req/s (rate grid 0.5 req/s):

| Framework | KV pool 63k tokens | KV pool 96k tokens |
| --- | --- | --- |
| SGLang 0.5.23 | 1.5 (default) | not run |
| vLLM 0.34.0 | 1.5 (`--kv-cache-memory-bytes`) | 2 (default) |

What the runs show:

- **Peak throughput is the same for both frameworks, about 2.4 req/s** (about 610 output tokens/s). Past that, more load only lengthens the queue.
- **Admission policy changes the shape of latency, not goodput.** vLLM admits optimistically and preempts when KV runs out (up to 42 running requests, 12 to 20 preemptions per run under overload); SGLang reserves ahead (26 running requests, no retractions). At equal budget the resulting TTFT/TPOT trade-off nets out to the same relaxed goodput.
- **The strict tier is not met at any tested rate**, down to 0.5 req/s (98 to 99% attainment). A single 2,048-token prefill takes about 0.25 s on this GPU, so two near-simultaneous arrivals already break 450 ms TTFT. This is a prefill-speed limit, not a scheduling or memory one.

Setup and limits:

- Synthetic prompts (random tokens, no shared prefixes) with fixed 256-token outputs (`ignore_eos`), so KV use is the worst case. Real RAG prompts (HotpotQA) come next.
- 200 requests per run; 2 to 3 repeats per rate. Goodput resolution is the rate grid.
- vLLM's default KV pool varied by 1.6% between server starts (94,720 and 96,256 tokens).
- One GPU type (A30). SGLang at a 96k-token pool was not run.

## Hardware

| Role | GPU |
| --- | --- |
| Main experiments | NVIDIA A30, 24 GB (Ampere), UCSD DSMLP |
| Contrast (planned) | L4, 24 GB (Ada, FP8) |
| Reference (planned) | A100 |

24 GB is the cost-optimized inference tier cloud providers offer for small and medium models (L4 on AWS G6 and GCP G2, A10G on AWS G5). The pinned framework releases ship CUDA 13 builds, which need driver >= 580; `env/setup.sh` stops early on older drivers.

## Plan

| Phase | Content |
| --- | --- |
| P0 Baseline | Done: request-rate sweep, TTFT/TPOT/goodput, KV pool and admission policy |
| P1 Weight quantization | bf16, FP8 and AWQ under the same sweep on real RAG prompts; freed memory goes to KV; answer quality must recover >= 99% of bf16 F1 |
| P2 Speculative decoding | n-gram, draft model and EAGLE-style methods; acceptance rate and goodput vs. load, with the draft's memory counted |
| P3 Budget allocation | Combine with KV cache compression; goodput Pareto frontier over weights, draft model, KV cache and batch |
| P4 Write-up | Per-optimization breakdown |

Custom kernels are added only where profiling shows a kernel bottleneck; the kernels themselves live in [cuda-llm-inference-primitives-t4](https://github.com/panxyz123/cuda-llm-inference-primitives-t4). Possible extensions: chunked prefill vs. prefill/decode disaggregation (needs multiple GPUs), KV cache offload to host memory, TPU comparison.

## Reproduce

```bash
bash env/setup.sh sglang && source env/activate.sh sglang
python data/prepare_dataset.py --config configs/p0.yaml
python bench/run_sweep.py --config configs/p0.yaml --framework sglang
python analysis/goodput.py --config configs/p0.yaml
```

Answer quality (HotpotQA, EM/F1): `configs/quality.yaml`, `bench/eval_quality.py`, `analysis/compare_quality.py`.

## Measurement rules

- One open-loop client drives both frameworks; requests arrive as a Poisson process, and the sweep variable is request rate, not batch size.
- Each result records KV cache usage, running and queued requests, preemptions or retractions, and the GPU, driver, CUDA and framework versions.
- Latency is reported as p50 and p99, never the mean.
- Each configuration is warmed up and repeated; rows already in the results CSV are skipped, so sweeps resume after a pod restart.
