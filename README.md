# llm-serving-goodput-24gb

SLO-aware LLM serving study on a single 24 GB GPU: how to split memory across model weights, draft model, KV cache and batch to maximize goodput, with SGLang and vLLM.

> Status: P0 (baseline) done. P1 (weight quantization): quality gate done on all 7,405 HotpotQA validation questions; serving sweeps in progress. P2 (speculative decoding): pilot done; A30 sweeps next.

## Highlights

Qwen3-4B on one 24 GB GPU. Serving results: NVIDIA A30, 2,048-token prompts, 256-token outputs. Quality results: HotpotQA RAG prompts.

- **KV budget, not the framework, sets goodput.** At the same KV budget (63k tokens), SGLang and vLLM reach the same goodput, 1.5 req/s. vLLM's higher default goodput comes from its 52% larger default KV pool.
- **+52% KV tokens gives at least +33% goodput.** Raising vLLM's KV pool from 63k to 96k tokens lifts goodput from 1.5 to at least 2 req/s.
- **The best framework depends on the SLO.** At the same 63k-token budget, under an SLO of 3x unloaded latency (TTFT <= ~0.73 s, TPOT <= 43 ms), SGLang sustains 1.5 req/s and vLLM 1 req/s: SGLang's reservation keeps TPOT flat, vLLM's optimistic admission raises it. Recomputed from per-request records, no rerun.
- **4-bit weights keep the answers but not the citations.** On all 7,405 HotpotQA RAG questions, AWQ recovers 103% of bf16's answer F1 (95% CI 1.019 to 1.043) but only 97.7% of its citation F1 (CI 0.971 to 0.983), and writes 26% longer replies.
- **On RAG traffic, the cheapest draft wins.** N-gram speculation (no draft weights) cuts p99 TPOT by 52% at 1 req/s with TTFT unchanged. A 0.6B draft model accepts nearly as many tokens (2.84 vs 2.97 per step) but cuts TPOT by only 7% and raises p99 TTFT by 84%.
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
- **Admission policy changes the shape of latency, not goodput.** vLLM admits optimistically and preempts when KV runs out (up to 42 running requests, 12 to 20 preemptions per run under overload); SGLang reserves ahead (26 running requests, no retractions). At equal budget the trade-off nets out to the same goodput under the relaxed tier; under a tighter TPOT bound (3x unloaded latency) SGLang's flat TPOT wins, 1.5 vs 1 req/s.
- **The strict tier is not met at any tested rate**, down to 0.5 req/s (98 to 99% attainment). A single 2,048-token prefill takes about 0.25 s on this GPU, so two near-simultaneous arrivals already break 450 ms TTFT. This is a prefill-speed limit, not a scheduling or memory one.

Setup and limits:

- Synthetic prompts (random tokens, no shared prefixes) with fixed 256-token outputs (`ignore_eos`), so KV use is the worst case. Real RAG prompts (HotpotQA) come next.
- 200 requests per run; 2 to 3 repeats per rate. Goodput resolution is the rate grid.
- vLLM's default KV pool varied by 1.6% between server starts (94,720 and 96,256 tokens).
- One GPU type (A30). SGLang at a 96k-token pool was not run.

## P1 results so far: answer quality

HotpotQA distractor setting (each question with 2 gold and 8 retrieved distractor paragraphs), all 7,405 validation questions, Qwen3-4B, SGLang. Each reply has a short answer and a reason that cites documents by number, the same format the P1 serving sweeps use, so quality is measured on what would be served.

| Variant | Answer F1 | Answer-F1 recovery [95% CI] | Citation-F1 recovery [95% CI] | Mean reply tokens | Verdict (answer bar) |
| --- | --- | --- | --- | --- | --- |
| bf16 | 0.555 | baseline | baseline (F1 0.807) | 45.7 | baseline |
| AWQ 4-bit (official) | 0.573 | 1.031 [1.019, 1.043] | 0.977 [0.971, 0.983] | 57.5 | pass |
| FP8 (official) | 0.553 | 0.995 [0.987, 1.002] | 1.006 [1.001, 1.010] | 45.0 | inconclusive |

- The bar is production-style: answer-F1 recovery >= 99% of bf16, judged on the lower end of a paired bootstrap 95% CI (the bar MLPerf Inference and Red Hat's published quantized models use).
- AWQ's citation drop is significant (the CI excludes 1). Whether citations join the bar is a product decision, kept as `citation_bar` in `configs/quality.yaml`.
- FP8 loses at most 1.3% answer F1 at 95% confidence and keeps citation quality, but the CI lower bound (0.987) sits just under the 0.99 bar on the full set, so it stays inconclusive.
- Citations are scored against HotpotQA's gold supporting paragraphs, so reason quality is measured without an LLM judge. Format compliance is 99.99% or higher for all variants; 6 of 7,405 bf16 replies hit the 512-token cap.
- Run on an RTX PRO 6000 Blackwell MIG slice, which has FP8 tensor cores; on A30, FP8 most likely runs weight-only, closer to bf16, so the FP8 numbers here are conservative. A 1,000-question subset gave the same picture (bf16 F1 0.569).

## P2 pilot: speculative decoding

SGLang, Qwen3-4B, 200 HotpotQA prompts with natural reply lengths, 1 repeat, on an RTX PRO 6000 Blackwell 1g.24gb MIG slice. The pilot checks launches and acceptance length (a property of model and data); goodput comes from the A30 sweeps.

| Method | Extra memory | Accept length | p99 TPOT, 1 req/s | p99 TTFT, 1 req/s | Strict-tier attainment, 1 req/s |
| --- | --- | --- | --- | --- | --- |
| None (bf16) | 0 | 1 | 83.4 ms | 0.93 s | 0.74 |
| N-gram | 0 | 2.97 | 40.1 ms (-52%) | 0.93 s | 0.87 |
| Qwen3-0.6B draft | ~1.2 GB + draft KV | 2.84 | 77.3 ms (-7%) | 1.71 s | 0.61 |
| EAGLE-3 head | a few hundred MB | 2.27 | 67.7 ms (-19%) | 1.51 s | 0.70 |

- RAG replies copy entities and phrases from the retrieved documents, so drafting by lookup in the context is both the most accurate and the cheapest.
- Acceptance length alone does not predict speedup: the 0.6B draft runs a full forward pass per drafted token and prefills the whole prompt, so most of its gain is spent on drafting.
- Speculation lowers TPOT only. The remaining strict-tier misses come from TTFT, which speculation cannot fix.
- Limits: one repeat, two rates (0.5 and 1 req/s), a MIG slice rather than the A30. The EAGLE-3 head is third-party ([WhiFlash/Qwen3-4B-EAGLE3](https://huggingface.co/WhiFlash/Qwen3-4B-EAGLE3), CC BY-NC-SA, research use only); draft settings are 3 steps, top-k 1, 4 draft tokens.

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
| P1 Weight quantization | Quality gate done (all 7,405 questions); serving sweeps on real RAG prompts with natural reply lengths, plus a length-replay run to split AWQ's goodput change into serving speed and verbosity |
| P2 Speculative decoding | Pilot done (n-gram leads); A30 sweeps of acceptance rate and goodput vs. load, with the draft's memory counted |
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

Answer quality (HotpotQA, EM/F1): `configs/quality.yaml`, `bench/eval_quality.py`, `analysis/compare_quality.py`. Speculative decoding: `configs/p2.yaml` (pilot: `configs/p2_pilot.yaml`).

## Measurement rules

- One open-loop client drives both frameworks; requests arrive as a Poisson process, and the sweep variable is request rate, not batch size.
- Each result records KV cache usage, running and queued requests, preemptions or retractions, and the GPU, driver, CUDA and framework versions.
- Latency is reported as p50 and p99, never the mean.
- Each configuration is warmed up and repeated; rows already in the results CSV are skipped, so sweeps resume after a pod restart.
