# llm-serving-goodput-24gb

SLO-aware LLM serving study on a single 24 GB GPU: how to split memory across model weights, draft model, KV cache and batch to maximize goodput, with SGLang and vLLM.

> Status: P0 (baseline) done. P1 (weight quantization): quality gate done on all 7,405 HotpotQA validation questions; serving sweeps done on an RTX PRO 6000 Blackwell slice, A30 next. P2 (speculative decoding): pilot done; n-gram to rerun with cache isolation, then full sweeps. P5 (prefill/decode disaggregation, 2 x T4): done.

## Highlights

Qwen3-4B on one 24 GB GPU. P0: NVIDIA A30, synthetic 2,048-token prompts, 256-token outputs. P1 and P2: HotpotQA RAG prompts, natural reply lengths, RTX PRO 6000 Blackwell 24 GB MIG slice.

- **FP8 quadruples goodput and makes the strict SLO reachable.** On a Blackwell 24 GB slice, FP8 weights lift relaxed-tier goodput from 1 to 4 req/s and strict-tier goodput from 0 to 2 req/s. FP8 tensor cores halve prefill time (p99 TTFT 0.51 s to 0.23 s at 0.5 req/s), which is what the strict tier needs.
- **Whether to disaggregate depends on the workload shape.** On 2 GPUs, prefill/decode disaggregation (1P1D, NIXL KV transfer) cuts p99 TPOT 7x or more on prefill-heavy RAG traffic, while two data-parallel replicas sustain 3x the goodput on decode-heavy chat (1.5 vs 0.5 req/s). Two repeats.
- **KV budget, not the framework, sets goodput.** At the same KV budget (63k tokens), SGLang and vLLM reach the same goodput, 1.5 req/s. vLLM's higher default goodput comes from its 52% larger default KV pool.
- **+52% KV tokens gives at least +33% goodput.** Raising vLLM's KV pool from 63k to 96k tokens lifts goodput from 1.5 to at least 2 req/s.
- **The best framework depends on the SLO.** At the same 63k-token budget, under an SLO of 3x unloaded latency (TTFT <= ~0.73 s, TPOT <= 43 ms), SGLang sustains 1.5 req/s and vLLM 1 req/s: SGLang's reservation keeps TPOT flat, vLLM's optimistic admission raises it. Recomputed from per-request records, no rerun.
- **4-bit weights keep the answers but not the citations.** On all 7,405 HotpotQA RAG questions, AWQ recovers 103% of bf16's answer F1 (95% CI 1.019 to 1.043) but only 97.7% of its citation F1 (CI 0.971 to 0.983), and writes 26% longer replies.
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

## P1 results: serving on a Blackwell slice

SGLang, 200 HotpotQA prompts (mean 1,479 tokens), natural reply lengths, 2 repeats per rate, RTX PRO 6000 Blackwell 1g.24gb MIG slice. A rate counts toward goodput if mean attainment over the repeats is at least 99%. Requests that reused a warmup prompt are excluded (`recompute_slo.py --exclude-warmup`); the goodput values do not change.

| Variant | Weights read per decode step | Relaxed goodput | Strict goodput | p99 TTFT, 0.5 req/s | p99 TPOT, 0.5 req/s |
| --- | --- | --- | --- | --- | --- |
| bf16 | ~8 GB | 1 req/s | 0 | 0.51 s | 41 to 59 ms |
| AWQ 4-bit | ~2 GB | 3 req/s | 0.5 req/s | 0.37 s | 18 to 23 ms |
| FP8 | ~4 GB | 4 req/s | 2 req/s | 0.22 to 0.24 s | 22 to 25 ms |

- **Decode follows bytes read.** Both quantized variants cut TPOT by about 2.5x: decode is bandwidth bound, and the slice's bandwidth is a fraction of the full GPU's.
- **Prefill follows tensor-core precision.** Only FP8 halves TTFT: its matmuls run on FP8 tensor cores at twice the bf16 rate, while AWQ dequantizes to bf16 before each matmul. The strict tier is TTFT bound (P0), so FP8 reaches it at 2 req/s and AWQ only at 0.5.
- **AWQ reads half of FP8's bytes but decodes no faster.** Two candidate causes: per-step dequantization, and 25% longer replies that keep more requests decoding at once. The length-replay run (`configs/p1_replay.yaml`) separates the second.
- Quality trade-off (P1 quality gate above): FP8 keeps citations and loses at most 1.3% answer F1 at 95% confidence, but is inconclusive against the 0.99 bar; AWQ passes on answers and loses 2.3% citation F1.
- Limits: one MIG slice, not the full GPU; AWQ's 3 req/s and FP8's strict-tier 2 req/s pass with one repeat at 98.9 to 99.0%, so they sit at the edge of the 0.5 req/s grid. On A30 (no FP8 tensor cores), FP8 is expected to save memory only, which may reverse the FP8 vs AWQ ranking; the A30 sweep tests this.

## P2 pilot: speculative decoding

SGLang, Qwen3-4B, 200 HotpotQA prompts with natural reply lengths, 1 repeat, on an RTX PRO 6000 Blackwell 1g.24gb MIG slice. The pilot checks launches and acceptance length (a property of model and data); goodput comes from the A30 sweeps.

| Method | Extra memory | Accept length | p50 TPOT | p99 TPOT | p99 TTFT |
| --- | --- | --- | --- | --- | --- |
| None (bf16) | 0 | 1 | 22.6 ms | 63.8 ms | 0.62 s |
| N-gram | 0 | rerun | 16.6 ms (1.36x) | 41.1 ms | 0.63 s |
| Qwen3-0.6B draft | ~1.2 GB + draft KV | 2.84 | 14.4 ms (1.57x) | 55.0 ms | 1.00 s |
| EAGLE-3 head | a few hundred MB | 2.27 | 13.2 ms (1.71x) | 44.2 ms | 0.91 s |

At 0.5 req/s. The 1 req/s n-gram run is excluded: SGLang's n-gram drafter keeps a corpus of every token generated since server start, and the sweep reused the same prompts across rates on one server, so the 1 req/s run drafted from its own earlier replies (median TPOT 3.6 ms, impossible for honest drafting). `run_sweep.py` now flushes caches, including that corpus, before every measured run; n-gram is to be rerun.

- Acceptance length alone does not predict speedup: EAGLE-3 accepts the fewest tokens per step but gives the largest median speedup, while the 0.6B draft runs a full forward pass per drafted token and prefills the whole prompt, which also raises TTFT.
- N-gram trims the tail (lowest p99 TPOT) more than the median; whether it holds at higher load needs the rerun.
- **Same answers, not the same bytes.** On the 1,000-question quality set, greedy speculation changes 12 to 14% of replies at the token level, while a bf16 rerun reproduces 100%: verification runs different kernel shapes, so near-tied tokens can flip. Answer quality does not move:

  | Method | Replies identical to bf16 | Answer-F1 recovery [95% CI] | Citation-F1 recovery [95% CI] | Mean reply tokens |
  | --- | --- | --- | --- | --- |
  | bf16 rerun | 100% | 1.000 | 1.000 | 46.0 |
  | N-gram | 87.6% | 0.998 [0.993, 1.002] | 1.003 [0.999, 1.007] | 46.3 |
  | EAGLE-3 | 86.4% | 1.005 [0.996, 1.014] | 0.997 [0.992, 1.002] | 46.0 |

  Reply length is unchanged, so the TPOT gains are serving speed, not shorter replies. Reproduce with `configs/quality_spec.yaml` and `analysis/spec_identity.py`.
- Speculation lowers TPOT only. The remaining strict-tier misses come from TTFT, which speculation cannot fix.
- Limits: one repeat, two rates (0.5 and 1 req/s), a MIG slice rather than the A30. The EAGLE-3 head is third-party ([WhiFlash/Qwen3-4B-EAGLE3](https://huggingface.co/WhiFlash/Qwen3-4B-EAGLE3), CC BY-NC-SA, research use only); draft settings are 3 steps, top-k 1, 4 draft tokens.

## P5 results: prefill/decode disaggregation (2 x T4)

At a fixed GPU count, is it better to split prefill and decode across the two GPUs (PD, 1 prefill + 1 decode instance) or to run two full replicas (data parallel, DP)? Production fixes GPU type and count, so this is the decision that matters; no memory capping is applied.

Setup: Kaggle, 2 x Tesla T4 (16 GB, PCIe, P2P available), Qwen3-4B in fp16 (T4 has no bf16), vLLM 0.35.0 with NixlConnector (`kv_producer` on GPU 0, `kv_consumer` on GPU 1) behind vLLM's toy proxy; DP routes each request to a random GPU. Prefix caching stays on and is reset before each measured run. 100 requests per point, Poisson arrivals, rates are totals over both GPUs, two repeats (different seeds) at the points that decide the conclusions.

Two workload shapes:
- **RAG (prefill-heavy):** HotpotQA prompts from P1 (mean ~1.5k tokens), natural reply length (~43 tokens).
- **Chat (decode-heavy):** ShareGPT first turns, replies replayed at their recorded length (vLLM's ShareGPT benchmark convention: prompt < 1,024 and prompt + reply < 2,048 tokens).

| Chat, relaxed tier (TTFT <= 2 s, TPOT <= 100 ms) | DP | PD |
| --- | --- | --- |
| Goodput (mean attainment of 2 repeats >= 99%) | **1.5 req/s** | 0.5 req/s |
| p50 TPOT at 1 req/s | 57 ms | 92 to 99 ms |

| RAG, p99 TPOT (rep 0 / rep 1) | DP | PD |
| --- | --- | --- |
| 0.25 req/s | 404 / 398 ms | **57 / 58 ms** |
| 0.5 req/s | 771 / 515 ms | **61 / 58 ms** |
| Saturation throughput (rep 0) | ~1.08 req/s | ~0.69 req/s |

- **Chat: DP wins.** Chat prompts are short, so the PD prefill GPU idles while all decoding sits on one GPU; DP decodes on both.
- **RAG: PD removes prefill interference.** In DP, every ~1.5k-token prefill stalls the requests decoding on that GPU, so p99 TPOT reaches 0.4 to 0.8 s even at low load; PD keeps it near 60 ms at every rate. The cost is capacity: one GPU does all prefill, so PD saturates earlier and is more sensitive to bursts (rep 1 p50 TTFT at 0.5 req/s: 5.7 s vs 2.0 s for DP).
- **Same shape dependence as the single-GPU levers:** a decode-side lever only pays when decode is the bottleneck. KV transfer itself is small: in the feasibility check (Qwen3-1.7B), NIXL moved ~150 MB of prompt KV in 22 ms (about 7 GB/s), and PD added ~88 ms to unloaded TTFT including the proxy hop.
- Limits: T4 is not the main-line GPU, so only PD vs DP is compared, not absolute numbers. A T4 needs ~2 s to prefill a 1.5k-token prompt for Qwen3-4B, so the RAG workload cannot meet the 2 s TTFT tier at any rate for either config; the RAG comparison is on TPOT and on attainment under a looser SLO (TTFT <= 10 s, TPOT <= 200 ms: PD 100% vs DP 91% at 0.25 req/s, rep 0). Goodput resolution is the rate grid, so the chat ratio lies between 1.5x and 4x. Rep 1 numbers come from the run log (raw records lost); rep 0 has per-request records. Not covered: other PD ratios (xPyD) and mixed workloads.
- Data: `results/p5_pd/` (feasibility run, `sweep_20261219/`, `sweep_20261219_rep1/`); notebooks in `notebooks/p5_*`.

## Hardware

| Role | GPU |
| --- | --- |
| Main experiments | NVIDIA A30, 24 GB (Ampere), UCSD DSMLP |
| Contrast (FP8 tensor cores) | RTX PRO 6000 Blackwell, 1g.24gb MIG slice, UCSD DSMLP |
| Contrast (planned) | L4, 24 GB (Ada, FP8) |
| Reference (planned) | A100 |
| PD disaggregation (P5) | 2 x Tesla T4, 16 GB, Kaggle |

24 GB is the cost-optimized inference tier cloud providers offer for small and medium models (L4 on AWS G6 and GCP G2, A10G on AWS G5). The pinned framework releases ship CUDA 13 builds, which need driver >= 580; `env/setup.sh` stops early on older drivers.

## Plan

| Phase | Content |
| --- | --- |
| P0 Baseline | Done: request-rate sweep, TTFT/TPOT/goodput, KV pool and admission policy |
| P1 Weight quantization | Quality gate done (all 7,405 questions); Blackwell serving sweep done, A30 next; serving sweeps on real RAG prompts with natural reply lengths, plus a length-replay run to split AWQ's goodput change into serving speed and verbosity |
| P2 Speculative decoding | Pilot done (EAGLE-3 leads on median TPOT; n-gram to rerun); sweeps of acceptance rate and goodput vs. load, with the draft's memory counted |
| P3 Budget allocation | Combine with KV cache compression; goodput Pareto frontier over weights, draft model, KV cache and batch |
| P4 Write-up | Per-optimization breakdown |
| P5 PD disaggregation | Done on 2 x T4: PD vs data parallel on RAG and chat shapes |

Custom kernels are added only where profiling shows a kernel bottleneck; the kernels themselves live in [cuda-llm-inference-primitives-t4](https://github.com/panxyz123/cuda-llm-inference-primitives-t4). Possible extensions: other PD ratios (xPyD) and mixed workloads, KV cache offload to host memory, TPU comparison.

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
