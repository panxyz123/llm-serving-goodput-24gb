# llm-serving-goodput-24gb

How much latency-bound traffic can a 24 GB GPU serve, and which optimization gets you there? This repo measures quantization, KV cache compression, speculative decoding and prefill/decode disaggregation on SGLang and vLLM, and judges each by one number: **goodput**, the highest request rate at which 99% of requests still meet the latency SLO.

Model: Qwen3-4B. Workloads: RAG (long prompts, short answers) and chat (short prompts, long answers).

## Highlights

- **FP8 weights: 4x goodput on RAG.** 1 to 4 req/s under the relaxed SLO against bf16, and 4x AWQ 4-bit under the strict SLO (2 vs 0.5 req/s), with at most 1.3% answer-F1 loss (95% confidence).
- **Chat: 3x strict goodput from three changes.** FP8 weights, a higher CUDA graph batch limit and an FP8 KV cache lift default bf16 serving from 4 to 12 req/s.
- **One default setting was hiding a latency cliff.** On 24 GB GPUs, SGLang builds CUDA graphs only up to batch 48. Raising the limit cuts median TPOT by 47% at 8 req/s.
- **FP8 KV cache: use it for chat, not for RAG.** On chat, e4m3 doubles the KV pool, adds 1.3x goodput and keeps accuracy on long step-by-step replies (GSM8K), where the same-size e5m2 format scores lower. On RAG it adds no goodput and costs 3.8% answer F1.
- **EAGLE-3 cuts median TPOT by 43% but adds no goodput on RAG.** Faster decoding does not help when prefill is what breaks the SLO.
- **Disaggregate for RAG, replicate for chat.** On 2 GPUs, prefill/decode disaggregation cuts RAG p99 TPOT by 7x or more, while two data-parallel replicas sustain 3x the goodput on chat.
- **KV budget matters more than the framework.** With equal KV pools, SGLang and vLLM reach the same goodput. 52% more KV tokens buys 33% more.

## Which optimization for which workload

| Optimization | RAG (prefill-heavy) | Chat (decode-heavy) | Why |
| --- | --- | --- | --- |
| FP8 weights | **4x** goodput | **1.5x** goodput | Faster matmuls in prefill, half the weight bytes per decode step |
| AWQ 4-bit weights | 3x goodput | not tested | Fewest bytes to read, but prefill still computes in bf16 |
| Higher CUDA graph limit (on top of FP8 weights) | not tested | relaxed unchanged, **strict 1.7x** | Only matters when more than 48 requests decode at once |
| FP8 KV cache (on top of both) | no goodput change, answer F1 -3.8%: **leave off** | **1.3x** goodput, accuracy kept: **turn on** | Only pays when the KV pool fills up |
| EAGLE-3 speculative decoding | no goodput change, median TPOT -43% | not tested | Speeds up decode, slows down prefill |
| PD disaggregation vs data parallel (2 GPUs) | **p99 TPOT 7x lower** | goodput 3x lower | Removes prefill interference, but only one GPU decodes |

Goodput under the relaxed SLO; weight and speculation rows are relative to bf16.

## Metric and setup

| SLO tier | TTFT | TPOT | Reference |
| --- | --- | --- | --- |
| Relaxed | <= 2 s | <= 100 ms | MLPerf Inference server scenario |
| Strict | <= 450 ms | <= 40 ms | MLPerf Inference interactive scenario |

TTFT is the time to the first token; TPOT is the average time per output token after it. A rate counts toward goodput when mean attainment over the repeats is at least 99%.

| Workload | Prompts | Mean prompt / reply tokens |
| --- | --- | --- |
| RAG | HotpotQA questions, each with 2 gold and 8 distractor paragraphs | 1,479 / ~45 |
| Chat | ShareGPT first turns, replies replayed at their recorded length | 145 / 282 |

| Experiment | GPU |
| --- | --- |
| Weights, KV cache, speculation, profiling | RTX PRO 6000 Blackwell Max-Q, 24 GB MIG slice (1g.24gb) |
| Framework and KV budget | A30, 24 GB |
| Disaggregation | 2 x Tesla T4, 16 GB each |

## Results

### Weight quantization

RAG, SGLang, 200 requests per run, 2 repeats per rate:

| Weights | KV pool | Relaxed goodput | Strict goodput | p99 TTFT at 0.5 req/s | Median TPOT at 0.5 / 4 req/s |
| --- | --- | --- | --- | --- | --- |
| bf16 | 62k tokens | 1 req/s | not met | 0.51 s | 22.9 / 211 ms |
| AWQ 4-bit | 98k tokens | 3 req/s | 0.5 req/s | 0.37 s | **8.9** / 60.8 ms |
| FP8 | 86k tokens | **4 req/s** | **2 req/s** | **0.23 s** | 14.1 / **28.0** ms |

- **AWQ wins when the GPU is nearly idle, FP8 wins under load.** With few requests, decode is limited by memory bandwidth and AWQ reads the fewest bytes. Under load, compute takes over: FP8 runs on FP8 tensor cores (127 TFLOPS measured on this slice, against 50 for bf16), while AWQ converts back to bf16 before each matmul.
- **AWQ's longer replies are not the cause.** Forcing AWQ to bf16's reply lengths did not raise its goodput.
- **On RAG, the GPU is the bottleneck, not the scheduler.** At 4 req/s on FP8 the GPU is busy 97.7% of the time, and matrix multiplies take about two thirds of that.

**Answer quality**, on all 7,405 HotpotQA validation questions, as recovery relative to bf16:

| Weights | Answer F1 [95% CI] | Citation F1 [95% CI] | Mean reply tokens |
| --- | --- | --- | --- |
| AWQ 4-bit | 1.031 [1.019, 1.043] | 0.977 [0.971, 0.983] | 57.5 |
| FP8 | 0.995 [0.987, 1.002] | 1.006 [1.001, 1.010] | 45.0 |

bf16 scores 0.555 answer F1 and 0.807 citation F1, with 45.7 tokens per reply. AWQ keeps the answers but loses 2.3% of citation quality and writes 26% longer replies. FP8 keeps the citations; its confidence interval reaches just below a 0.99 recovery bar, so a loss of up to 1.3% cannot be ruled out.

### Tuning chat: CUDA graphs and FP8 KV cache

Chat, SGLang, 2 repeats per rate. Each row adds one change to the row above:

| Configuration | Relaxed goodput | Strict goodput |
| --- | --- | --- |
| bf16, default settings | 8 req/s | 4 req/s |
| + FP8 weights | 12 req/s | 6 req/s |
| + CUDA graph limit raised from 48 | 12 req/s | 10 req/s |
| + e4m3 KV cache | **16 req/s** | **12 req/s** |

**The CUDA graph limit.** A CUDA graph records one decode step so the CPU can launch it in a single call. For GPUs under 35 GB, SGLang 0.5.23 records graphs only up to batch 48; larger batches launch kernel by kernel. FP8 median TPOT doubled between 6 and 8 req/s, just as the number of running requests passed 48. Changing only this limit, to 192:

| FP8 weights, strict SLO | Default limit | Limit 192 |
| --- | --- | --- |
| Median TPOT at 8 req/s | 41.0 to 42.3 ms | **21.4 to 22.9 ms** |
| Attainment at 8 req/s | 12 to 30% | **100%** |
| Median TPOT at 12 req/s | 44.7 to 46.6 ms | **33.8 to 38.1 ms** |

The extra graphs cost 2% of the KV pool at 192 and about 5% at 384.

**Doubling the KV pool with e4m3.** Both variants with FP8 weights and the graph limit at 384, 1,200 requests per run:

| | bf16 KV | e4m3 KV |
| --- | --- | --- |
| KV pool | ~82k tokens | ~165k tokens |
| Median TPOT at 12 req/s | 35.8 to 40.9 ms | **25.0 to 27.0 ms** |
| p99 TTFT at 16 req/s | 10.7 to 16.6 s | **0.14 s** |
| Peak queue at 16 req/s | 146 to 210 | **0** |
| Peak throughput | 3,182 tokens/s | **4,268 tokens/s** |

- **More room means no queue.** At 16 req/s the bf16 KV pool is too small and requests wait. With e4m3 they do not, until about 20 req/s.
- **It also speeds up decoding,** by about a third at 12 req/s, since each step reads half the KV bytes.
- **RAG does not benefit.** Replies are short, so the KV pool never becomes the limit: relaxed goodput is 4 req/s either way. The strict tier reads 2 vs 1 req/s, a difference of 3 requests in 400.

**What it costs in quality.** SGLang's own FP8 KV cache with FP8 weights throughout, scored against the bf16 KV cache on the same questions. ShareGPT has no gold answers, so chat quality uses GSM8K, which has the same shape: short prompts and long replies.

| Shape | Task | KV format | Score kept [95% CI] | Mean reply tokens (bf16 KV) |
| --- | --- | --- | --- | --- |
| Chat | GSM8K accuracy, 8,792 questions | e4m3 | **1.001 [0.997, 1.005]** | 227.8 (231.3) |
| Chat | GSM8K accuracy, 8,792 questions | e5m2 | 0.996 [0.991, 1.000] | 231.1 (231.3) |
| RAG | HotpotQA answer F1, 7,405 questions | e4m3 | 0.962 [0.953, 0.971] | 45.4 (45.0) |
| RAG | HotpotQA answer F1, 7,405 questions | e5m2 | 0.951 [0.940, 0.961] | 38.6 (45.0) |

- **e4m3 against bf16:** twice the KV pool and 1.3x chat goodput, with no measurable accuracy loss on chat (93.6% against 93.4%).
- **e4m3 against e5m2:** both take one byte per value, so e5m2 saves no extra memory, and it scores lower. Compared directly on the same questions, e5m2 keeps 99.5% of e4m3's accuracy on chat (95% CI 99.0% to 99.9%) and 97.8% of its citation F1 on RAG (97.3% to 98.4%). Serving speed with e5m2 was not measured.
- **RAG fails the 99% bar with either format.**
- **So the choice follows the workload:** e4m3 goes on for chat, where it raises goodput, and stays off for RAG, where it would only cost quality.
- GSM8K is math reasoning, so it does not cover the style or multi-turn quality of open-ended chat. It combines the test and train splits; train questions may have been seen in training, so only the comparison is meaningful, not the absolute accuracy.

**Needle tests did not predict the RAG loss.** Needle-in-a-haystack retrieval following [RULER](https://arxiv.org/abs/2404.06654), with the same prompts for every format:

| Model | Task | fp16 | e4m3 | e5m2 | INT4 |
| --- | --- | --- | --- | --- | --- |
| Qwen3-4B, 2K to 16K | Single needle | 100% | 100% | 100% | 18% |
| Qwen3-4B, 2K to 16K | With 3 distractors | 100% | 100% | 100% | 34% |
| Qwen2.5-0.5B, 2K to 32K | Single needle | 97.2% | 96.0% | 89.0% | not tested |
| Qwen2.5-0.5B, 2K to 32K | With 3 distractors | 88.0% | 85.6% | **74.8%** | not tested |

- Qwen3-4B retrieves perfectly with either FP8 format, while the same model loses answer quality on HotpotQA. Copying one number is an easier task than combining facts from several paragraphs.
- The smaller model does separate the formats (paired McNemar test, p < 0.001 on both tasks), in the same order as HotpotQA: e4m3 is the better of the two.
- The needle tests simulate the formats by rounding K and V as they enter the cache (Hugging Face Transformers, T4), so the two tests also differ in how the cache is quantized.

### Speculative decoding

RAG, SGLang, bf16 target model, 2 repeats per rate:

| Method | KV pool | Median TPOT at 0.5 req/s | p99 TTFT at 0.5 req/s | Relaxed goodput |
| --- | --- | --- | --- | --- |
| None | 62k tokens | 22.9 ms | 0.51 s | 1 req/s |
| N-gram | 62k tokens | 17.0 ms | 0.64 s | 1 req/s |
| Qwen3-0.6B draft | 30k tokens | 14.5 ms | 0.92 s | 1 req/s |
| EAGLE-3 | 52k tokens | **13.1 ms** | 0.85 s | 1 req/s |

- **Decode gets faster, the SLO does not get easier.** Both draft-model methods raise TTFT, and no method meets the strict tier at any tested rate.
- **Draft models cost KV room.** The 0.6B draft halves the KV pool, and its median-TPOT gain is gone by 2 req/s.
- **Quality is unchanged.** On 1,000 questions, 86 to 88% of replies match bf16 token for token with n-gram and EAGLE-3, and answer F1 stays within 0.5% of bf16.
- **A benchmark trap worth knowing.** SGLang's n-gram drafter remembers everything it has generated. Reusing prompts across rates let it draft from its own earlier answers and report a 3.6 ms TPOT. The harness now flushes server caches before every measured run.

### Disaggregation vs data parallelism

Two GPUs: one prefill and one decode instance (PD, vLLM with NIXL KV transfer), or two full replicas (DP) with random routing.

| Workload | Metric | DP | PD |
| --- | --- | --- | --- |
| Chat | Relaxed goodput | **1.5 req/s** | 0.5 req/s |
| Chat | Median TPOT at 1 req/s | **57 ms** | 92 to 99 ms |
| RAG | p99 TPOT at 0.25 req/s | 398 to 404 ms | **57 to 58 ms** |
| RAG | p99 TPOT at 0.5 req/s | 515 to 771 ms | **58 to 61 ms** |
| RAG | Saturation throughput | **~1.08 req/s** | ~0.69 req/s |

- **RAG:** in DP, each long prefill stalls the requests decoding on the same GPU. PD removes that interference, at the cost of saturating earlier because one GPU does all the prefill.
- **Chat:** prompts are short, so the prefill GPU sits mostly idle while the other does all the decoding.
- A T4 needs about 2 s to prefill one RAG prompt, so neither setup meets the TTFT limit on RAG; that comparison is on TPOT only.

### Framework and KV budget

A30, synthetic 2,048-token prompts with 256-token outputs, relaxed goodput:

| Framework | 63k-token KV pool | 96k-token KV pool |
| --- | --- | --- |
| SGLang 0.5.23 | 1.5 req/s (default) | not tested |
| vLLM 0.34.0 | 1.5 req/s | 2 req/s (default) |

- vLLM's higher default goodput comes from its larger default KV pool, not from faster execution. Both peak at about 2.4 req/s.
- The two differ in how they behave when full. SGLang reserves KV ahead, which keeps TPOT flat; vLLM admits more requests and preempts when it runs out. Under a tighter SLO (3x unloaded latency), SGLang sustains 1.5 req/s and vLLM 1.

## How it is measured

- **Open-loop load.** Requests arrive as a Poisson process at a fixed rate, whether or not earlier ones have finished, so queueing shows up as it would in production.
- **Clean caches.** Server caches are flushed after warmup and before each measured run. The weight sweep predates this fix; leaving out its warmup prompts gives the same goodput.
- **Raw data kept.** Per-request TTFT and TPOT are stored, so goodput under any other SLO can be recomputed without a GPU.
- **Resumable.** Finished points are skipped, so a sweep continues after the machine is reclaimed.

## Limits

- One 4B model. Goodput is only as fine as the tested rates: "4 req/s" means 4 passed and 6 did not.
- ShareGPT replies were replayed at fixed length and not scored; chat quality is measured on GSM8K instead.
- The FP8 KV cache is SGLang's default, without calibrated scaling factors.
- The Blackwell results are for one MIG slice, not the full card. Results from different GPUs are not compared with each other.
- Points measured while the shared GPU was visibly slowed down (about 2x higher TPOT at low load) were discarded and rerun.
- Chat runs use 200 to 1,200 requests, more at higher rates, so the rows of the chat goodput table come from separate sweeps. The two smaller sets agree at 6 req/s, where they overlap.
- FP8 weights with the raised graph limit pass the strict tier at 10 req/s only narrowly (98.4% and 99.7%); 8 req/s passes at 100%.
- bf16 weights were not rerun with the raised graph limit, so the chat gain of FP8 weights alone holds for default settings.
- The second disaggregation repeat has summary numbers only; its per-request records were lost.
- The EAGLE-3 head is third-party ([WhiFlash/Qwen3-4B-EAGLE3](https://huggingface.co/WhiFlash/Qwen3-4B-EAGLE3)) and licensed for non-commercial use.

## Reproduce

Needs an NVIDIA driver 580 or newer (CUDA 13).

```bash
bash env/setup.sh sglang && source env/activate.sh sglang
python data/prepare_dataset.py --config configs/p1.yaml
python bench/run_sweep.py --config configs/p1.yaml --framework sglang
python analysis/recompute_slo.py --config configs/p1.yaml --exclude-warmup
```

Swap the config to run another experiment:

| Experiment | Config or notebook | Results |
| --- | --- | --- |
| Framework and KV budget | `configs/p0.yaml` | `results/p0/` |
| Weight quantization | `configs/p1.yaml`, `configs/p1_replay.yaml` | `results/p1/`, `results/p1_replay/` |
| Answer quality | `configs/quality.yaml`, `configs/quality_spec.yaml`, `configs/quality_kv.yaml`, `configs/quality_kv_chat.yaml` with `bench/eval_quality.py` | `results/quality/`, `results/quality_chat/` |
| Speculative decoding | `configs/p2.yaml` | `results/p2/` |
| CUDA graph limit | `configs/p3_graph_chat.yaml` | `results/p3_graph/` |
| FP8 KV cache | `configs/p3_kv_chat_graph.yaml`, `configs/p3_kv_rag.yaml` | `results/p3_kv/` |
| Chat at default settings | `configs/p3_kv_chat.yaml`, `configs/p3_kv_chat_high.yaml` | `results/p3_kv/` |
| KV format accuracy | `notebooks/p3_needle_*.ipynb`, then `python analysis/needle_summary.py` | `results/p3_needle/` |
| Disaggregation | `notebooks/p5_pd_sweep_kaggle.ipynb` | `results/p5_pd/` |
| Profiling | `bench/profile_run.py`, `analysis/kernel_breakdown.py` | `results/profile_gpu_only_breakdown.txt` |

## Repository layout

```
analysis/    goodput, SLO recomputation, quality comparison, kernel breakdown
bench/       load generator, server launcher, sweep runner, profiler
configs/     one YAML per experiment
data/        prompt set builder (HotpotQA, ShareGPT, GSM8K, synthetic)
env/         pinned SGLang and vLLM environments
notebooks/   needle tests (Colab) and two-GPU disaggregation (Kaggle)
results/     summary CSVs and per-request records
```

Related: [cuda-llm-inference-primitives-t4](https://github.com/panxyz123/cuda-llm-inference-primitives-t4), hand-written CUDA kernels for LLM inference. The needle tests are my part of a UCSD ECE 226 team project, [kv-cache-attention](https://github.com/jingwenzz/kv-cache-attention).
