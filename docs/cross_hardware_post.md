# One Model, Two GPUs: Comparing LLM Inference Performance on Apple M1 Max and NVIDIA RTX 4090

*I ran the same local language model on an Apple M1 Max and an NVIDIA RTX 4090, measuring 49.46 and 175.41 tokens per second respectively. The NVIDIA system generated tokens faster, but the more interesting questions are how I measured that difference, what the results tell us about LLM inference performance, and what explains the gap between prompt processing and token generation.*

**Repository:** [`https://github.com/Arunes007/local-llm-performance-engineering`](https://github.com/Arunes007/local-llm-performance-engineering) · **Release:** [`v0.1.0`](https://github.com/Arunes007/local-llm-performance-engineering/tree/v0.1.0)

---

## Why run this comparison?

Running an AI language model on your own computer is becoming increasingly practical, but its performance can vary considerably depending on the hardware.

The same model might generate text quickly on one machine and take noticeably longer on another. Understanding these differences is important not just for comparing hardware, but also for optimizing an LLM for a particular platform.

Before tuning inference settings, experimenting with different runtimes or applying hardware-specific optimizations, I need a reliable baseline. Without one, it is difficult to know where performance can be improved or whether an optimization actually makes a difference.

I designed this experiment to establish that baseline using two configurations:

- An Apple MacBook Pro with an M1 Max and 32 GB of unified memory.
- An NVIDIA RTX 4090 with 24 GB of video memory.

Both machines ran the same Qwen2.5-7B-Instruct model, using the same Q4_K_M quantized GGUF files and the same pinned version of `llama.cpp`.

The objective was not simply to find out which GPU was faster. I wanted to measure different aspects of inference performance, understand how the two configurations behaved and compare the results against a simplified theoretical reference.

## What did the benchmark show?

The results were:

| Measurement | Apple M1 Max | NVIDIA RTX 4090 |
|---|---:|---:|
| Decode speed | 49.46 tokens/s | **175.41 tokens/s** |
| Time to first token (TTFT) | 966.81 ms | **68.98 ms** |
| Time per output token (TPOT) | 20.22 ms | **5.70 ms** |
| Aggregate throughput | 36.15 tokens/s | **161.53 tokens/s** |
| Idealized memory-bandwidth estimate | 90.9 tokens/s | 229.1 tokens/s |

The RTX 4090 generated tokens approximately **3.55 times faster** than the M1 Max in this experiment.

But the difference in time to the first response was even more striking. In this benchmark, the M1 Max took approximately 14 times longer to produce its first token.

Aggregate throughput also shows a larger difference than decode speed alone: approximately 4.47 times in this workload.

These results tell different parts of the story. To understand why, it helps to look at how a language model processes a request.

## Prompt processing and token generation are different stages

When you send a prompt to a language model, two broad stages take place.

First, the model processes the input prompt. This is commonly called **prefill**. The model processes the input tokens and prepares the information needed to generate a response.

Next comes **decode**. The model generates the response one token at a time, using the previously generated tokens as context.

Although both stages are part of inference, they place different demands on the hardware.

### 1. Time to first token: How long before the model starts responding?

Time to first token (TTFT) measures the time between sending a request and receiving its first generated token. It includes prompt processing, queueing and first-token emission.

The measured median TTFT was:

- M1 Max: 966.81 ms
- RTX 4090: 68.98 ms

In this experiment, the RTX 4090 produced its first token approximately 14 times sooner.

The server-side timings returned by `llama.cpp` for the first measured request in run 1 provide another useful perspective:

| Server-reported prompt evaluation | M1 Max | RTX 4090 |
|---|---:|---:|
| Time to process 512 prompt tokens | 957.7 ms | 40.4 ms |
| Prompt evaluation rate | 534.6 tokens/s | 12,671.7 tokens/s |

These are server-reported timings for one request, not the five-run median TTFT figures in the results table.

This matters because TTFT includes more than the server's prompt evaluation time. Dividing 512 prompt tokens by the client-observed TTFT would not give a pure prefill speed.

Still, the measurements highlight something important: the difference between these systems is much larger during prompt processing than the decode-speed comparison alone suggests.

Prompt processing handles the input as a larger set of tokens, while decode repeatedly generates one token at a time. The two stages therefore behave differently and can be limited by different parts of the hardware and software stack.

This experiment demonstrates the difference in measured performance. It does not isolate how much is caused by compute capability, memory behavior, runtime implementation or other overheads.

### 2. Decode speed: How quickly does the model generate the response?

Decode speed measures how many output tokens the model generates per second after generation starts.

| Hardware | Decode speed |
|---|---:|
| Apple M1 Max | 49.46 tokens/s |
| NVIDIA RTX 4090 | 175.41 tokens/s |

The RTX 4090 delivered approximately 3.55 times the decode speed of the M1 Max in this experiment.

This is the familiar tokens-per-second figure often used when comparing local language models. It is useful, but it does not describe the entire response experience.

### 3. Time per output token

Time per output token (TPOT) measures the time taken to generate each subsequent token.

- M1 Max: 20.22 ms
- RTX 4090: 5.70 ms

This is the inverse of decode speed: lower time per token means faster token generation.

### 4. Aggregate throughput: What happened over the complete measurement window?

Decode speed excludes prompt processing and the gaps between requests.

Aggregate throughput measures the output tokens generated over the entire measurement window, including the time spent processing prompts and generating responses.

The measured results were:

- M1 Max: 36.15 tokens/s
- RTX 4090: 161.53 tokens/s

Each run contained five sequential measured requests, with 128 output tokens per request. That is 640 output tokens across the measurement window.

Using the median aggregate throughput, the implied duration of a five-request window was:

| Implied window | M1 Max | RTX 4090 |
|---|---:|---:|
| Duration of the five measured requests (640 tokens ÷ throughput) | 17.70 s | 3.96 s |
| Implied average time per measured request (window ÷ 5) | 3.54 s | 0.79 s |

The second row divides that implied five-request window by five. It is not an independently measured single-request latency; the window includes prompt processing, token generation and gaps between sequential requests.

This comparison is useful because it shows why decode speed alone can understate the difference in the overall workload.

## How I kept the comparison consistent

A hardware comparison is only meaningful when the model, input and inference settings are controlled.

I used the same frozen model artifacts on both machines:

- Model: `Qwen/Qwen2.5-7B-Instruct`
- Quantization: Q4_K_M
- Format: split GGUF, two files
- Runtime: `llama.cpp` version 9000
- Commit: `1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e`

The M1 Max used the Metal backend, while the RTX 4090 used the CUDA backend. Both used the same runtime source commit, with all 29 model layers offloaded. The historical M1 Max bundle used the Homebrew Metal build of that commit; `tools/setup_macos.sh` builds the same pinned commit from source. The RTX 4090 used a CUDA build compiled with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`.

The workload consisted of three different prompts, each containing exactly 512 tokens, and a generation length of 128 tokens.

I used the following protocol:

| Setting | Value |
|---|---|
| Distinct prompts | 3 |
| Prompt length | 512 tokens each |
| Generated tokens | 128 per request |
| Warm-up requests | 2 per run |
| Measured requests | 5 per run |
| Repeated runs | 5 per machine |
| Batch size | 1 |
| Concurrency | 1 |
| Context length | 2048 |
| Threads | 6 |
| Sampling | Temperature 0, top_p 1, top_k 40, seed 0 |
| Ignore EOS | Enabled |
| Prompt caching | Disabled |

The five measured requests used the prompts in this order:

**Prompt 1 → Prompt 2 → Prompt 3 → Prompt 1 → Prompt 2**

The two warm-up requests used Prompt 1 and Prompt 2.

This means each run processed five measured requests sequentially, cycling through the three fixed prompts. The same prompt sequence and settings were used on both machines.

Across five runs, each machine processed 25 measured requests and generated 3,200 output tokens.

I also verified the model files against their expected sizes and SHA-256 hashes before each experiment. All three prompts were checked against the runtime tokenizer to confirm their exact token counts.

### An important detail about generated output

Using the same model files, prompts and sampling parameters does not guarantee byte-for-byte identical output across different hardware backends.

The raw request records show different output hashes for the same prompts on the M1 Max and RTX 4090. Within each hardware bundle, repeated runs recorded deterministic output consistency for each prompt.

For this benchmark, I controlled the number of generated tokens and the input workload. I did not treat identical generated text across the two backends as a benchmark result or claim that output quality was identical.

The complete request records are available in the repository.

## How close were the results to a memory-bandwidth estimate?

The next question is whether the measured decode speeds are close to what the hardware's memory bandwidth might suggest.

A language model needs to access its weights while generating each token. At batch size 1, moving those weights between memory and the processor can be an important factor in decode performance.

I used a simplified calculation to estimate how much data needs to be accessed for each generated token.

### Estimating the data movement

The two Q4_K_M GGUF files have a combined size of approximately 4.683 GB.

The tensor profile accounts for the fact that not every tensor is accessed in the same way for every token. For example, the embedding matrix contributes only one row per token, while the output projection and other tensors are counted in full.

The estimated data movement is:

| Component | Estimated data |
|---|---:|
| Model weight traffic per token | 4.371 GB |
| KV-cache traffic at the initial 512-token context | 0.029 GB |
| **Total** | **4.400 GB per token** |

The KV cache stores information from previously processed tokens so the model does not need to recompute everything at every generation step.

This is an approximation of data movement, not a direct measurement of memory traffic. The weight estimate is based on 339 tensors in the frozen GGUF tensor profile: it counts one embedding row per generated token and the output projection and all other tensors once per token. GGUF metadata and alignment padding are excluded, as are runtime buffers and OS overhead. The KV-cache estimate uses the initial 512-token context; the cache grows as generation progresses, so actual KV-cache traffic is slightly higher. The calculation also uses theoretical bandwidth rather than measured sustained bandwidth, so it is a reference point rather than an exact prediction or a bottleneck diagnosis.

### Comparing the two memory systems

The M1 Max uses unified memory shared between the CPU and GPU. The RTX 4090 has dedicated video memory.

Using their theoretical memory-bandwidth figures gives the following estimate:

| Measurement | Apple M1 Max | NVIDIA RTX 4090 |
|---|---:|---:|
| Theoretical memory bandwidth | 400 GB/s | 1,008 GB/s |
| Estimated data per generated token | 4.400 GB | 4.400 GB |
| Idealized decode estimate | 90.9 tokens/s | 229.1 tokens/s |
| Measured decode speed | 49.46 tokens/s | 175.41 tokens/s |
| Measured / idealized estimate | 0.544× | 0.766× |

![M1 Max chart: idealized memory-bandwidth estimate versus measured decode median, with five repeated-run medians](../benchmarks/results/m1max_qwen7b_q4_roofline/chart.png)

*M1 Max: left, idealized estimate (90.9 tokens/s) against measured decode median (49.46 tokens/s); right, the five per-run medians (CV 0.33%).*

![RTX 4090 chart: idealized memory-bandwidth estimate versus measured decode median, with five repeated-run medians](../benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/chart.png)

*RTX 4090: left, idealized estimate (229.1 tokens/s) against measured decode median (175.41 tokens/s); right, the five per-run medians (CV 0.026%).*

The measured RTX 4090 result is closer to the simplified memory-bandwidth estimate than the M1 Max result. This is consistent with differences in their memory subsystems and inference implementations, but the experiment does not isolate the contribution of memory bandwidth, kernel efficiency, scheduling or other runtime overheads. The estimate does not identify which overhead dominates; it only tells us how measured decode compares with a simplified theoretical reference.

The theoretical bandwidth figure used for the RTX 4090 is approximately 2.52 times that of the M1 Max, while its measured decode speed is approximately 3.55 times higher. The measured decode speed ratio is therefore about 1.41 times the bandwidth ratio. That is an interesting observation, but it is not evidence of a separate 1.41× software advantage. The theoretical bandwidth figures are not measurements of sustained memory bandwidth, and this experiment does not isolate the effects of memory architecture, kernels, runtime implementation or other overheads.

These ratios divide measured decode by an idealized estimate; they do not measure bandwidth utilization or memory efficiency. A ratio of 0.766× does not mean the RTX 4090 is using 76.6% of its memory bandwidth, and 0.544× does not mean the M1 Max is using 54.4%. In practice, inference also depends on how efficiently the runtime executes operations, how data is accessed, the performance of individual kernels and other hardware and software overheads.

### Sensitivity to a different bandwidth assumption

The rented RTX 4090 instance reported a memory-bandwidth value of 877.7 GB/s in its platform metadata (`gpu_mem_bw`).

This was not a sustained memory-bandwidth measurement and was not independently verified. The raw platform metadata response was not archived, and no dedicated sustained memory-bandwidth benchmark was run.

Using that figure as an alternative assumption would produce an idealized estimate of approximately 199.5 tokens/s, against which the measured 175.41 tokens/s would be approximately 0.879×.

I include this only as a sensitivity check. The primary comparison continues to use the theoretical 1,008 GB/s figure.

## Were the measurements consistent?

A single run can be affected by background activity or temporary system conditions. I therefore repeated the experiment five times on each machine.

The measured decode rates were:

| Run | M1 Max | RTX 4090 |
|---|---:|---:|
| 1 | 49.73 | 175.41 |
| 2 | 49.46 | 175.43 |
| 3 | 49.38 | 175.42 |
| 4 | 49.39 | 175.36 |
| 5 | 49.69 | 175.32 |
| **Median** | **49.46** | **175.41** |
| Range | 49.38–49.73 | 175.32–175.43 |

The right-hand panel of each chart above plots these five per-run medians.

The coefficient of variation across runs was:

- M1 Max: 0.33%
- RTX 4090: 0.026%

The repeated results were tightly grouped. This indicates that the benchmark produced consistent measurements at the tested operating points.

However, each request generated only 128 tokens. The time between the first and last generated token for a 128-token response was approximately 2.57 seconds per request on the M1 Max and 0.72 seconds on the RTX 4090.

Five short sequential requests per run are useful for measuring a repeatable short-workload result. They are not a sustained-load test and do not establish how a laptop behaves under several minutes of continuous inference.

I also did not record the M1 Max's power mode or whether it was connected to power as part of this benchmark. Those are useful conditions to capture in future experiments.

## What about memory usage?

The memory measurements need to be interpreted carefully because they describe different things on the two systems.

| Measurement | Apple M1 Max 32 GB | NVIDIA RTX 4090 24 GB |
|---|---:|---:|
| Peak `llama-server` process RSS | 5.04 GB | 5.10 GB |
| Device-wide GPU memory (`nvidia-smi`) | Not separately sampled (unified memory) | 5.36 GB VRAM |

On the M1 Max, the 5.04 GB figure is the peak process RSS of `llama-server` in unified memory. On the RTX host, the 5.10 GB figure is the peak host process RSS. Device-wide VRAM was sampled separately using `nvidia-smi` (`memory.used`, at 1 Hz): it was 66 MB in the first sample, before model loading, and peaked at 5.36 GB during the experiment.

The process RSS readings include resident file-backed pages from the memory-mapped GGUF files. The VRAM reading represents device-wide memory usage across all processes, not memory owned exclusively by `llama-server`.

Telemetry also recorded system-wide swap occupancy of about 2.81 GB on the M1 Max and 0.94 GB on the NVIDIA host. Those figures were not attributed specifically to the inference process.

These measurements are not directly comparable. They also do not establish whether the inference process itself swapped. I therefore do not use RSS alone to claim that either system experienced no swapping.

## What this experiment does and does not establish

This experiment provides evidence for two recorded hardware configurations running one particular model and workload.

It does not provide a general ranking of Apple Silicon and NVIDIA GPUs.

There are several limitations:

**Only one machine per platform.** The experiment used one M1 Max MacBook Pro and one rented RTX 4090 instance. Other configurations may behave differently.

**One model and quantization.** The benchmark used Qwen2.5-7B-Instruct with Q4_K_M GGUF. Different models, sizes and quantization formats can change the results.

**One prompt length and generation length.** The workload used 512-token prompts and 128 generated tokens. Longer prompts, longer responses and different context lengths may change the performance profile.

**Different hardware backends.** Both systems used the same `llama.cpp` commit, but one used Metal and the other CUDA. The experiment does not isolate the effect of the runtime backend from the hardware.

**No sustained memory-bandwidth measurement.** The estimates use theoretical bandwidth specifications rather than measured sustained bandwidth.

**Limited sustained-load evidence.** The short generation sequences do not establish performance under long-running inference or thermal throttling.

**Memory measurements have different scopes.** Process RSS and device-wide VRAM are not interchangeable, and the available telemetry cannot establish process-specific swapping.

**Shared data-center GPU.** The RTX 4090 was rented in an on-demand environment rather than tested in a dedicated laboratory. The instance did not expose GPU thermal telemetry, and no controlled power or clock measurements were recorded on either system.

These limitations do not invalidate the measured results. They define the conditions under which those results should be interpreted.

## What comes next?

Benchmarking is the first step towards optimizing an LLM for a particular hardware platform. A reproducible baseline makes it possible to identify performance differences, investigate possible bottlenecks and measure whether an optimization actually helps.

This experiment establishes that baseline for two specific configurations. The next step is to understand more deeply why prompt processing and token generation behave so differently across them.

I would extend the experiment in a few directions:

**Vary prompt length.** Repeat the comparison with 512-token, 2K-token and 8K-token prompts while keeping the generation length controlled. This would help show how prompt processing and TTFT change as the input grows.

**Measure sustained memory bandwidth.** Run separate memory-bandwidth tests on both platforms. This would provide a better reference than theoretical specifications alone.

**Compare inference runtimes.** Test MLX on Apple Silicon alongside `llama.cpp`, documenting any differences in model conversion and quantization so that runtime comparisons remain interpretable.

**Test sustained inference.** Run longer generation workloads and record power state, thermal behavior and clock information, particularly on the Mac.

These experiments would help move from measuring a baseline to understanding which optimizations are useful for each hardware platform.

The repository includes a [hardware matrix](https://github.com/Arunes007/local-llm-performance-engineering/blob/v0.1.0/docs/hardware_matrix.md) that distinguishes tested configurations from untested ones. I will only add new measurements when the hardware, environment, model, workload and results are properly documented.

Questions about the methodology, calculations or benchmark results are welcome through the [repository issue tracker](https://github.com/Arunes007/local-llm-performance-engineering/issues).

Independent reproductions on other Apple Silicon Macs or NVIDIA GPUs are also welcome. Results that are different, lower or noisier are as useful as matching ones, and methodology critiques are welcome too. You can reply on pinned issue [#1](https://github.com/Arunes007/local-llm-performance-engineering/issues/1) with your hardware details. Please do not attach model weights, API keys, credentials or private data.

## Reproducing the experiment

The [GitHub repository](https://github.com/Arunes007/local-llm-performance-engineering) contains the benchmark harness, pinned model details, configurations, prompt set, raw request logs, telemetry, server logs, environment records, result summaries and charts.

The reference experiment bundles are available here:

- [Apple M1 Max benchmark results](https://github.com/Arunes007/local-llm-performance-engineering/tree/v0.1.0/benchmarks/results/m1max_qwen7b_q4_roofline)
- [NVIDIA RTX 4090 benchmark results](https://github.com/Arunes007/local-llm-performance-engineering/tree/v0.1.0/benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline)
- [Model lock](https://github.com/Arunes007/local-llm-performance-engineering/blob/v0.1.0/model_lock.yaml), [model manifest](https://github.com/Arunes007/local-llm-performance-engineering/blob/v0.1.0/model_manifest.json) and [GGUF tensor profile](https://github.com/Arunes007/local-llm-performance-engineering/blob/v0.1.0/gguf_tensor_profile.json)
- [NVIDIA reproduction runbook](https://github.com/Arunes007/local-llm-performance-engineering/blob/v0.1.0/docs/nvidia_reproduction_runbook.md)

The repository contains 69 automated tests that run without a GPU. The tests require the pinned tokenizer files under `models/tokenizer/` or `$LLM_PERF_MODEL_DIR/tokenizer/`. The basic validation commands are:

```bash
python3 -m unittest discover -s tests -t .
python3 tools/derive_gguf_tensor_profile.py --check
```

One important reproduction detail: in release v0.1.0, the benchmark runner writes to the experiment's configured results directory, which already contains the committed reference results. When that directory contains run data, the runner refuses to replace it unless `--overwrite` is supplied; `--overwrite` then deletes the existing experiment directory.

Do not run a command with `--overwrite` against the only copy of the reference results. Preserve the original bundle, for example by using a separate clone or worktree, before running the benchmark. A separate output-directory option would make this workflow safer and is a worthwhile improvement to the harness.

The repository code is licensed under [Apache-2.0](https://github.com/Arunes007/local-llm-performance-engineering/blob/v0.1.0/LICENSE). Model weights are not redistributed; their upstream license applies.

---

## Final takeaway

The RTX 4090 generated tokens 3.55 times faster than the M1 Max in this particular workload. But the difference in time to the first token was approximately 14 times, showing that prompt processing and token generation deserve separate attention when evaluating inference performance.

The most important lesson from this experiment is that a performance number is useful only when its measurement method and limitations are understood.

A trustworthy baseline is not the final step. It is the starting point for explaining performance differences and making informed optimizations for the hardware on which an LLM will actually run.
