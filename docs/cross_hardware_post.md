# One Model, Two GPUs: Comparing LLM Inference Performance on Apple M1 Max and NVIDIA RTX 4090

*We ran the same local language model on an Apple M1 Max and an NVIDIA RTX 4090, measuring 49.46 and 175.41 tokens per second respectively. The NVIDIA system generated tokens faster, but the more interesting questions are how we measured that difference, what the results tell us about LLM inference performance, and how broadly these findings apply beyond the two configurations we tested.*

**Repository:** [`https://github.com/Arunes007/local-llm-performance-engineering`](https://github.com/Arunes007/local-llm-performance-engineering) · **Release:** [`v0.1.0`](https://github.com/Arunes007/local-llm-performance-engineering/tree/v0.1.0)

## Why run this comparison?

Running an AI language model on your own computer is becoming increasingly practical, but performance can vary considerably depending on the hardware. The same model might generate text quickly on one machine and take noticeably longer on another.

Understanding these differences is important not just for comparing hardware, but also for optimizing an LLM for a particular platform. Before tuning inference settings, experimenting with different runtimes or applying hardware-specific optimizations, we need a reliable baseline to understand how the model performs and measure whether those changes actually help.

I wanted to explore this through a controlled experiment comparing:

- An Apple MacBook Pro with an M1 Max and 32 GB of unified memory.
- An NVIDIA RTX 4090 with 24 GB of video memory.

Both machines ran the same Qwen2.5-7B-Instruct model, using the same Q4_K_M quantized model files and the same pinned version of `llama.cpp`.

The objective was not simply to find out which GPU was faster. It was to measure different aspects of inference performance, understand how the two configurations behaved and compare the results against a simple theoretical reference.

**This experiment establishes a reproducible performance baseline. That baseline is the starting point for evaluating hardware-specific optimizations and understanding how much improvement different techniques actually deliver.**

## The results

| Measurement | Apple M1 Max | NVIDIA RTX 4090 |
|---|---:|---:|
| Decode speed (tokens generated per second) | **49.46** | **175.41** |
| Time to first token | 966.81 ms | 68.98 ms |
| Time per output token | 20.22 ms | 5.70 ms |
| Aggregate throughput | 36.15 tokens/s | 161.53 tokens/s |
| Idealized memory-bandwidth estimate | 90.9 tokens/s | 229.1 tokens/s |

The RTX 4090 generated tokens approximately **3.55 times faster** than the M1 Max in this experiment.

That is a substantial difference. However, token generation speed is only one part of the experience. Let's look at what these measurements actually mean.

## Understanding the measurements

When you send a prompt to a language model, two broad stages take place.

First, the model processes your prompt and prepares to generate a response. Then it starts generating the response, one token at a time. A token is a small piece of text; it can be a complete word, part of a word or a punctuation mark.

These stages matter because a model can be fast at generating text but slow to produce its first response. We therefore measured four things.

**1. Decode speed: How quickly does the model generate text?**

This is the number of tokens generated per second once the model has started responding.

The M1 Max produced 49.46 tokens/s, while the RTX 4090 produced 175.41 tokens/s. This is where the 3.55× difference comes from.

**2. Time to first token (TTFT): How long until the model starts responding?**

TTFT measures the time between sending a request and receiving the first content token. It includes queueing and processing the input prompt.

In this experiment:

- M1 Max: 966.81 ms
- RTX 4090: 68.98 ms

The RTX 4090 started producing a response considerably sooner in this particular setup.

**3. Time per output token (TPOT): How long does each generated token take?**

Once generation begins, TPOT tells us the average time between subsequent generated tokens.

- M1 Max: 20.22 ms
- RTX 4090: 5.70 ms

Lower is better. The RTX 4090 took substantially less time per generated token.

**4. Aggregate throughput: How many output tokens did the system deliver over the complete measurement period?**

Decode speed excludes prompt processing and the gaps between requests. Aggregate throughput includes the complete measurement window.

That is why the throughput figures are lower than the decode figures:

- M1 Max: 36.15 tokens/s
- RTX 4090: 161.53 tokens/s

These measurements answer different questions. Reporting only tokens per second would leave out important parts of the inference experience.

## How did we make the comparison fair?

Comparing two machines is not particularly useful when they run different models, different prompts or different inference settings. For example, comparing a small, heavily quantized model on one GPU with a larger model on another would tell us very little about the hardware difference.

The main controls are summarised below. Exact identifiers are included for readers who want to inspect or repeat the setup.

| Item | What both configurations used |
|---|---|
| Model | `Qwen/Qwen2.5-7B-Instruct` at revision `a09a35458c702b33eeacc393d103063234e8bc28` |
| Quantized GGUF | `Qwen/Qwen2.5-7B-Instruct-GGUF` at revision `bb5d59e06d9551d752d08b292a50eb208b07ab1f`, Q4_K_M, two split files |
| Runtime | `llama.cpp` commit `1a03cf47f67be591699d1f0f7ca28e1ed6eb8c7e` (`version 9000`) |
| Prompts | Three fixed prompts, each verified at exactly 512 tokens through the runtime `/tokenize` endpoint |
| Workload | 128 generated tokens, batch 1, concurrency 1, context length 2048 |
| Sampling | temperature 0, top_p 1, top_k 40, seed 0, `ignore_eos: true`, `cache_prompt: false` |
| Protocol | Five runs per machine; each run has 2 warm-up requests followed by 5 measured requests, with 6 threads |

Model files were checked against their expected sizes and SHA-256 hashes in `model_lock.yaml` and `model_manifest.json` before each run. Outputs were also identical for each prompt across all runs.

The runtime used the Metal backend on the M1 Max and the CUDA backend on the RTX 4090. Those are different hardware-specific implementations, but both report `llama.cpp` version 9000 at the same pinned commit. The historical M1 Max bundle used the Homebrew Metal build; `tools/setup_macos.sh` builds the same pinned commit from source. The RTX 4090 used a CUDA build compiled with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89`.

The model itself was kept identical. This matters because we wanted to compare the two tested inference configurations without introducing a difference in the model artifact.

## How close were the results to a memory-bandwidth estimate?

This is where the experiment becomes more interesting.

A language model needs to access its weights repeatedly while generating text. Those weights are stored in memory, so the speed at which data moves between memory and the GPU can have a significant influence at batch size 1.

A simple way to think about it is: **how much model data needs to be accessed for each generated token, and how quickly can the hardware move that data?** Combining those two quantities gives a rough theoretical reference for decode speed.

This is not a prediction of exact speed and not a measurement of hardware bandwidth utilization. It is a deliberately simple reference point under explicit assumptions.

### Step 1: Estimate the data needed for one token

The two Q4_K_M GGUF files total 4,683,073,632 bytes (about 4.683 GB) on disk. Not every byte in those files is read for every generated token.

Using the model's tensor information, the estimate is:

- Model weight data accessed per generated token: **4,370,560,992 bytes** (about 4.371 GB).
- KV cache at the initial 512-token context: **29,360,128 bytes** (about 29.36 MB).

The KV cache is memory used to retain information from previously processed tokens, so the model does not have to recompute the whole prompt at every generation step. In this calculation it is only about **0.67%** of the total.

Combining the two gives:

**4.371 GB of weight data + 0.029 GB of KV-cache data = about 4.400 GB per generated token.**

### Step 2: Compare with the hardware's memory bandwidth

The M1 Max uses unified memory shared by the CPU and GPU. The RTX 4090 has dedicated video memory (VRAM). The theoretical bandwidth figures used in the experiment configuration are 400 GB/s for the M1 Max and 1,008 GB/s for the RTX 4090.

| Measurement | Apple M1 Max | NVIDIA RTX 4090 |
|---|---:|---:|
| Theoretical memory bandwidth | 400 GB/s | 1,008 GB/s |
| Estimated data per generated token | 4.400 GB | 4.400 GB |
| Idealized decode estimate | 90.9 tokens/s | 229.1 tokens/s |
| Measured decode median | 49.46 tokens/s | 175.41 tokens/s |
| Measured / idealized estimate | 0.544× | 0.766× |

![M1 Max chart: idealized memory-bandwidth estimate versus measured decode median, with five repeated-run medians](../benchmarks/results/m1max_qwen7b_q4_roofline/chart.png)

*M1 Max: left, idealized estimate (90.9 tokens/s) against measured decode median (49.46 tokens/s); right, the five per-run medians (CV 0.33%).*

![RTX 4090 chart: idealized memory-bandwidth estimate versus measured decode median, with five repeated-run medians](../benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline/chart.png)

*RTX 4090: left, idealized estimate (229.1 tokens/s) against measured decode median (175.41 tokens/s); right, the five per-run medians (CV 0.026%).*

The measured RTX 4090 result is closer to its simple memory-bandwidth estimate than the M1 Max result. This is consistent with differences in their memory subsystems and inference implementations, but the experiment does not isolate the contribution of memory bandwidth, kernel efficiency, scheduling or other runtime overheads. The estimate does not identify which overhead dominates; it only tells us how measured decode compares with a simplified theoretical reference.

These ratios divide measured decode by an idealized estimate; they do not measure bandwidth utilization or memory efficiency. A ratio of 0.766× does not mean the RTX 4090 is using 76.6% of its memory bandwidth, and 0.544× does not mean the M1 Max is using 54.4%. Real-world inference also depends on how efficiently the runtime executes operations, how data is accessed, the performance of individual kernels and other hardware and software overheads.

### A note on the estimate

The 4.400 GB figure is an approximation, not a direct measurement of memory traffic. The weight estimate is based on 339 tensors in the GGUF tensor profile: it counts one embedding row per generated token, plus the full output projection and all other tensors once per token; GGUF metadata and alignment padding are excluded. The checked-in deterministic profile is derived read-only from the frozen GGUF headers and validated by the estimator.

The KV-cache estimate uses the initial 512-token context. As generation progresses towards 640 tokens, the cache grows, so actual KV-cache traffic is slightly higher than this initial estimate. The calculation uses theoretical bandwidth rather than bandwidth measured by a dedicated memory benchmark. Its purpose is to provide a reference point, not to identify the exact bottleneck in either system.

### An additional NVIDIA bandwidth sensitivity check

The rented RTX 4090 instance reported a memory-bandwidth value of **877.7 GB/s** in its platform metadata (`gpu_mem_bw`). This figure was not independently verified and is not a measured sustained bandwidth result; a raw API response was not archived. We did not run a separate memory-bandwidth benchmark to establish it.

Using 877.7 GB/s instead of the theoretical 1,008 GB/s would produce an idealized estimate of approximately 199.5 tokens/s, putting the measured median at about **0.879×** of that estimate. This is included only to show how the comparison changes when the assumed bandwidth changes. It is not part of the primary result and is not used in the experiment's validation assertions.

## Were the results consistent across repeated runs?

A single benchmark run can be affected by background processes, system activity and other temporary conditions. To reduce the chance of drawing conclusions from an unusual run, we repeated the experiment five times on each machine.

The results were:

| Run | M1 Max (tokens/s) | RTX 4090 (tokens/s) |
|---|---:|---:|
| 1 | 49.73 | 175.41 |
| 2 | 49.46 | 175.43 |
| 3 | 49.38 | 175.42 |
| 4 | 49.39 | 175.36 |
| 5 | 49.69 | 175.32 |
| **Median** | **49.46** | **175.41** |

The right-hand panel of each chart above plots these five per-run medians.

The results were tightly grouped on both machines. The coefficient of variation (CV), which expresses the standard deviation relative to the mean, was:

- M1 Max: 0.33%.
- RTX 4090: 0.026%.

This suggests that the benchmark produced consistent measurements under the conditions we tested. It does not mean that these speeds will remain the same under different workloads, temperatures, clock settings or system conditions.

## What about memory usage?

We also recorded memory usage during the experiments.

| Measurement | Apple M1 Max 32 GB | NVIDIA RTX 4090 24 GB |
|---|---:|---:|
| Peak `llama-server` process RSS | 5.04 GB | 5.10 GB |
| Device-wide GPU memory (`nvidia-smi`) | Not separately sampled (unified memory) | 5.36 GB VRAM |

These numbers should not be interpreted as a direct memory comparison.

On the M1 Max, the 5.04 GB figure is the peak process RSS of `llama-server` in unified memory. On the RTX 4090, the 5.10 GB figure is its peak host process RSS, while device-wide VRAM usage was sampled using `nvidia-smi` (`memory.used`, sampled at 1 Hz; first sample 66 MB) and peaked at 5.36 GB.

The RTX 4090's host-process and device-wide figures have different measurement scopes; they should not be added together or compared directly with the M1 Max process RSS. Device VRAM is measured across all processes on the host. Both readings are consistent with the 4.68 GB model plus KV cache and runtime buffers remaining resident without swapping during the measured requests.

## What this experiment does not prove

The results are useful, but their scope is limited. This is a comparison of **two specific machines running one particular workload**, not a general ranking of Apple Silicon and NVIDIA hardware.

There are several limitations worth keeping in mind:

- **Only one machine per platform.** We tested one M1 Max MacBook Pro and one rented RTX 4090 instance. Results could differ on other M-series Macs, desktop GPUs or data-center GPUs.
- **Only one model configuration.** The experiment used Qwen2.5-7B-Instruct with Q4_K_M quantization. Larger models, different quantizations and other architectures may produce different results.
- **Only one workload.** We used batch size 1, three 512-token prompts, 128 generated tokens and concurrency 1. Changing prompt length, context length or concurrency can change performance.
- **Different hardware backends.** The same `llama.cpp` commit was used, but the M1 Max ran Metal and the RTX 4090 ran CUDA. Their hardware-specific implementations are not identical.
- **No controlled thermal or power measurements.** The rented GPU instance did not expose the GPU thermal and power telemetry needed for a complete comparison. We also did not record controlled clock or power measurements on either system.
- **The NVIDIA machine was rented.** It was an on-demand instance in a shared data-center environment, not a dedicated laboratory machine.
- **The memory-bandwidth estimate is simplified.** It uses theoretical bandwidth and estimated data movement, not directly measured memory traffic or sustained bandwidth. It cannot tell us which runtime or hardware overhead is responsible for the difference between the measured result and the estimate.

### Hardware and environment details

For completeness, the two environments were:

| | Apple M1 Max | NVIDIA RTX 4090 |
|---|---|---|
| System | MacBookPro18,2 with 32 GB unified memory, macOS 27.2.1 | Rented Linux instance; AMD Ryzen 9 5900XT 16-core host CPU (32 vCPUs), 64 GB system RAM, Ubuntu 24.04.5 |
| GPU memory | Unified memory | 24 GB VRAM |
| Runtime backend | Metal; all 29 model layers offloaded | CUDA (`sm_89`); all 29 model layers offloaded |
| Driver and compiler | Homebrew Metal build of `llama.cpp` version 9000 (`1a03cf47f`) | NVIDIA driver 595.99.02; compiled with `nvcc` from CUDA toolkit 12.8.93 |

The NVIDIA runtime ran in a container based on `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04`. The historical run recorded the image tag but did not capture the registry digest; future runs record the resolved image digest and fail fast without one.

The `nvidia-smi` output reported CUDA 13.2 support. That is the driver's maximum supported CUDA version, not the toolkit version used to compile the benchmark.

## Can the experiment be reproduced?

Yes. The benchmark code, configurations and result bundles are available in the repository.

**GitHub repository:** [`https://github.com/Arunes007/local-llm-performance-engineering`](https://github.com/Arunes007/local-llm-performance-engineering)

The `v0.1.0` release includes:

- The model lock and model manifest.
- The exact benchmark configurations.
- Five individual run records for each machine, including raw request logs, warm-up logs, telemetry, server logs, environment records and validated run manifests.
- Summary metrics, gate reports, charts and interpretation notes.
- A deterministic GGUF tensor profile used by the memory-bandwidth estimator.
- A harness covered by 69 automated tests, which can be run without a GPU.

### Reference benchmark results

- **Apple M1 Max:** [complete M1 Max experiment](https://github.com/Arunes007/local-llm-performance-engineering/tree/v0.1.0/benchmarks/results/m1max_qwen7b_q4_roofline)
- **NVIDIA RTX 4090:** [complete RTX 4090 experiment](https://github.com/Arunes007/local-llm-performance-engineering/tree/v0.1.0/benchmarks/results/h1n_rtx4090_qwen7b_q4_roofline)
- **NVIDIA reproduction instructions:** [reproduction runbook](https://github.com/Arunes007/local-llm-performance-engineering/blob/v0.1.0/docs/nvidia_reproduction_runbook.md)
- **Harness and clean-checkout procedure:** [README](https://github.com/Arunes007/local-llm-performance-engineering/blob/v0.1.0/README.md)
- **Tested and untested configurations:** [hardware matrix](https://github.com/Arunes007/local-llm-performance-engineering/blob/v0.1.0/docs/hardware_matrix.md)

### Running the benchmark

After cloning the repository and preparing the required model and runtime environment, the basic validation commands are:

```bash
python3 -m unittest discover -s tests -t .

python3 tools/derive_gguf_tensor_profile.py --check
```

On an Apple Silicon Mac:

```bash
python3 benchmarks/benchmark_runner.py \
  --config benchmarks/configs/m1max_qwen7b_q4_roofline.yaml \
  --overwrite
```

On an NVIDIA GPU:

```bash
python3 benchmarks/benchmark_runner.py \
  --config benchmarks/configs/h1n_rtx4090_qwen7b_q4_roofline.yaml \
  --overwrite
```

See the NVIDIA reproduction runbook for the CUDA build and environment requirements.

**Important:** The `--overwrite` option replaces the corresponding reference result bundle, including its chart and interpretation file. Use a separate clone or worktree, or back up the existing results before running these commands.

A full RTX 4090 reproduction, from starting the rented instance to shutting it down, took approximately 11 minutes in our recorded setup.

The model weights are not redistributed in this repository. Users must obtain them under the upstream model licence.

### Independent reproductions are welcome

Have another Apple Silicon Mac or NVIDIA GPU? Reply on pinned issue [#1](https://github.com/Arunes007/local-llm-performance-engineering/issues/1) or open a **Hardware reproduction / methodology question** issue using the repository's [issue chooser](https://github.com/Arunes007/local-llm-performance-engineering/issues/new/choose) with your hardware details.

Different, lower or noisier results are as useful as matching ones, and methodological questions or critiques are welcome. Reproductions on untested configurations help show how much of the observed gap to the memory-bandwidth estimate generalizes. Please do not attach model weights, API keys, credentials or private data.

## One final check on reproducibility

We also performed a clean-checkout rerun on the same M1 Max machine.

It produced 49.33 tokens/s, compared with the original 49.46 tokens/s result, a difference of approximately 0.27%. This is a useful check that the committed procedure can reproduce a similar result from a clean worktree.

It is not independent validation by another person or on another machine. The original five-run bundle remains the canonical reference.

## What comes next?

Benchmarking is the first step towards optimizing an LLM for a particular hardware platform. Before changing inference settings, selecting a different runtime or tuning hardware-specific execution paths, we need to understand how the model performs under a known workload.

A reproducible baseline helps identify where performance can be improved, provides a reference for evaluating optimization techniques and tells us whether a change actually makes a difference.

This experiment establishes that baseline for two specific configurations. It does not establish how every Mac or NVIDIA GPU will perform.

The next step is to expand the comparison using additional hardware and workloads while keeping the measurement methodology consistent. Results from other Apple Silicon generations and NVIDIA GPUs could help us understand how performance varies across platforms.

From there, the same benchmarking approach can be used to evaluate hardware-specific optimizations, compare inference runtimes, experiment with quantization and measure the trade-offs between generation speed, response time and resource usage.

The repository includes a [hardware matrix](https://github.com/Arunes007/local-llm-performance-engineering/blob/v0.1.0/docs/hardware_matrix.md) that distinguishes tested configurations from untested ones. New measurements should be added only when the environment, model, workload and results can be properly documented.

Questions about the methodology, the calculations or the benchmark results are welcome through the repository's [issue tracker](https://github.com/Arunes007/local-llm-performance-engineering/issues/new/choose) or on pinned issue [#1](https://github.com/Arunes007/local-llm-performance-engineering/issues/1).

---

**The main takeaway:** A benchmark result is more useful when we understand what was measured, how it was measured and what it does not tell us. In this experiment, the RTX 4090 generated tokens about 3.55 times faster than the M1 Max under one controlled workload. The methodology and the limitations matter just as much as that number.

**The code, configurations and experiment artifacts are available in the [GitHub repository](https://github.com/Arunes007/local-llm-performance-engineering).**
