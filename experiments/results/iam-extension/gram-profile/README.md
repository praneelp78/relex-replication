# Finding time lost during IAM covariance refresh

The [follow-up profile](../grpo-profile/) separates policy work from rollout generation and checks the first update against an unchanged repeat.

The [8B production profile](../8b-profile/) covers three refresh cycles and the host transfer cost of collecting the input moments.

## Four-GPU production profile

One live Qwen3-4B-Base GRPO run on four H100 PCIe GPUs, 256 completions per update, 64 per rank, microbatch two. IAM updates the input moment every 16 steps. The selected [production recipe](../speed) already shares identical input moments and caches some moments and FP32 master weights on device.

| Window | Seconds per update | Prompt + generated tokens/s | Generated tokens/s | Estimated useful MFU | GPU activity | CPU PSI some | I/O and memory PSI some |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Refresh 113 | 289.38 | 961 | 720 | 0.92% | 40.52% | 0.22% | 0% |
| Ordinary 114–122 | 69.71 | 3,989 | 2,996 | 3.83% | 89.96% | 0.37% | 0% |

Training clocks cover complete updates and exclude checkpoint writes. NVML activity and Linux Pressure Stall Information (PSI) cover the final 190 seconds of the refresh and all nine ordinary updates. The four GPUs averaged 78%, 27%, 28% and 30% activity over the sampled refresh tail, respectively. Low host pressure does not exclude synchronous transfers, communication or synchronization delays.

Of the extra 219.68 seconds on the refresh step, 209.83 occurred **before the optimizer call**. The timing includes generation, forward and backward passes, and IAM's activation hooks. Tuning the matrix factorization alone could only address a small part of the observed cost. The next test targets the hooks that export a full square FP32 matrix during each microbatch.

Useful MFU here estimates 8 × non-embedding parameters × prompt-plus-completion tokens divided by elapsed seconds and aggregate peak dense BF16 FLOPs/s. It approximates one rollout forward and one policy forward/backward pass. It excludes extra optimizer arithmetic, recomputation, padding and attention overhead. NVML activity measures the fraction of time with work on the device. Neither quantity measures realized tensor-core FLOPs directly.

[pressure.tsv](pressure.tsv) includes a separate 8B AdamW window on another node. The models and devices differed, so this window only provides host pressure context. Archive traffic was active during profiling. The sampler field rss is the cgroup memory.current counter, which includes file cache.

## How much does refresh cost over a long run?

On updates 12–331 of the same run, **five updates took a median of 345 seconds without a refresh and 572 seconds with one**. These are the 216 and 100 respective overlapping windows, measured on the synchronized clocks. Over the full 320 updates, wall throughput including checkpointing was **3,219 tokens/s**, of which **2,396 tokens/s** were generated. Estimated useful MFU was **3.09%** on that wall clock.

| Synchronized training clocks | Updates | Seconds per update | Optimizer seconds per update | Generated tokens per update | Total tokens/s | Useful MFU |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 300 | 68.97 | 18.98 | 203,096 | 3,956 | 3.80% |
| Refresh | 20 | 298.51 | 32.41 | 201,555 | 910 | 0.87% |
| All | 320 | 83.32 | 19.82 | 203,000 | 3,274 | 3.15% |

Across twenty cycles, compare each refresh to the mean of the other 15 updates in its cycle. Of the extra 229.54 seconds per refresh, **94.1% fell outside the optimizer call**. That time includes input collection, rollout generation, forward and backward passes, and synchronization. Response counts vary, so the comparison alone cannot isolate the hooks. We sampled PSI and GPU activity only during the shorter window above.

Removing the entire observed excess while holding everything else fixed would save 16.9% of wall time, equivalent to **1.20× throughput**. This is a projection. Even a perfect fix for the periodic cost would leave the ordinary updates as the largest opportunity. They account for 76% of the observed wall time.

[Clock records](cycles.jsonl) include step 11 as the elapsed-time origin and the planned prompt totals for validation. Run `python cycles.py` from this folder to regenerate the [pooled timing table](cycles.tsv) on standard output. The window and projection statistics go to standard error.

## Isolated input moments

For CPU-resident accumulators, keep up to 15 microbatches of compact valid input rows in their original dtype on the host. Replay each product on the GPU in the original order with the same FP32 additions, then transfer the running sum. This trades host buffering and a temporary GPU accumulator for fewer large transfers. The default remains one microbatch.

One H100 PCIe, synthetic BF16 activations with variable lengths, TF32 disabled. Each cell uses the median of three repetitions after one warmup with order reversed on alternating passes. All 48 FP32 results including warmups matched the original bits.

| Width | Microbatches | Original | Stage 16 | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 9,728 | 32 | 8.024 s | 1.557 s | 5.15× |
| 12,288 | 64 | 24.148 s | 3.056 s | 7.90× |
| 4,096 | 64 | 2.803 s | 0.303 s | 9.24× |

[Layer timings and extra device memory](layers.tsv) include chunk sizes 4 and 8. A 12,288-wide layer required 1.28 GB of additional device workspace relative to the inputs at chunk 16, versus 0.67 GB in the original. Peak retained CPU activation bytes scale with the sum over offloaded layers of buffered valid rows × width × element size, separately for each rank.

## Single-GPU GRPO check

I ran the same pinned 4B model with 64 completions per update on one H100 PCIe. This isolates one rank's microbatch workload without the production run's distributed communication. Chunk 16 ran first, then chunk 1 in a fresh process. Each arm ran one refresh followed by two ordinary updates. Startup, model hashing, checkpoint I/O and shutdown are outside the synchronized training clocks.

| Window | Original | Stage 16 | Original tokens/s | Stage 16 tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Refresh 1 | 274.60 s | 107.27 s | 231 | 592 |
| Ordinary 2–3 | 104.53 s | 108.34 s | 1,235 | 1,232 |
| All three | 379.12 s | 215.61 s | 508 | 914 |

**Only the refresh had matching logged rollout counts and statistics.** Both arms processed 17,728 prompt and 45,732 generated tokens on that update. Timing improved 2.56×, with peak allocated memory near 53.25 GiB in both. The optimizer call itself fell from 31.77 to 29.89 seconds. Almost all the savings occurred earlier in the step.

Both arms matched the planned prompt lengths of 17,728, 17,248 and 17,384 tokens. The second update generated 40,446 versus 45,630 tokens. The final policy digests differ. Independent rollout sampling, backward arithmetic and optimizer arithmetic are confounded here. Equal logged statistics at the first step cannot establish equal token sequences or parameters. A repeat of the unchanged implementation is needed to estimate normal run-to-run variation.

The three-step average overweights refreshes by more than fivefold relative to a full 16-step cycle. Do not apply it to a production time estimate. Validate distributed training, peak host memory, and the effect on held-out learning before adopting staging.

## Holding activations and gradients fixed

As a separate numerical check, I used the pinned 4B model with 64 training prompts and the next-token loss on the prompt text. A single forward and backward stream supplied both optimizer copies with the same BF16 activations, masks and accumulated gradients. Each arm started from the same layer weights. This removes independent rollout sampling and backward passes from the comparison.

For down projections in layers 0, 17 and 35, all 17,446 valid input rows per layer produced bit-identical FP32 sums, Cholesky factors, master weights and BF16 parameters. The three layers had 814,784, 226,882 and 6,279 BF16 entries change respectively. The [fixed-input records](fixed.jsonl) are from one update on one H100. These three layers cannot establish equivalence over a full GRPO trajectory.

## Reproduce

The measurements use [the trial code](https://github.com/praneelp78/relex-replication/tree/34e8576cb986d7684f56b475885626e04bf8fce6/experiments/iam_extension). The first attempt failed during callback initialization. Only the corrected, complete run is included. With the pinned environment and local KK data, use an empty output directory and a local copy of the pinned Qwen3-4B-Base model.

```bash
python -m experiments.iam_extension.gram_bench
python -m experiments.iam_extension.fixed_gram "$BASE"
for chunk in 16 1
do
    python -m torch.distributed.run --standalone --nproc_per_node=1 \
        -m experiments.iam_extension.gram_trial "$OUTPUT" "$BASE" "$chunk"
done
PYTHONPATH=. python experiments/results/iam-extension/gram-profile/profile.py
```

The last command regenerates the tables from the included measurements. The sample script takes a Slurm step ID, output prefix, duration in seconds, and update clock path or a dash for an untimed reference window.

## Distributed follow-up

To check the reduction across GPUs, run the current fixed-input probe separately for each model. Each rank receives a different set of 64 training prompts. It averages the gradient across ranks once and passes the same result to both optimizer copies. The probe checks exact local Gram sums, then compares factors, FP32 masters and BF16 policy weights after both optimizers reduce the moments. It checks the pooled update hashes across all ranks. The 4B probe uses microbatch two and the 8B probe uses one.

```bash
python -m torch.distributed.run --standalone --nproc_per_node=4 \
    -m experiments.iam_extension.fixed_gram "$BASE" --size 4b
python -m torch.distributed.run --standalone --nproc_per_node=4 \
    -m experiments.iam_extension.fixed_gram "$BASE_8B" --size 8b
```

This is a numerical test on three layers with a next-token loss. A successful run would still leave memory use, throughput and learning on a distributed GRPO trajectory to be measured separately.
