# Speeding up Input-Aware Muon for GRPO

Most of the time saved came from the update that refreshes the activation covariance. The selected configuration reduced a 16-update cycle by **33.0% on 4B** (projected) and **14.5% on 8B** (measured). The first five full production cycles on 4B averaged **1,334 seconds**, within 1% of the projection for the selected settings.

![Matched five-update timings for the two sizes](speed.png)

## Matched five-update windows

Each pair starts from the same saved policy and optimizer state. Each update samples eight completions for each of 32 Knights and Knaves prompts. Both use four H100 PCIe GPUs. Times include sampling, policy training and optimization. The optimizer column covers the interval from the pre-optimizer callback through step end. Input statistics are collected earlier.

| Model and updates | Setting | Seconds | Optimizer seconds | Generated tokens | Total tokens/s | MFU estimate |
|---|---|---:|---:|---:|---:|---:|
| 4B 12–16 | Baseline | 368.60 | 87.97 | 1,031,321 | 3,748 | 3.60% |
| 4B 12–16 | Selected | 327.79 | 82.28 | 1,007,302 | 4,141 | 3.98% |
| 4B 17–21 with refresh | Baseline | 1,152.83 | 124.70 | 1,024,652 | 1,196 | 1.15% |
| 4B 17–21 with refresh | Selected | 591.66 | 123.80 | 965,238 | 2,229 | 2.14% |
| 8B 508–512 | Baseline | 637.85 | 227.55 | 1,257,621 | 2,523 | 5.05% |
| 8B 508–512 | Selected | 571.62 | 225.72 | 1,210,345 | 2,732 | 5.47% |
| 8B 513–517 with refresh | Baseline | 2,212.13 | 295.16 | 1,286,122 | 738 | 1.48% |
| 8B 513–517 with refresh | Selected | 1,807.57 | 279.22 | 1,238,887 | 878 | 1.76% |

[All five-update windows](matched-five.tsv) include the additional 4B microbatch-one candidate. The MFU column in that file is a fraction. Rates use all unpadded prompt and generated tokens.

## What changed

Both selections share second moments when Q/K/V or gate/up see the same input tensor and remove trailing all-masked completion padding. Both keep the full covariance, damping 0.001, a refresh every 16 updates and the original constant learning rates of 1e-6 on 4B and 1e-5 on 8B.

* 4B uses a microbatch of two with half the accumulation steps, plus 8 GiB for Gram matrices and 2 GiB for FP32 master weights per GPU. A microbatch of one was a little faster on ordinary steps but cost 1,504 seconds per cycle.
* 8B keeps a microbatch of one and stores the large optimizer state on the host. The [microbatch-two attempt](8b/batch2.jsonl) took 595.85 seconds at 508–512. It failed at 513 during cuSOLVER handle creation after six allocation warnings. Peak reserved memory reached 77.73 GiB before the failure. Memory pressure is plausible. There is no completed refresh or evidence here of a nonfinite loss. The failed attempt was excluded.

## A full refresh cycle

| Model | Cycle seconds | Refresh update alone | Optimizer seconds in cycle | Total tokens/s | MFU estimate |
|---|---:|---:|---:|---:|---:|
| 4B baseline | 1,976.16 | 839.36 | 330.74 | 2,243 | 2.15% |
| 4B selected | 1,324.60 | 311.71 | 315.57 | 3,250 | 3.12% |
| 8B baseline | 3,594.20 | 1,669.12 | 789.53 | 1,432 | 2.86% |
| 8B selected | 3,072.84 | 1,321.02 | 775.70 | 1,646 | 3.29% |

After discarding the first update after restore, 4B uses 15 times the average of nine ordinary observations plus the refresh. For 8B, updates 502–517 give all 16 observations directly. [Cycle data](matched-cycles.tsv) include phase, volume and peak memory. The [selection rule](../../../iam_extension/sweep.py) requires at least 3% lower cycle time and 3% higher throughput and then minimizes cycle time. No evaluation scores enter the decision.

The single refresh accounts for 81% and 67% of the cycle savings respectively. The much smaller change inside the optimizer callback leaves substantial costs in work such as sampling, calculating Gram matrices and moving state. Generation lengths vary, and several changes shipped together. One pilot per setting cannot isolate their individual effects or establish a benefit for accuracy.

The [timing callback](../../../iam_extension/clock.py) synchronizes CUDA and takes the slowest rank per update. Estimated MFU uses eight times non-embedding parameters (including the output head) times unpadded tokens divided by the elapsed active time and the combined dense BF16 peak of four GPUs at 756.5 TFLOP/s each. This time-weighted proxy counts useful model work. It excludes checkpoint I/O from the timed interval and gives no extra FLOP credit for recomputation or optimizer math. Hardware utilization was not measured directly.

## Production check and cost

The [first 500 updates of the fresh 4B run](../4b-first-500/) now provide a longer check of the pilot. It includes matched windows that exclude checkpoint writes and a comparison with historical AdamW at the same completion budget.

The 4B rerun starts from the pinned base after loss of the original training state. It needs its own step-500 reference. The 8B continuation starts from the verified step-500 checkpoint. Neither uses pilot updates for production. Over [4B updates 12–91](production.tsv), the mean cycle lasted 1,334.22 active seconds or 1,357.34 wall seconds including intervening saves. Aggregate throughput was 3,240 tokens/s at 3.11% estimated MFU.

| Phase | Elapsed H100-hours | Accounting boundary |
|---|---:|---|
| 4B seed and setup | 2.00 | Job start to first baseline spec, 1.77 hours on the training clock |
| 4B pilots | 4.38 | Baseline spec to production spec, excluding the gap between jobs |
| 4B production 11–91 | 7.62 | Training clock including intervening saves, ending at update 91 |
| 8B corrected sweep | 10.35 | Job start to exit, including 2.43 hours for the failed microbatch-two trial |
| 8B earlier invalid restart | 1.06 | Discarded for a prompt-order mismatch before the corrected sweep |

The entire original 8B allocation occupied 12.14 H100-hours including both 8B rows and idle/setup time. These are overlapping accounting boundaries. The pilot training clocks in the TSVs are subsets of those costs. This snapshot excludes subsequent 8B production, evaluation and separate optimizer experiments.

## Reproduce

From the checkout root with the repository dependencies and Kuva 0.6.0 on PATH, run

```sh
PYTHONPATH=. python experiments/results/iam-extension/speed/report.py
```

The script verifies both saved decisions against the raw timings, checks prompt totals and finite training metrics and regenerates the TSVs and figure. The [prompt reference](prompts.tsv) uses the seeded training sampler. Its ordered-ID hashes identify the expected stream. Timing logs record token totals, so they can only verify those totals directly.
