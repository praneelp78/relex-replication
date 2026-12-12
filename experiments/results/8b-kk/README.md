# Input-Aware Muon on 8B Knights and Knaves

**Input-Aware Muon learned to produce more correct assignments under GRPO.** The share of sampled training completions that solved the entire puzzle rose from **15.87–16.71%** in the first 100 updates to **57.42–57.65%** in the last 100. Each block contains 25,600 answers. These are on-policy training samples from one seed. Held-out accuracy and the matched 8B AdamW comparison are pending.

![The lower bound on correct assignments rose in each block, including the last two blocks when the lower bound on scorable assignments decreased.](../kk-training-accuracy/8b-training.svg)

| GRPO updates | Scorable assignments | Fully correct | Correct among scorable | Average output tokens | H100-hours |
|---|---:|---:|---:|---:|---:|
| 1–100 | 14,152–18,065 | 4,063–4,278 | 22.49–30.23% | 666 | 27.85 |
| 101–200 | 24,335 | 7,442 | 30.58% | 787 | 25.32 |
| 201–300 | 24,937 | 9,424 | 37.79% | 860 | 26.20 |
| 301–400 | 24,562–24,835 | 11,433–11,448 | 46.04–46.61% | 915 | 27.19 |
| 401–500 | 23,424–24,516 | 14,699–14,759 | 59.96–63.01% | 955 | 29.93 |

**The late gains came from better answers even as fewer responses could be scored.** From updates 201–300 to 401–500, the grader could parse at least 421 fewer full assignments, yet counted at least 5,275 more correct solutions. The fraction correct among scorable responses increased by at least 22 percentage points. Training batches and response lengths also changed. Generalization needs a separate evaluation on the 498 held-out puzzles.

The scorer accepts some missing closing think tags. A scorable answer earns −0.5 for an incorrect assignment or +3 for a correct one. We enumerated all integer reward counts consistent with each logged mean and sample standard deviation. The ranges reflect ambiguity in those moments. For each update the smallest compatible correct count coincides with the largest scorable count, and conversely. This makes the ratio endpoints attainable. [Bounds and grader](../kk-training-accuracy/README.md#how-the-bounds-work) · [Counts](../kk-training-accuracy/blocks.tsv) · [Training blocks](iam/training-blocks.tsv) · [Per-update data](iam/training-updates.tsv)

## Run and verification

Qwen3-8B-Base used seed 1, a constant learning rate of 0.00001, 32 prompts per update and eight sampled completions per prompt. Input-Aware Muon updated 252 hidden matrices with damping 0.001 and refreshed the input metric every 16 updates. AdamW updated the remaining 147 tensors. The run used four H100s, host memory for the IAM state, non-reentrant gradient checkpointing and tensor parallelism of two for generation. The [4B runs](../4b-kk/README.md) used a different learning rate, so these results cannot isolate model size.

The 500 accepted updates generated 107,112,921 tokens across 128,000 completions. The training progress clocks totalled **136.48 H100-hours**, including 623 seconds on four GPUs spent on 1,024 discarded completions. The 32 accepted updates that refreshed the input metric accounted for 64.67 H100-hours, including ordinary generation and training on those updates. Two failed startup attempts consumed an additional 898 seconds on four GPUs (1.00 H100-hour). The progress clocks exclude setup, idle time, the final checkpoint write and evaluation. [Timing calculation](../../knights_knaves_costs.py)

A preemption after update 44 required a restart at update 40. The analysis uses only the resumed trajectory after 40. At the replayed update 41, printed training metrics matched the discarded branch, but 1.39% of hidden BF16 weight entries differed. We have not established why. Every accepted update matched the corresponding native history and the console at printed precision.

All 500 updates had finite logged metrics. At update 500 all 8,190,735,360 model elements and 18,495,400,083 optimizer state elements were finite. Every activation factor had a positive diagonal. The native checkpoint, trajectory model and losslessly restored archive shared the same model SHA-256. [Final audit and source digests](iam/checkpoint-audit.json)
