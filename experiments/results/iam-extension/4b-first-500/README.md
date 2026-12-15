# What changed in 500 updates of 4B GRPO?

**The fresh IAM run used 47.05 H100-hours, down from 69.63.** That saves 22.58 H100-hours (32.4%). It still took 1.75 times as long as the historical AdamW run. All three processed 128,000 completions and the prompt token totals matched at every update.

| Four H100s, updates 1–500 | Training H100-hours | Generated tokens | Total tokens/s | Useful MFU | Sampled solve rate, last 100 updates |
|---|---:|---:|---:|---:|---:|
| Fresh IAM | 47.05 | 94.28M | 3,050 | 2.93% | 3.76–4.27% |
| Historical IAM | 69.63 | 94.09M | 2,058 | 1.98% | 3.71–4.18% |
| Historical AdamW | 26.90 | 37.18M | 2,976 | 2.86% | 13.89–14.36% |

The two IAM runs averaged 737 and 735 generated tokens per completion. Their mean training rewards were −2.009 and −2.008. The cost reduction came with nearly unchanged aggregate training outcomes. These are separate trajectories. The fresh run will need its own step-500 held-out score to measure subsequent progress. The [historical scores](../../4b-kk/) belong only to the earlier policies.

## Where did the time go?

The 32 update intervals with an activation covariance refresh fell from 30.72 to 11.31 H100-hours. That accounts for 86% of the observed savings. Those intervals also include rollouts and policy training. Removing every such interval from the fresh IAM bill would still leave 35.75 H100-hours.

| Median time for five updates | Fresh IAM | Historical IAM | Historical AdamW at the same indices |
|---|---:|---:|---:|
| 332 windows without an IAM refresh | 344 s | 377 s | 235 s |
| 154 windows with an IAM refresh | 572 s | 1,161 s | 237 s |

The windows overlap and cover updates 11–500. At 11 the fresh run switched to the [selected configuration](../speed/) with microbatch two, shared input moments, trimmed completion padding and GPU caches for some moments and master weights. The first ten updates used the original settings. The model, learning rate of 1e-6, damping of 0.001 and refresh period of 16 were fixed across the IAM runs. The comparison does not isolate any individual change.

The historical runs saved recovery state every 10 updates and exported each of the first 75 policies. The fresh run saved recovery state every 25 updates after the step-10 restart and exported its first policy at 500. To check sensitivity to these differences, we excluded every window with a scheduled write in any run. Across the 52 remaining windows with a refresh, the IAM median fell from 1,136 to 567 seconds. Across the 118 ordinary windows it fell from 356.5 to 343 seconds. The largest improvement persists even after excluding those writes.

## Why is AdamW still cheaper?

The fresh IAM run processed **1.79× the total tokens** at **1.025× the aggregate token rate** of AdamW. Dividing the two gives the observed 1.75× time ratio. Both runs processed 34.89M prompt tokens. In the last 100 steps, IAM generated 579 tokens per answer on average and AdamW generated 101. This accounting describes the observed mix of prompt and generated tokens. It cannot predict runtime on identical rollouts or the effect of shortening responses on accuracy.

## Measurement and reproducibility

The trainer progress clock includes intervening saves. We charge the 33-second step-10 checkpoint write when joining the two fresh training segments. The clock stops at the first completion of update 500, before its save. It excludes setup, separate speed trials, downtime and evaluation. The fresh callback clock records the slowest rank per update and independently checks elapsed time in each segment.

Total tokens/s counts unpadded prompt and generated tokens across four GPUs. For comparability, the useful MFU proxy divides eight times 3,633,511,936 non-embedding parameters times that rate by a common four-GPU peak of 4 × 756.5 TFLOP/s. It does not measure hardware activity. Sampled solve ranges bound the counts compatible with each training batch's logged reward mean and sample standard deviation. They are not confidence intervals. No new held-out answers enter these tables.

The [fresh inputs](fresh.tsv) were checked against the stored trainer history and per-update clocks. The [original IAM](../../4b-kk/iam/training-updates.tsv) and [AdamW](../../4b-kk/adamw/training-updates.tsv) inputs were rechecked against the original trainer histories and logs. The fresh step-500 trainer state has SHA-256 `fce6f9bb774213c846ee899ff0056158f646166d16919be73d6b68fdde3337a8`. Both the native and exported policy weights have SHA-256 `6b8f20f099818953502fc4aa0e09ad6ba33a09b35f9276b51ba3e5fd77f83015`.

The [step-500 audit](checkpoint-audit.json) found finite model and optimizer tensors, positive factor diagonals and finite training metrics. Relative weight displacement was 0.000499 compared with 0.000500 for historical IAM. The audit counts 252 factor references, including shared tensors.

From the project root, regenerate the [totals](totals.tsv), [100-update blocks](blocks.tsv) and [five-update comparisons](five.tsv) with

```bash
PYTHONPATH=. python experiments/results/iam-extension/4b-first-500/report.py
```
