# Ordinary GRPO training on MATH

These checkpoints come directly from training Qwen2.5-Math-1.5B. Both optimizers use a constant learning rate of 0.000001, a global gradient-norm clip of 1, and 32 prompts with eight sampled completions per prompt and update. Each training run uses two Engram H100s and seed 1. Greedy held-out evaluation uses the same 5,000 MATH questions as the extrapolation benchmark.

## Greedy held-out accuracy

| Ordinary checkpoint | Input-Aware Muon accuracy | AdamW accuracy | Input-Aware Muon output-cap rate | AdamW output-cap rate |
|---|---:|---:|---:|---:|
| Shared base | 47.14% | 47.14% | 26.98% | 26.98% |
| 10 updates | 46.72% | 47.02% | 27.04% | 26.66% |
| 25 updates | 47.14% | 49.92% | 26.86% | 23.98% |
| 40 updates | 47.32% | 51.34% | 26.50% | 21.54% |

![Greedy accuracy on the same 5,000 MATH questions at updates 0, 10, 25 and 40](held-out-accuracy.svg)

At step 40, Input-Aware Muon answered 2,366 questions correctly, nine more than the base model. AdamW answered 2,567 correctly, a gain of 210. AdamW alone got 319 questions right and Input-Aware Muon alone got 118 right. The AdamW lead was 4.02 percentage points (approximate 95% paired interval over questions, 3.21–4.83). The interval measures uncertainty over questions in this trained pair. [Checkpoint scores](held-out-accuracy.tsv) · [Paired results](../paired-full.tsv)

Most of the difference arose on the 1,238 questions where the base model repeated itself heavily. AdamW fixed 208 previously incorrect answers in that group and Input-Aware Muon fixed 48. Both lost two previously correct answers, leaving a net difference of 160 out of the overall 201. Across the full test set, Input-Aware Muon fixed 156 answers and lost 147. AdamW fixed 333 and lost 123. [Evaluation summaries and repairs by cohort](../measurements.json)

At step 25, Input-Aware Muon corrected 157 base errors and introduced 157 errors on previously correct answers. AdamW corrected 262 and introduced 123. On the same 5,000 items, Input-Aware Muon alone got 116 right and AdamW alone got 255 right. The resulting Input-Aware Muon accuracy difference was −2.78 percentage points (approximate 95% paired interval over questions −3.53 to −2.03). These results come from one training seed and one shared learning rate. [Paired scores](../paired-full.tsv).

## On-policy rewards and numerical checks

Across the first 120 updates, Input-Aware Muon earned reward on 11,740 of 30,720 sampled completions (38.22%) and AdamW on 12,183 (39.66%). Through step 100 the corresponding totals were 9,835 and 10,125 out of 25,600 (38.42% and 39.55%). These rewards reflect each policy's own sampled completions. Both step-120 checkpoints had finite policy weights, optimizer entries and logged metrics. All 196 Input-Aware Muon factors had positive diagonals. The global L2 weight displacement from the base, divided by the base weight norm, was 0.00004204 for Input-Aware Muon and 0.00004422 for AdamW. [Input-Aware Muon audit](iam-120.json) · [AdamW audit](adamw-120.json) · [Matched rewards through step 40](paired-40/README.md)

The [checkpoint summary](checkpoint-summary.tsv) counts nonfinite values across every serialized policy weight and optimizer tensor. It also records nonfinite training metrics, invalid Cholesky diagonals, and the global L2 weight displacement divided by the base model's L2 norm. The per-checkpoint JSON files contain the logged gradient norms, loss, training reward, completion lengths, token entropy, policy clipping, and KL estimate against the reference policy. Training reward is the fraction of sampled completions accepted by the training answer checker. The chart averages five successive updates and ends at the last update present in both training histories.

![Five-update mean training reward for Input-Aware Muon and AdamW](training-reward.svg)

The AdamW step-100 checkpoint was saved before its trainer stalled after step 104. Training resumed from that checkpoint using NCCL host transport on the same two H100s, with vLLM custom all-reduce disabled. The held-out step-40 evaluation and the first 100 updates reported here precede that change.

### Numerical checks at step 30

The step-30 checkpoints passed the full numerical audit in both runs. Every one of the 1,543,714,304 serialized policy weights was finite, as was every saved optimizer tensor. All 196 Input-Aware Muon activation factors had positive diagonals. Across updates 1–30, mean training reward was 37.86% with Input-Aware Muon and 38.16% with AdamW. Mean token entropy was 0.679 and 0.682, and mean estimated KL to the reference policy was 0.000246 and 0.000252. The originally attempted FP32-only factorization failed at update 17. The repaired optimizer used FP64 in two layers at that update with the original ridge. Its next refresh at update 33 completed in FP32. [Refresh records](refreshes.json).

Numerical audits are scheduled at updates 20, 30, 40, 50, 100, 250 and 500 in each arm. The checkpoint includes the full training history through that update. To repeat an audit on a retained native checkpoint, run the following from the fork root.

```sh
python -m experiments.rl_stability --run runs/1.5b-math-iam --step 20 --output iam-20.json
python -m experiments.rl_stability --run runs/1.5b-math-adamw --step 20 --output adamw-20.json
python -m experiments.plot_rl_stability --iam iam-20.json --adamw adamw-20.json --output figures
```
