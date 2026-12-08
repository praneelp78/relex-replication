# Ordinary GRPO training on MATH

These checkpoints come directly from training Qwen2.5-Math-1.5B. Both optimizers use a constant learning rate of 0.000001, a global gradient-norm clip of 1, and 32 prompts with eight sampled completions per prompt and update. Each training run uses two Engram H100s and seed 1. Greedy held-out evaluation uses the same 5,000 MATH questions as the extrapolation benchmark.

Across the first 50 updates, Input-Aware Muon earned reward on 4,893 of 12,800 sampled completions (38.23%) and AdamW on 4,958 (38.73%). The Input-Aware Muon step-50 and AdamW step-100 numerical audits found finite weights, optimizer entries and logged metrics. All 196 Input-Aware Muon factors had positive diagonals. [Input-Aware Muon audit](iam-50.json) · [AdamW audit and history](adamw-100.json) · [Earlier step-40 readout](paired-40/README.md)

The [checkpoint summary](checkpoint-summary.tsv) counts nonfinite values across every serialized policy weight and optimizer tensor. It also records nonfinite training metrics, invalid Cholesky diagonals, and the global L2 weight displacement divided by the base model's L2 norm. The per-checkpoint JSON files contain the logged gradient norms, loss, training reward, completion lengths, token entropy, policy clipping, and KL estimate against the reference policy. Training reward is the fraction of sampled completions accepted by the training answer checker. The chart averages five successive updates and ends at the last update present in both training histories.

![Five-update mean training reward for Input-Aware Muon and AdamW](training-reward.svg)

### Results through the first 30 updates

The step-30 checkpoints passed the full numerical audit in both runs. Every one of the 1,543,714,304 serialized policy weights was finite, as was every saved optimizer tensor. All 196 Input-Aware Muon activation factors had positive diagonals. Across updates 1–30, mean training reward was 37.86% with Input-Aware Muon and 38.16% with AdamW. Mean token entropy was 0.679 and 0.682, and mean estimated KL to the reference policy was 0.000246 and 0.000252. The originally attempted FP32-only factorization failed at update 17. The repaired optimizer used FP64 in two layers at that update with the original ridge. Its next refresh at update 33 completed in FP32. [Refresh records](refreshes.json).

| Ordinary checkpoint | Input-Aware Muon accuracy | AdamW accuracy | Input-Aware Muon output-cap rate | AdamW output-cap rate |
|---|---:|---:|---:|---:|
| Shared base | 47.14% | 47.14% | 26.98% | 26.98% |
| 10 updates | 46.72% | 47.02% | 27.04% | 26.66% |
| 25 updates | 47.14% | 49.92% | 26.86% | 23.98% |

At step 25, Input-Aware Muon corrected 157 base errors and introduced 157 errors on previously correct answers. AdamW corrected 262 and introduced 123. On the same 5,000 items, Input-Aware Muon alone got 116 right and AdamW alone got 255 right. The resulting Input-Aware Muon accuracy difference was −2.78 percentage points (approximate 95% paired interval over questions −3.53 to −2.03). These results come from one training seed and one shared learning rate. [Paired scores](../paired-full.tsv).

Numerical audits are scheduled at updates 20, 30, 40, 50, 100, 250 and 500 in each arm. The checkpoint includes the full training history through that update. To repeat an audit on a retained native checkpoint, run the following from the fork root.

```sh
python -m experiments.rl_stability --run runs/1.5b-math-iam --step 20 --output iam-20.json
python -m experiments.rl_stability --run runs/1.5b-math-adamw --step 20 --output adamw-20.json
python -m experiments.plot_rl_stability --iam iam-20.json --adamw adamw-20.json --output figures
```
