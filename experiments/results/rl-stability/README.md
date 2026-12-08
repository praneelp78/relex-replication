# Ordinary GRPO training on MATH

These checkpoints come directly from training Qwen2.5-Math-1.5B. Both optimizers use a constant learning rate of 0.000001, a global gradient-norm clip of 1, and 32 prompts with eight sampled completions per prompt and update. Each training run uses two Engram H100s and seed 1. Greedy held-out evaluation uses the same 5,000 MATH questions as the extrapolation benchmark.

## Greedy held-out accuracy

| Ordinary checkpoint | Input-Aware Muon accuracy | AdamW accuracy | Input-Aware Muon output-cap rate | AdamW output-cap rate |
|---|---:|---:|---:|---:|
| Shared base | 47.14% | 47.14% | 26.98% | 26.98% |
| 10 updates | 46.72% | 47.02% | 27.04% | 26.66% |
| 25 updates | 47.14% | 49.92% | 26.86% | 23.98% |
| 40 updates | 47.32% | 51.34% | 26.50% | 21.54% |
| 100 updates | 47.42% | 56.30% | 26.36% | 14.96% |

![Greedy accuracy on the same 5,000 MATH questions at updates 0, 10, 25, 40 and 100](held-out-accuracy.svg)

At step 100, Input-Aware Muon answered 2,371 questions correctly and AdamW answered 2,815. Relative to the shared base, Input-Aware Muon gained 0.28 percentage points (approximate paired 95% interval over questions −0.39 to 0.95), while AdamW gained 9.16 points (8.13 to 10.19). Between steps 40 and 100, Input-Aware Muon gained five net correct answers and AdamW gained 248. The step-100 head-to-head lead for AdamW was **8.88 points** (7.87 to 9.89). AdamW alone got 571 questions right and Input-Aware Muon alone got 127 right. All intervals describe question-level uncertainty for this single training seed and learning rate. [Accuracy trajectory](held-out-accuracy.tsv) · [Paired counts and intervals](../paired-full.tsv)

AdamW corrected 594 base errors and lost 136 previously correct answers. Input-Aware Muon corrected 155 and lost 141. On the 1,238 questions where the base model repeated itself heavily, AdamW fixed 429 base errors and Input-Aware Muon fixed 51. Each lost one previously correct answer. This cohort accounts for 378 of AdamW’s 444-answer lead (85%). On the 121 questions where the base hit the output cap without heavy repetition, the gap was another 40 answers. On the remaining 3,641 questions it was 26 answers. [Repairs by base behavior](../measurements.json)

The base answered 2,328 of those remaining 3,641 questions correctly. At step 100, Input-Aware Muon got 2,291 right and AdamW got 2,317 right. Both policies lost some accuracy on questions where the base avoided heavy repetition and the output cap. AdamW’s measured improvement over the base therefore comes from the two groups with problematic base outputs. The cohort analysis alone cannot tell whether a changed answer reflects better mathematical reasoning or a more usable completion. [Paired cohort counts](../paired-full.tsv)

At step 40, Input-Aware Muon answered 2,366 questions correctly, nine more than the base model. AdamW answered 2,567 correctly, a gain of 210. AdamW alone got 319 questions right and Input-Aware Muon alone got 118 right. The AdamW lead was 4.02 percentage points (approximate 95% paired interval over questions, 3.21–4.83). The interval measures uncertainty over questions in this trained pair. [Checkpoint scores](held-out-accuracy.tsv) · [Paired results](../paired-full.tsv)

Most of the difference arose on the 1,238 questions where the base model repeated itself heavily. AdamW fixed 208 previously incorrect answers in that group and Input-Aware Muon fixed 48. Both lost two previously correct answers, leaving a net difference of 160 out of the overall 201. Across the full test set, Input-Aware Muon fixed 156 answers and lost 147. AdamW fixed 333 and lost 123. [Evaluation summaries and repairs by cohort](../measurements.json)

At step 25, Input-Aware Muon corrected 157 base errors and introduced 157 errors on previously correct answers. AdamW corrected 262 and introduced 123. On the same 5,000 items, Input-Aware Muon alone got 116 right and AdamW alone got 255 right. The resulting Input-Aware Muon accuracy difference was −2.78 percentage points (approximate 95% paired interval over questions −3.53 to −2.03). These results come from one training seed and one shared learning rate. [Paired scores](../paired-full.tsv).

## How much did the hidden layers change on the original inputs?

For each of the 196 hidden weight matrices, we measured the cumulative change from the shared base at updates 1, 40 and 100. We held the input distribution fixed across optimizers and checkpoints using the regularized input second moment from the first GRPO update. For a matrix change `D` and input factor `L`, the probe measures `D L z` with 128 shared standard Gaussian draws `z`. The table pools squared responses across all hidden outputs before taking the square root. The cosine compares the directions of the two optimizers’ pooled layer responses. [Measurement code](../../first_step_metric.py) · [Per-layer measurements](hidden-output-displacement-by-layer.tsv)

| Update | Input-Aware Muon output RMS | AdamW output RMS | AdamW / Input-Aware Muon | Response cosine |
|---:|---:|---:|---:|---:|
| 1 | 0.000000923 | 0.00000659 | 7.14× | 0.0125 |
| 40 | 0.00000710 | 0.0000496 | 6.98× | 0.0090 |
| 100 | 0.0000121 | 0.000106 | 8.70× | 0.0088 |

At update 100, AdamW changed outputs more in 193 of 196 matrices on these probes. The responses were nearly orthogonal. The learning-rate sweep can test whether larger steps produce both larger layer responses and better held-out answers. The probes measure individual linear maps on the initial ellipsoid. They exclude changes in the activations reaching later layers and in the model’s final logits. [Aggregate measurements](hidden-output-displacement.tsv)

### Did later updates continue in the earlier direction?

We compared each optimizer’s cumulative displacement from the base through update 40 with its subsequent displacement from update 40 to update 100. Both displacements act on the same 128 probes for each of 196 matrices. Input-Aware Muon’s pooled cosine was **−0.280**, and the later displacement had a negative dot product with the earlier displacement in 155 of 196 matrices. AdamW’s pooled cosine was **+0.821** and all 196 matrix dot products were positive. The negative IAM cosine means its later movement partly reversed its earlier movement in this metric. It describes the net change over two intervals on one training trajectory. [Interval measurements](interval-output-displacement.tsv) · [Per-matrix measurements](interval-output-displacement-by-layer.tsv)

On the 5,000 held-out questions, 147 Input-Aware Muon answers changed from wrong to right between steps 40 and 100, and 142 changed from right to wrong. AdamW gained 372 and lost 124. Among errors the base had made, IAM retained 83 of the 156 repairs present at step 40 and made 72 new repairs. AdamW retained 276 of 333 and made 318 new repairs. The repair counts and alignment are observational. Attributing a particular answer change to a weight direction would require an intervention. [Answer transitions by base cohort](answer-transitions.tsv) · [Analysis code](../../rl_transitions.py)

## On-policy rewards and numerical checks

Through update 100, the fraction of sampled training completions earning reward was 38.42% for Input-Aware Muon and 39.55% for AdamW. At that checkpoint, the global L2 displacement from the base divided by its weight norm was 0.00003705 and 0.00003826, respectively. The displacements differ by about 3%, whereas the held-out gains differ by 8.88 percentage points. Global parameter distance alone does not explain which questions the two updates repaired. [Input-Aware Muon audit at 100](iam-100.json) · [AdamW audit at 100](adamw-100.json)

Through 190 updates, Input-Aware Muon earned reward on 18,587 of 48,640 on-policy completions (38.21%). AdamW earned reward on 19,712 of 48,640 (40.53%). These totals follow the saved model histories. The latest available audits cover Input-Aware Muon at 190 and AdamW at 270. Both had finite policy weights, optimizer tensors and logged metrics. All 196 input-metric factors passed the diagonal check at 190. [Input-Aware Muon audit at 190](iam-190.json) · [AdamW audit at 270](adamw-270.json)

Across the first 180 updates, Input-Aware Muon earned reward on 17,619 of 46,080 sampled completions (38.24%) and AdamW on 18,666 (40.51%). Through step 150, the corresponding totals were 14,765 and 15,497 out of 38,400 (38.45% and 40.36%). Each policy generated its own training completions. Both step-180 checkpoints had finite policy weights, optimizer entries and logged metrics. All 196 Input-Aware Muon factors had positive diagonals. The global L2 weight displacement from the base, divided by the base weight norm, was 0.00005598 for Input-Aware Muon and 0.00005867 for AdamW. [Input-Aware Muon audit](iam-180.json) · [AdamW audit](adamw-180.json) · [Matched rewards through step 40](paired-40/README.md)

The [checkpoint summary](checkpoint-summary.tsv) counts nonfinite values across every serialized policy weight and optimizer tensor. It also records nonfinite training metrics, invalid Cholesky diagonals, and the global L2 weight displacement divided by the base model's L2 norm. The per-checkpoint JSON files contain the logged gradient norms, loss, training reward, completion lengths, token entropy, policy clipping, and KL estimate against the reference policy. Training reward is the fraction of sampled completions accepted by the training answer checker. The chart averages five successive updates and ends at the last update present in both training histories.

![Five-update mean training reward for Input-Aware Muon and AdamW](training-reward.svg)

AdamW encountered a distributed communication timeout after step 104 and resumed from its native step-100 checkpoint. Input-Aware Muon encountered a communication timeout after step 184 and restarted from its native step-180 checkpoint. Both recovery launches selected NCCL host transport on their original H100 pairs and disabled vLLM custom all-reduce. The evaluated step-100 weights in both arms predate these transport changes.

Input-Aware Muon replayed updates 181–184 after recovery. The two attempts produced different sampled training rewards at each of those four updates. For example, update 181 earned 40.23% reward on the interrupted branch and 42.19% on the continuation. Subsequent learning curves follow the history saved with the continuing model and count each update once. This trainer reached update 195 before its Slurm allocation ended. The step-190 native checkpoint, including optimizer state and both ranks’ random-number states, was copied to shared storage and verified by SHA-256. The reward curve ends at that checkpoint.

### Numerical checks at step 30

The step-30 checkpoints passed the full numerical audit in both runs. Every one of the 1,543,714,304 serialized policy weights was finite, as was every saved optimizer tensor. All 196 Input-Aware Muon activation factors had positive diagonals. Across updates 1–30, mean training reward was 37.86% with Input-Aware Muon and 38.16% with AdamW. Mean token entropy was 0.679 and 0.682, and mean estimated KL to the reference policy was 0.000246 and 0.000252. The originally attempted FP32-only factorization failed at update 17. The repaired optimizer used FP64 in two layers at that update with the original ridge. Its next refresh at update 33 completed in FP32. [Refresh records](refreshes.json).

Numerical audits are scheduled at updates 20, 30, 40, 50, 100, 250 and 500 in each arm. The checkpoint includes the full training history through that update. To repeat an audit on a retained native checkpoint, run the following from the fork root.

```sh
python -m experiments.rl_stability --run runs/1.5b-math-iam --step 20 --output iam-20.json
python -m experiments.rl_stability --run runs/1.5b-math-adamw --step 20 --output adamw-20.json
python -m experiments.plot_rl_stability --iam iam-20.json --adamw adamw-20.json --output figures
```
