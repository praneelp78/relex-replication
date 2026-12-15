# Can momentum help IAM accumulate useful updates?

At the original step size, momentum raised the number of correct answers from **92 to 103 out of 320**. AdamW solved **121**. Momentum made successive updates reinforce each other much more strongly. The evidence for a gain on new puzzles is weaker. The paired difference from ordinary IAM was +3.44 percentage points with a 95% interval from −2.59 to +9.47.

This completes the [planned 8B GRPO experiment](../../../iam_extension/repair.md). Each arm trained for 32 updates on the same 256 puzzles, with eight samples per puzzle. We scored each model once on 320 other puzzles held out from training. This small-batch experiment measures early progress. The model's eventual performance at the original 32 prompts per update remains open.

## What changed in the answers?

| Policy | Correct / 320 | Solved among 240 base misses | Kept among 80 base solves | Scorable / 320 | Median response tokens | At length cap | Training H100-hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 80 | — | — | 238 | 602 | 23 | — |
| AdamW | 121 | 77 | 44 | 305 | 715.5 | 14 | 0.64 |
| IAM | 92 | 50 | 42 | 264 | 660.5 | 24 | 2.09 |
| IAM + momentum | 103 | 66 | 37 | 287 | 688 | 14 | 2.21 |
| IAM ×8 | 59 | 32 | 27 | 313 | 88 | 1 | 1.85 |
| IAM ×8 + momentum | 51 | 34 | 17 | 158 | 507.5 | 27 | 2.15 |

At the usual scale, momentum solved **16 more of the base model's misses** but retained **five fewer** of its correct answers. On the same 320 questions it gained 54 answers and lost 43 compared with IAM. Of those changes, 41 gains and 37 losses occurred on the 237 questions where both policies gave scorable assignments. That leaves four net gains in the shared subset and seven elsewhere. The subset depends on model outputs, so this split cannot isolate a reasoning effect.

The separate strict structure check accepted zero answers across every policy. All reported solves use the replicated Logic-RL grader. Momentum at ordinary scale had 15 format failures and 18 further unscorable assignments. The [scaled momentum run](../momentum-at-8x/) had 133 such assignments. The [scale-only run](../scale-32/) frequently produced very short answers.

## What did the factorial comparison establish?

| Effect on development accuracy | Percentage points | Paired 95% interval |
|---|---:|---:|
| Eightfold hidden update, averaged over momentum settings | −13.28 | −17.60 to −8.96 |
| Momentum 0.9, averaged over scales | +0.47 | −3.28 to +4.21 |
| Extra effect of scaling when momentum is on | −5.94 | −14.26 to +2.38 |

The strongest result is the cost of scaling. Momentum alone remains a candidate for a matched original-batch test. It finished 5.63 points below AdamW (−11.48 to +0.23) and consumed 3.44 times the training GPU-hours. The intervals use paired puzzle differences with one training seed, without adjustment for multiple comparisons. Training time covers the measured training subprocess on two H100s. Successful scoring times are separate in [development.tsv](development.tsv). Provisioning and failed attempts are excluded.

## Did the updates accumulate?

| Policy | Training solves / 2,048 | Mean cosine with prior movement | Weight RMS vs AdamW | Response RMS vs AdamW | Response cosine with AdamW |
|---|---:|---:|---:|---:|---:|
| AdamW | 474 | 0.309 | 1× | 100% | 1 |
| IAM | 214 | −0.004 | 4.32× | 3.09% | 0.0009 |
| IAM + momentum | 254 | 0.459 | 20.07× | 13.75% | 0.0020 |
| IAM ×8 | 187 | 0.0001 | 28.23× | 20.94% | 0.0021 |
| IAM ×8 + momentum | 314 | 0.522 | 138.20× | 87.63% | 0.0082 |

Momentum changed the intended behavior. Its updates aligned with prior displacement on sampled weight rows, and its final displacement changed responses about 4.45 times as much as IAM on fixed inputs. Yet its response changes pointed almost perpendicular to AdamW's. Across the 252 hidden matrices, 189 had larger weight displacements than AdamW and only 39 had larger response changes. Measuring weight movement alone misses how much the inputs suppress it.

The cosine with prior movement uses 30 updates and a gap of one step between the two displacements. The response probe applies the weight difference from initialization to fixed inputs drawn using a separate IAM run's damped step-497 moments. It measures local changes in linear maps, with the probe inputs fixed. It cannot identify the cause of answer changes or predict a later plateau.

## Checks and data

The [native receipts](native.tsv) cover all five trainer histories and six files per trained policy. Regrading every saved answer reproduced the [development](development.tsv) and [role](roles.tsv) counts. The [training table](training.tsv) separates the first and last 16 updates. The [geometry summary](geometry.tsv) combines four runs. Per-matrix products are available for [IAM](../development-32/layers.tsv), [momentum](layers.tsv), [scaling](../scale-32/layers.tsv) and [both](../momentum-at-8x/layers.tsv).

From the repository root, recompute the [factorial](factorial.tsv), [paired](pairs.tsv) and [base cohort](by-base-outcome.tsv) tables from the [question-level rewards](rewards.tsv).

```sh
PYTHONPATH=. python experiments/results/iam-extension/factorial-32/check.py
```
