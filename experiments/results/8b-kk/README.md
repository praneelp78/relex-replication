# IAM and AdamW on 8B Knights and Knaves

**AdamW reached a plateau near 96% on the 498 held-out puzzles.** It solved 478 at both 500 and 600 updates, 475 at 700 and 476 at 710. Input-Aware Muon (IAM) solved 310 at 500 (62.25%), up 47 from 400. Its later evaluations are still outstanding. AdamW’s lead peaked at 251 puzzles at update 300 and narrowed to 168 at 500.

**Projecting directly from the first 55 updates to 500 reversed the ranking.** Ordinary RELEX produced 157 solves with IAM and 55 with AdamW. IAM gained just nine over stopping at 55. AdamW lost 160. The main difference was how much damage the long projection did to AdamW.

![On 498 puzzles, continuing GRPO outperforms extrapolation at every target for each optimizer. The projection curves cross between 300 and 400.](projection-comparison.svg)

| Update | IAM trained | AdamW trained | IAM projected | AdamW projected |
|---:|---:|---:|---:|---:|
| 55 | 148 | 215 | — | — |
| 100 | 157 | 322 | 141 | 190 |
| 200 | 185 | 423 | 141 | 202 |
| 300 | 200 | 451 | 139 | 174 |
| 400 | 263 | 466 | 145 | 126 |
| 500 | 310 | 478 | 157 | 55 |

Each column counts exact assignments under the relaxed Logic-RL grader. We evaluated one greedy answer per puzzle and setting. The grader allows a missing closing `</think>` tag if inserting it before `<answer>` restores the required structure. **Zero of 17,928 responses passed the original strict tag check.** We regraded all 18 settings per optimizer and checked all 17 non-base repair reports per arm. The two greedy base evaluations differed (104 for IAM, 99 for AdamW) despite the same recorded weights. All intervals below describe variation across matched puzzles in this single seed. They exclude training and decoding variability.

[Scoring code](../../../relex_replication/envs.py) · [IAM grader checks](iam/grid-format.tsv) · [AdamW grader checks](adamw/grid-format.tsv) · [All 18 paired results](paired-grid.tsv) · [Comparison code](../../knights_knaves_comparison.py)

## Did either run level off?

Through step 500, AdamW showed diminishing returns. Across the three 100-update intervals from 200 to 500, AdamW gained 28, 15 and 12 solves. IAM gained 15, 63 and 47. From 400 to 500, AdamW fixed 26 puzzles and lost 14 (+2.41 percentage points, paired 95% interval −0.07 to +4.89). IAM fixed 106 and lost 59 (+9.44 points, +4.45 to +14.43).

On the **same 396 puzzles** with scorable role assignments from both models at all three late checkpoints, AdamW solved 392, 387 and 389 at steps 300, 400 and 500. IAM solved 189, 243 and 273. This subset favors puzzles that both models could already answer in the required format. It helps explain AdamW’s smaller late gains and cannot establish an optimizer limit. [Matched outcomes and intervals](common-300-500.tsv)

For the continuation, we use the full 498 puzzles. We flag a possible plateau when two consecutive 100-update checkpoints are each within five solves of the best score preceding those two checkpoints. We require another score at least ten optimizer updates later in the same band. A drop of more than five from the observed peak triggers a regression check. This is a practical stopping rule on one benchmark. Monitoring these scores to decide training duration makes subsequent results exploratory. [Stopping rule and regrading code](../../iam_extension/ceiling.py)

**AdamW met the rule at 710, so we stopped that arm.** The next 210 updates after 500 used 53,760 additional sampled completions. The training clock recorded 22.52 H100-hours through the last update, excluding startup, the final save and evaluation. We verified that the first 500 history entries matched the parent, the exported policies matched their native checkpoints, and the entire 710 recovery copy matched the training files byte for byte.

| AdamW step | Solved | Accuracy | Gained since 500 | Lost since 500 | Hit token cap |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 478 | 95.98% | — | — | 9 |
| 600 | 478 | 95.98% | 13 | 13 | 14 |
| 700 | 475 | 95.38% | 14 | 17 | 10 |
| 710 | 476 | 95.58% | 13 | 15 | 10 |

The 500-to-710 change was −0.40 percentage points (paired 95% interval −2.49 to +1.68). The flat total hides changes in which puzzles the policy solved. Of 498 puzzles, 443 were correct at all four checkpoints, 52 switched between correct and incorrect at least once, and only three were missed every time. Those three all involved seven people. Nine of their twelve responses reached the 2,048-token limit.

At 710, ten errors were truncated and twelve were complete but logically wrong. Eleven of those twelve assignments violated exactly one speaker’s statement. Every credited answer matched the gold role lines after ignoring numbering and order. The original strict tag parser still accepted zero responses. The measured plateau applies to the relaxed benchmark with this decoding and length budget.

[Paired comparisons with step 500](adamw/continuation-vs-500.tsv) · [Consecutive changes](adamw/continuation-changes.tsv) · [Statement checks](adamw/continuation-logic.tsv) · [Four-checkpoint patterns](adamw/continuation-patterns.tsv) (C correct, T truncated, W wrong assignment, I other invalid)

## What changes when we extrapolate?

- **After 500 real updates**, AdamW solved 175 puzzles IAM missed and IAM solved seven that AdamW missed. The gap was 33.73 percentage points (paired 95% interval 29.32 to 38.15). Among the 472 puzzles where both supplied complete role assignments, AdamW still led by 152 solves.
- **After projecting to 500**, IAM solved 123 that AdamW missed and AdamW solved 21 that IAM missed. IAM led by 20.48 points (16.11 to 24.85). Relative to each model at 55, the change favored IAM by 33.94 points (27.74 to 40.14), pairing all four outcomes per puzzle.
- **Why did AdamW lose 160 solves?** The projection fixed 13 errors and lost 173 correct answers. Changes in whether an assignment could be scored accounted for 113 net losses. On the 218 puzzles scorable both before and after projection it lost another 47 net. Restricting further to the 181 puzzles scorable across both optimizers at 55 and after projection, AdamW went from 85 to 45 and IAM from 59 to 64. This subset depends on the outputs and is descriptive.
- **Smaller displacements limited AdamW’s losses.** At half scale, AdamW solved 198 and IAM 147. None of the six smaller scales (0.05 through 0.5) beat either optimizer’s own update-55 score. These are observations across the grid, with no scale selected for deployment.

The projections use ordinary rank-one RELEX fitted separately to the two training trajectories. This experiment leaves open whether activation-aware extrapolation helps or whether early changes in low-variance directions contribute to later gains.

[Gap by answer completeness](gap-components.svg) · [Matched counts](matched-ordinary.tsv) · [Scale changes from 55](scale-gains.tsv) · [Projection versus training](horizon-gains.tsv) · [AdamW scale sweep](adamw/scales.tsv) · [AdamW horizons](adamw/horizons.tsv) · [AdamW grid](adamw/full-grid.tsv)

## What did the two training runs cost?

Both used Qwen3-8B-Base, seed 1, a constant learning rate of 0.00001, 32 prompts per update and eight completions per prompt. Prompt token counts matched at each accepted update. The two policies sampled their own answers.

| Through update 500 | IAM | AdamW |
|---|---:|---:|
| Accepted completions | 128,000 | 128,000 |
| Generated tokens | 107,112,921 | 135,046,567 |
| H100-hours on retained updates | 135.79 | 59.25 |
| H100-hours including discarded updates | 136.48 | 76.61 |

These clocks measure training progress on four H100s and exclude startup, idle time, final checkpoint writing and evaluation. AdamW’s retained 53,325 seconds covered 224 IAM updates. The nearest evaluated IAM checkpoints were 200 (185 solves) and 300 (200). There is no measured score at 224.

A node failure lost the original AdamW training state after update 250. Its old logs continued to 400. The comparison uses the replay from the full update-250 checkpoint and counts those original 150 discarded updates separately. We matched the replay’s exported weights at 300, 400 and 500 to evaluation digests and verified the native checkpoint at 500 against the export. The original IAM restart is detailed below. The projected policies are supported by evaluation manifests and regraded generations. Their weights were not independently rehashed.

[Time and tokens](budgets.tsv) · [Budget brackets](brackets.tsv) · [Paired checkpoint comparisons](paired-budgets.tsv) · [Recompute from the published tables](../../knights_knaves_budgets.py) · [AdamW training records](adamw/training-updates.tsv) · [IAM training records](iam/training-updates.tsv)

## IAM trajectory in detail

IAM improved from 104 to 310 correct. It fixed 229 base errors and lost 23 previously correct answers, a gain of 41.37 percentage points (paired 95% interval 36.28 to 46.45). The following sections describe IAM alone.

### Can 55 updates predict the late gains?

**The projection gained 9 solves over step 55. Continuing training gained 162.** The actual checkpoint at 55 solved 148 puzzles. At target 500, RELEX solved 157 (31.53%) and continued GRPO solved 310 (62.25%). The projection fixed 68 errors relative to step 55 and lost 59 correct answers. The resulting gain of 1.81 percentage points has a paired 95% interval of −2.63 to +6.24 points over puzzles.

![RELEX solved 139 to 157 puzzles across the five horizons, while continued GRPO rose from 157 to 310.](iam/horizons.svg)

| Target update | Continued GRPO | RELEX | RELEX minus GRPO | Paired 95% interval in points |
|---|---:|---:|---:|---:|
| 100 | 157 | 141 | −3.21 pp | −7.93 to +1.51 |
| 200 | 185 | 141 | −8.84 pp | −13.53 to −4.14 |
| 300 | 200 | 139 | −12.25 pp | −17.00 to −7.50 |
| 400 | 263 | 145 | −23.69 pp | −28.77 to −18.62 |
| 500 | 310 | 157 | −30.72 pp | −35.92 to −25.53 |

At target 500, continued training solved 187 puzzles the projection missed and the projection solved 34 that training missed. **140 of the 153 net losses occurred on the 449 puzzles with scorable assignments from both policies.** Formatting changes account for little of this gap. The projection matched the total at the actual update 100, but each solved 68 puzzles the other missed.

### Did shrinking the projection help?

The six smaller multipliers solved 114, 142, 139, 134, 145 and 147 puzzles at 0.05, 0.1, 0.15, 0.2, 0.3 and 0.5 respectively. All fell below the 148 solved by the original update-55 checkpoint. The unit multiplier was the best observed setting. These are descriptive comparisons on the same test set, with no correction for choosing among settings.

![No tested multiplier below one improved on the 55-update checkpoint.](iam/scales.svg)

All projections used the same first 55 saved policies. For each tensor, RELEX fits a rank-one direction to weight changes from the base and extrapolates its coefficient linearly. The scale sweep multiplies the projected displacement to 500. **This tests ordinary RELEX on an IAM trajectory.** Projecting in an activation-dependent metric and [removing early low-variance components](../early-replay/README.md) are separate experiments.

We regraded all answers, compared each saved repair analysis with the underlying generations, and checked that all 18 evaluation manifests recorded distinct weight fingerprints. The derived projections have no independent weight archive for a second hash check. Intervals describe paired variation over puzzles in this one run. [Full grid and hashes](iam/full-grid.tsv) · [Horizon pairs](iam/horizons.tsv) · [Scale pairs](iam/scales.tsv) · [Regrading](../../knights_knaves_grid.py) · [Analysis and plots](../../knights_knaves_horizons.py)

## Did the model improve beyond formatting?

**Yes.** On the 339 puzzles where the grader could parse both the base and final answers, the number solved rose from 99 to 229. That accounts for 130 of the 206 net additional solutions. The other 76 came from puzzles with only one scorable response across the two checkpoints.

![Scorable assignments rose quickly at the start. Between updates 300 and 500 they rose from 477 to 481 while correct answers rose from 200 to 310.](iam/held-out-counts.svg)

| GRPO update | Solved | Accuracy | Scorable | Fixed vs. base | Lost vs. base |
|---|---:|---:|---:|---:|---:|
| Base | 104 | 20.88% | 354 | — | — |
| 55 | 148 | 29.72% | 436 | 85 | 41 |
| 100 | 157 | 31.53% | 461 | 100 | 47 |
| 200 | 185 | 37.15% | 477 | 124 | 43 |
| 300 | 200 | 40.16% | 477 | 133 | 37 |
| 400 | 263 | 52.81% | 468 | 184 | 25 |
| 500 | 310 | 62.25% | 481 | 229 | 23 |

Early gains depended more on getting a complete assignment. At update 100, 37 of 53 net new solutions were on puzzles where the base returned no scorable assignment. **Between updates 300 and 500, 101 of 110 net gains came on the 462 puzzles scorable at both updates.** On those puzzles, 137 wrong answers became correct and 36 correct answers became wrong. These subsets describe the observed changes and depend on both checkpoints. [Checkpoint comparisons](iam/checkpoint-transitions.tsv) · [Base answer groups](iam/base-parsing-cohorts.tsv)

The gain extended across puzzle sizes. For puzzles with three, four, five, six and seven people, the base solved 37, 27, 19, 13 and 8 respectively. At 500 updates IAM solved 86, 71, 57, 53 and 43. The three-person set contains 98 puzzles and each other set contains 100. [Individual role assignments by puzzle](iam/puzzle-outcomes.tsv)

We generated one greedy answer per puzzle at each checkpoint with a 2,048-token output cap. We regraded every response and checked all six comparisons with the base against the saved evaluation reports. None of the 498 test prompts matched any of the 4,500 GRPO training prompts exactly, even after replacing participant names with their positions in the introduction. This check does not exclude related puzzle structures or prior exposure during pretraining. The paired intervals use the sample standard error of per-puzzle changes and do not account for training-seed variation. [Regrading](../../knights_knaves_outcomes.py) · [Paired analysis and chart](../../knights_knaves_progress.py)

## Why did exact accuracy jump after update 300?

**The number of correct role labels rose more steadily than the number of solved puzzles.** On the 258 puzzles with complete assignments at every checkpoint, the model got 47 more individual roles right between updates 200 and 300, for 10 more complete solutions. From 300 to 400, it got 40 more roles right, for 40 more complete solutions. The location of the remaining errors matters because one wrong role loses the whole puzzle. These are net changes across the same 1,214 roles. The subset selects for consistent formatting and is separate from the full test score.

![Accuracy on the same 258 puzzles. Correct individual roles rose from 69.6% to 73.5% to 76.8% between updates 200, 300 and 400. Complete solutions rose from 44.6% to 48.4% to 64.0%.](iam/role-accuracy.svg)

There was also a real improvement in individual roles. Restricting only to the 462 puzzles scorable at 300 and 500, the number of correct roles rose from 1,609 to 1,862 out of 2,300 (69.96% to 80.96%). Whole puzzles solved rose from 198 to 299 (42.86% to 64.72%). The largest puzzles contributed substantially. Across **all** six- and seven-person puzzles, the model solved 43 at 300 and 96 at 500, accounting for 53 of the 110 net additional solutions. [Fixed-set counts](iam/role-accuracy.tsv) · [Role assignments](iam/puzzle-outcomes.tsv)

## Did the update direction change abruptly?

The largest gain in test accuracy was between updates 300 and 400. **We see no comparable break in how the hidden layers moved.** On a fixed input distribution, the RMS change in layer outputs grew by about 9% relative to the previous 100 updates, while the number of additional puzzles solved went from 15 to 63. The direction cosine with the preceding interval held close to −0.35.

| Updates | Net new solutions | Hidden weight change (Frobenius norm) | Layer output RMS × 10⁴ | Weight cosine vs. previous interval | Output cosine vs. previous interval |
|---|---:|---:|---:|---:|---:|
| 0–100 | 53 | 11.62 | 2.09 | — | — |
| 100–200 | 28 | 17.05 | 3.35 | −0.006 | −0.328 |
| 200–300 | 15 | 18.16 | 4.03 | −0.007 | −0.352 |
| 300–400 | 63 | 18.27 | 4.40 | −0.008 | −0.351 |
| 400–500 | 47 | 18.31 | 4.57 | −0.008 | −0.352 |

**Weight distance can be misleading.** In the 300–400 interval, 57.36% of squared hidden weight movement came from the first attention layer’s query projection. On the input probes, that same matrix accounted for only 0.058% of total squared output change. Excluding it leaves the rest of the hidden weights moving just 0.29% farther than in 200–300. This is a local measurement and cannot establish which parameters caused the added solutions.

We measured the policy weights actually used for generation, saved in BF16. For each of the 252 hidden matrices, we applied the weight difference between two checkpoints to the same 128 Gaussian probes transformed by that matrix’s damped input factor from update 497. We pooled the 1,400,832 output coordinates per probe before taking the RMS. This measures the individual linear maps on a common, late-training distribution. It cannot tell us how the whole network’s logits moved on the rollouts at each update. Each row covers 100 updates and measures the net change between endpoints.

The two halves of the probe sample gave RMS estimates within 0.22% of one another in each interval. We checked that the rounded FP32 master matched the final hidden policy, and that the number of changed entries and relative displacement matched the original full-model audit. [Interval measurements](iam/checkpoint-movement.tsv) · [Weight products](iam/weight-grams.json) · [Probe products](iam/response-grams.json) · [Summary calculation](../../summarize_checkpoint_movement.py)

Adjacent changes include the same rounded checkpoint with opposite signs. With a 100-update gap, the cosine between movement from 0 to 200 and movement from 300 to 400 was only −0.058. The negative adjacent cosine is weak evidence for systematically undoing earlier learning. [Precision and shared-endpoint checks on the smaller MATH model](../rl-stability/README.md#does-reversal-persist-across-a-checkpoint-gap)

## Sampled training answers

The share of sampled training completions that solved the entire puzzle rose from **15.87–16.71%** in the first 100 updates to **57.42–57.65%** in the last 100. Each block contains 25,600 answers.

![The lower bound on correct assignments rose in each block, including the last two blocks when the lower bound on scorable assignments decreased.](../kk-training-accuracy/8b-training.svg)

| GRPO updates | Scorable assignments | Fully correct | Correct among scorable | Average output tokens | H100-hours |
|---|---:|---:|---:|---:|---:|
| 1–100 | 14,152–18,065 | 4,063–4,278 | 22.49–30.23% | 666 | 27.85 |
| 101–200 | 24,335 | 7,442 | 30.58% | 787 | 25.32 |
| 201–300 | 24,937 | 9,424 | 37.79% | 860 | 26.20 |
| 301–400 | 24,562–24,835 | 11,433–11,448 | 46.04–46.61% | 915 | 27.19 |
| 401–500 | 23,424–24,516 | 14,699–14,759 | 59.96–63.01% | 955 | 29.93 |

**The late gains came from better answers even as fewer responses could be scored.** From updates 201–300 to 401–500, the grader could parse at least 421 fewer full assignments, yet counted at least 5,275 more correct solutions. The fraction correct among scorable responses increased by at least 22 percentage points. Training batches and response lengths also changed.

The scorer accepts some missing closing think tags. A scorable answer earns −0.5 for an incorrect assignment or +3 for a correct one. We enumerated all integer reward counts consistent with each logged mean and sample standard deviation. The ranges reflect ambiguity in those moments. For each update the smallest compatible correct count coincides with the largest scorable count, and conversely. This makes the ratio endpoints attainable. [Bounds and grader](../kk-training-accuracy/README.md#how-the-bounds-work) · [Counts](../kk-training-accuracy/blocks.tsv) · [Training blocks](iam/training-blocks.tsv) · [Per-update data](iam/training-updates.tsv)

## IAM run and verification

Qwen3-8B-Base used seed 1, a constant learning rate of 0.00001, 32 prompts per update and eight sampled completions per prompt. Input-Aware Muon updated 252 hidden matrices with damping 0.001 and refreshed the input metric every 16 updates. AdamW updated the remaining 147 tensors. The run used four H100s, host memory for the IAM state, non-reentrant gradient checkpointing and tensor parallelism of two for generation. The [4B runs](../4b-kk/README.md) used a different learning rate, so these results cannot isolate model size.

The 500 accepted updates generated 107,112,921 tokens across 128,000 completions. The training progress clocks totalled **136.48 H100-hours**, including 623 seconds on four GPUs spent on 1,024 discarded completions. The 32 accepted updates that refreshed the input metric accounted for 64.67 H100-hours, including ordinary generation and training on those updates. Two failed startup attempts consumed an additional 898 seconds on four GPUs (1.00 H100-hour). The progress clocks exclude setup, idle time, the final checkpoint write and evaluation. [Timing calculation](../../knights_knaves_costs.py)

A preemption after update 44 required a restart at update 40. The analysis uses only the resumed trajectory after 40. At the replayed update 41, printed training metrics matched the discarded branch, but 1.39% of hidden BF16 weight entries differed. We have not established why. Every accepted update matched the corresponding native history and the console at printed precision.

All 500 updates had finite logged metrics. At update 500 all 8,190,735,360 model elements and 18,495,400,083 optimizer state elements were finite. Every activation factor had a positive diagonal. The native checkpoint, trajectory model and losslessly restored archive shared the same model SHA-256. [Final audit and source digests](iam/checkpoint-audit.json)
