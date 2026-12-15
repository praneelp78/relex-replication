# How often did every sample solve the puzzle?

**AdamW solved all eight attempts for at least 520 of 1,600 training prompts during updates 151–200. Input-Aware Muon (IAM) did so for at most 277.** That gives AdamW a minimum lead of 243 prompt groups, or 15.19 percentage points. Even the most favorable grouping of IAM's answers leaves a gap in every ten-update interval shown below.

![The lower bound for AdamW exceeds the upper bound for IAM in all five ten-update intervals.](bounds.svg)

Both runs used Qwen3-8B-Base on Knights and Knaves with a constant learning rate of 0.00001, 32 prompts per update and eight samples per prompt. We verified the same prompt token totals at each of the first 200 updates. Each policy sampled its own continuations. The comparison uses one seed and the original IAM run through step 500. It excludes the later speed experiments. **These results measure training behavior.** The matched held-out AdamW evaluations are pending.

## Why the difference matters for GRPO

GRPO learns from differences in reward among samples of the same prompt. Eight equally rewarded attempts give no within-group advantage. That can happen when all eight answers are wrong or when all eight are right. We can distinguish some of those cases from the logs.

During updates 151–200, **IAM had more prompts with differing rewards** (1,298 versus 923). Yet it produced far fewer correct answers. At least 520 of AdamW's 677 constant-reward groups had eight correct samples. A count of zero-variance groups alone would miss how much of AdamW's apparent loss of training signal came from repeated success.

| Updates 151–200 | IAM | AdamW |
|---|---:|---:|
| Samples with a scorable assignment | 96.59% | 92.68% |
| Samples TRL marked as truncated | 0.66% | 6.80% |
| Correct answers out of 12,800 | 3,932 (30.72%) | 10,441 (81.57%) |
| Correct among scorable assignments | 31.80% | 88.01% |
| Generated tokens | 10,269,462 | 13,845,313 |
| Correct samples per million generated tokens | 383 | 754 |
| Prompt groups with eight correct samples | 0–277 | 520–677 |

IAM more often supplied a complete assignment, so missing assignments cannot explain its accuracy deficit. The scorable subsets may differ in difficulty. AdamW generated longer answers and still produced almost twice as many correct samples per generated token. That ratio counts repeated samples and omits the costs of processing prompts and updating the model.

The pattern also holds across **all of updates 101–200**. IAM gave 7,442 correct answers in 25,600 samples (29.07%) and AdamW gave 19,530 (76.29%). IAM's later training accuracy rose to 59.75–59.95% in updates 451–500, on a different set of prompt groups. Whether extra IAM updates improve the [310/498 held-out result](../README.md) remains open.

## What the logs identify

The [relaxed grader](../../../../relex_replication/envs.py) allows a missing closing `</think>` before `<answer>`. It gives +3 for an entirely correct assignment, −0.5 for a wrong assignment, −1 for a missing assignment with valid format and −3 for invalid format. The original strict format check accepted zero answers in the [IAM held-out grid](../iam/grid-format.tsv). We cannot reconstruct strict training scores from aggregate rewards.

For each step we enumerate every integer reward histogram consistent with the logged mean and sample standard deviation. At updates 101–200 these identify unique counts in both arms. We also know the number of groups with a single reward from TRL's `frac_reward_zero_std` with group scaling. A group with mixed rewards can include at most seven copies of any one reward. For example, with 20 mixed groups, at most 140 correct answers can belong to them. Any additional correct answers must come from groups with eight successes.

We enforce that capacity and the observed number of uniform groups across **all four** rewards. The capacity condition suffices because we can distribute remaining samples cyclically across mixed groups, one reward category at a time. Each group ends with eight samples and at most seven of any one category. We then sum the smallest and largest feasible all-correct counts per update. The ranges capture missing group information in the logs. They do not estimate uncertainty across seeds or puzzles.

[Logged moments](moments.tsv) · [50-update blocks](blocks.tsv) · [Chart data](bounds.tsv) · [Counting code](../../../knights_knaves_training_accuracy.py) · [Exhaustive small examples](../../../../tests/test_knights_knaves_groups.py)

Run from the checkout with Kuva 0.6.0 for the figure.

```sh
d=experiments/results/8b-kk/groups-200
python -m experiments.knights_knaves_groups "$d/moments.tsv" "$d/blocks.tsv"
PYTHONPATH=. python "$d/plot.py" "$d/bounds.svg"
```
