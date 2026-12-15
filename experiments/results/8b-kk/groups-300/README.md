# When did AdamW pass IAM's 500-update training total?

This analysis uses the original AdamW logs through 300. After a node failure, the [held-out comparison](../README.md) resumed from update 250. The two runs diverge after that checkpoint.

By update **278**, AdamW had produced at least **47,553** correct samples on the 8B Knights and Knaves training run. Input-Aware Muon (IAM) produced at most **47,351** by update 500. The first crossover lies between updates 276 and 278. This counts every correct completion, including repeats on the same puzzle.

| Comparison point | Updates | Prompt and generated tokens | Correct training completions |
| --- | ---: | ---: | ---: |
| AdamW | 278 | 93,688,387 | 47,553–47,663 |
| AdamW | 300 | 101,460,465 | 52,513–52,623 |
| IAM at equal steps | 300 | 80,173,268 | 20,929–21,144 |
| IAM reaching the AdamW 300 token budget | 372 | 101,709,107 | 28,724–28,939 |
| IAM original endpoint | 500 | 142,002,609 | 47,061–47,351 |

At comparable total tokens, the most conservative ratio is 52,513 / 28,939 = **1.81×**. Giving IAM the whole update that crosses the generated-token budget also leaves AdamW ahead. See the [cumulative counts](crossing.tsv) for both comparisons.

## What this says about continued learning

In updates 251–300 AdamW solved 11,287 of 12,800 training completions (88.18%) and IAM solved 5,008 (39.13%). Of the 1,600 prompt groups, 667 for AdamW and 1,324 for IAM had variation in reward. Uniform groups give zero within-group advantage. At least 849 of AdamW's 933 uniform groups had all eight samples correct. IAM still had many mixed groups, and its lower solve count cannot be explained by a shortage of prompts with varying reward.

This is one fixed-rate seed per optimizer. The repeated samples are drawn from different evolving policies. These training counts cannot identify a ceiling or establish which final checkpoint generalizes better. The [held-out trajectory](../../iam-extension/retention-8b/README.md) showed continuing IAM improvement through 500. Subsequent comparisons use the same 498 questions and distinguish retained, new and recovered solutions.

## Audit

The 50 new [AdamW records](adamw-251-300.tsv) come from the uninterrupted step-320 trainer state with SHA-256 `05facfffbad187c9ba056249833ff787a0f8d1790fb7a5063a4e8a7c3a99c65e`. The console, prior history and planned prompt-token totals matched through the checkpoints checked. We combined these rows with [the preceding 50](../groups-250/adamw-201-250.tsv) and the [prior 700](../groups-200/moments.tsv). Counts use the relaxed Logic-RL rewards. Their [bounds](../groups-200/README.md) reflect feasible integer counts given the reward moments and the number of uniform groups. They do not measure seed uncertainty.

Run `PYTHONPATH=. python experiments/results/8b-kk/groups-300/crossing.py` at the repository root to reproduce [the blocks](blocks.tsv) and crossover table.
