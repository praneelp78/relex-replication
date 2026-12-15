# Does the 8B optimizer comparison depend on group size and learning rate?

Start each run from the same Qwen3-8B-Base weights on Knights and Knaves.
For each row, run both IAM and AdamW at all three constant learning rates.
The reference for each optimizer is its own G = 8, LR = 1e-5 run on this split.

| Completions per prompt (G) | Prompts per update | Prompts in 50 updates | Learning rates |
| ---: | ---: | ---: | --- |
| 4 | 64 | 3,200 | 5e-6, 1e-5, 2e-5 |
| 8 | 32 | 1,600 | 5e-6, 1e-5, 2e-5 |
| 16 | 16 | 800 | 5e-6, 1e-5, 2e-5 |

Each run samples 256 completions per update, or 12,800 total. Seed 1 fixes
the prompt stream. Runs at a given G see the same prompts in the same order.
Larger groups use a shorter prefix. This measures the tradeoff between
more responses per puzzle and more distinct puzzles at fixed sample cost.
Token counts and wall time can differ.

For GRPO, identical rewards within a group give zero relative advantage.
Compare the fraction of such groups with solve rate, response length and
development accuracy. A lower fraction alone could reflect more errors.

## Selection

The [runner](group_rate.py) reuses the frozen split from [confirmation](confirmation.py).
Of 4,500 training puzzles, 320 belong to the earlier development set,
900 to this evaluation set (180 per puzzle size), and 3,280 to the fit pool.
The 498 benchmark puzzles play no part in configuration selection.

Score greedy responses at updates 25 and 50. Rank each optimizer's settings
by the number correct under the relaxed Logic-RL grader at 50. Retain ties.
Report strict results, format failures and length caps alongside this score.
Use update 25 for trajectory context only.

The report regrades every available response, checks prompt totals and
weight hashes, then counts puzzles gained and lost relative to the reference.
After all 18 final evaluations, it adds exact two-sided McNemar tests with
Holm adjustment across the 16 comparisons to the two references.
The paired intervals are unadjusted. These comparisons describe variation
across puzzles for one training seed. They cannot establish seed robustness
or the eventual performance ceiling of a setting.

Run the report with `python -m experiments.iam_extension.group_rate ROOT BASE report OUTPUT`.
The output tables are `scores.tsv` and `vs-control.tsv`. Training costs
and last-ten-update diagnostics describe the full 50 updates on both score rows.
The long-run experiment uses [independent plateau checks](ceiling.py) for
each optimizer and keeps its original configuration.
