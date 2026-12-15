# Does IAM still get a useful reward comparison?

**On 8B, the sampled answers still give GRPO many chances to compare a correct solution with a wrong one. On 4B, rewards often differ even when every attempt fails.** We took all eight completions for each training prompt as a group and asked what the observed reward statistics prove about those groups.

## Matched updates 301–450

Each run processed 4,800 prompt groups and 38,400 completions. A mixed group has at least two reward values. A fully scorable mixed group contains both correct and wrong role assignments, with a complete assignment on every attempt.

| Model | Optimizer | Correct completions | Mixed groups | Fully scorable mixed groups, minimum | Mixed groups without a solution, minimum |
|---|---|---:|---:|---:|---:|
| 8B | IAM | 48.14–48.27% | 4,012 | 2,565 | 0 |
| 8B | AdamW | 92.54% | 1,415 | 335 | 0 |
| 4B | IAM | 3.10–3.13% | 4,752 | 0 | 3,552 |
| 4B | AdamW | 12.47–13.49% | 3,448 | 140 | 61 |

The two rightmost columns are conservative lower bounds. A zero means the logs cannot guarantee any such groups.

**8B IAM had at least 2,565 fully scorable mixed groups. AdamW had only 1,415 mixed groups of any kind.** AdamW had already solved all eight attempts on at least 3,277 groups. GRPO subtracts the group mean, so those repeated successes contribute zero within-group advantage. In this window, IAM received more within-prompt comparisons between correct and incorrect assignments despite its lower solve rate. The counts leave open how difficult the remaining prompts are and what the optimizer does with the gradients.

For **4B IAM**, at least 3,552 groups had different rewards with no correct answer. The policy could earn a higher reward by returning a complete assignment even when it assigned the roles incorrectly. Counting every group with reward variation as evidence of successful reasoning would overstate what the model experienced.

## What changes beyond 500?

| IAM window | Correct completions | Groups | Mixed | Fully scorable mixed, minimum | Mixed without a solution, minimum |
|---|---:|---:|---:|---:|---:|
| 8B, 501–575 | 65.76% | 2,400 | 1,798 | 1,065 | 0 |
| 4B, 401–500 | 3.76–4.27% | 3,200 | 3,191 | 0 | 2,099 |
| 4B, 501–600 | 4.39–6.27% | 3,200 | 3,186 | 0 | 1,582 |

The 4B count rose from 962–1,092 to 1,124–1,604 correct completions out of 25,600 in each block. Even the lowest compatible count in the later block exceeds the highest earlier count by 32. These blocks use different draws of training prompts. The bounds express uncertainty from reconstructing counts, with no adjustment for sampling or seed variation. The eventual ceiling still needs to be measured on the same held-out puzzles.

## How to check the bounds

1. The [grader](../../../../relex_replication/envs.py) gives +3 for a correct solution, −0.5 for a complete wrong assignment, −1 for a missing assignment and −3 for invalid format. We use the same relaxed Logic-RL scoring as training.
2. From the [logged moments](moments.tsv), recover every integer histogram compatible with the reward mean and sample standard deviation. Keep only those consistent with the count of uniform groups using the [group constraints](../../../knights_knaves_groups.py). Each step has 32 groups of eight and uses group reward scaling.
3. Start with the number of mixed groups. Subtract the maximum possible number of unscorable completions. Even if each spoiled a separate mixed group, every remaining mixed group must contain both a correct and a wrong assignment.
4. Separately, subtract from the mixed group count the maximum number of correct completions available outside all-correct groups. Each such completion can provide a solution to at most one group. Clip both lower bounds at zero for each update, then sum across updates.

Run `PYTHONPATH=. python experiments/results/iam-extension/reward-groups/report.py` from the repository root to reproduce the [50-update blocks](groups.tsv), with a final 25-update block for 8B IAM. We checked the prompt token totals against the planned training order and the [native histories](sources.tsv) against the retained logs. The 4B comparison uses the fresh IAM run and historical AdamW. The 8B control uses only the replay after the step-250 restart for the rows shown here. The [earlier AdamW suffix](../../8b-kk/groups-300/) belongs to the interrupted run. No training settings changed for this analysis.
