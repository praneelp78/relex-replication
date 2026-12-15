# Does giving IAM more updates close the training gap?

**AdamW produced at least 41,226 correct training samples in 250 updates. Input-Aware Muon (IAM) produced at most 22,561 in 314 updates at a slightly larger token budget.** This is a cumulative comparison of the original 8B IAM run and the ongoing 8B AdamW control. It counts repeated successful samples. It cannot establish which checkpoint generalizes better or where either optimizer ultimately converges.

![Correct sampled responses at five cumulative token budgets](budgets.png)

AdamW generated longer completions, so we let IAM keep sampling until it crossed each AdamW token budget and gave it credit for the full final update. The final comparison is 84.12 million tokens for AdamW and 84.43 million for IAM. Counting only generated tokens gives IAM 333 updates and at most 24,524 correct samples against AdamW's minimum of 41,226. See [both series](budgets.tsv). Token budgets exclude the cost of optimizer computations and caching. The runs used different numbers of prompts at the same token budget.

## What happens on the same prompts?

The two runs used Qwen3-8B-Base, GRPO, learning rate 1e-5, and 32 prompts with eight samples per prompt. At each of the first 250 updates the logged prompt token totals match the seeded order. Each policy generates its own responses.

| Updates 201–250 | IAM | AdamW |
|---|---:|---:|
| Correct samples out of 12,800 | 4,416 (34.50%) | 11,141 (87.04%) |
| Scorable assignments | 12,469 | 11,989 |
| Correct among scorable assignments | 35.42% | 92.93% |
| Groups with eight correct samples out of 1,600 | 0–264 | 805–902 |
| Truncated samples | 91 | 779 |
| Generated tokens | 10,890,170 | 13,757,714 |
| Correct samples per million generated tokens | 406 | 810 |

In **each of the 50 updates**, AdamW's minimum count of groups with eight correct answers exceeded IAM's maximum. IAM supplied more scorable assignments and fewer truncated samples, so a shortage of parseable answers cannot explain its deficit. The subsets of scorable assignments can differ between policies.

IAM did improve to 59.75–59.95% correct in updates 451–500, on different training prompts. Its [held-out score](../README.md) increased from 263 to 310 of 498 between checkpoints 400 and 500. The [scale and momentum experiment](../../../iam_extension/repair.md) tests two hypotheses about the early gap separately from the longer runs.

## Evidence

We added [50 AdamW updates](adamw-201-250.tsv) to the [previous 700 update records](../groups-200/moments.tsv). The [reward method](../groups-200/README.md) enumerates compatible counts under the relaxed Logic-RL grader. The ranges are deterministic bounds from the logged reward moments and constant-reward group counts. They do not reflect uncertainty across seeds. The sampled training logs cannot recover strict formatting scores.

Recreate the [50-update blocks](blocks.tsv), cumulative comparisons and chart with Kuva 0.6.0 from the repository root.

```sh
PYTHONPATH=. python experiments/results/8b-kk/groups-250/budgets.py
```
