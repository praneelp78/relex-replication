# Is 4B Input-Aware Muon still improving at 1,000 updates?

The fresh 4B policy solved **93 of 498 puzzles (18.67%)** at update 1,000, its highest score in this window. At 500 it solved 76 (15.26%). Both evaluations used greedy decoding on the same Knights and Knaves puzzles.

![Greedy solves by IAM checkpoint with a fixed reference at AdamW’s 500-update score](solves.png)

| IAM update | Correct | New vs 500 | Lost vs 500 | Also solved by AdamW at 500 | Cumulative H100-hours |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 76 | 0 | 0 | 45 | 47.05 |
| 600 | 79 | 7 | 4 | 48 | 55.18 |
| 700 | 78 | 13 | 11 | 52 | 62.76 |
| 800 | 80 | 18 | 14 | 56 | 70.06 |
| 900 | 83 | 21 | 14 | 60 | 77.19 |
| 1,000 | 93 | 30 | 13 | 70 | 83.71 |

**A flat stretch can end in another gain.** From 500 through 800, every checkpoint was within four solves of 500. The last 100 updates alone produced 13 gains and 3 losses. Of those 13 gains, 11 were first observed in this window and two were regained. Of the previous 83 solves, 80 survived. A rule based on two flat intervals and one more in-band check could have stopped this run at 800. A plateau under that rule is a practical stopping point and leaves open the possibility of later gains.

**Which puzzles changed?** Of the 30 additions since 500, historical AdamW had already solved 27 at 500. Of the 13 losses, 11 were puzzles AdamW had missed. IAM therefore moved closer to AdamW in the set of solved puzzles. Across all six IAM checkpoints, 59 answers stayed correct throughout. These comparisons describe behavioral overlap. They cannot identify a common minimum in weight space.

**How much was formatting?** On the 497 puzzles with complete role assignments at both endpoints, IAM gained 29 and lost 13. The remaining gain came on the one previously unscorable response. At 1,000, every response used at most 128 tokens and 332 shared one short prefix before the answer. Shuffling predictions among puzzles of the same size gives an expected 26.77 correct versus the observed 93. This shows puzzle-specific information in the assignments. The responses give little evidence about how the model reasoned.

The benchmark allows a missing closing `</think>` immediately before the answer. **Zero responses passed the strict structure check** across these six IAM evaluations or the AdamW reference. All solve counts above use the relaxed grader.

## Comparison and cost

The change from 500 to 1,000 was **+3.41 percentage points** (paired 95% interval +0.85 to +5.98). The historical AdamW run solved 101 at 500 (20.28%). At 1,000 IAM solved 23 puzzles that AdamW missed and missed 31 that AdamW solved. The difference was −1.61 points (paired 95% interval −4.50 to +1.29). This comparison does not establish superiority or equivalence. The intervals describe variation across paired puzzles, with one training seed and repeated looks at the same evaluation set.

The extra 500 updates cost 36.66 H100-hours and 128,000 sampled completions. IAM used 83.71 H100-hours and 256,000 completions in total, versus 26.90 H100-hours and 128,000 completions for the historical AdamW reference. The horizontal line shows that one reference score. We have no later 4B AdamW observation here. The [first 500 updates](../4b-first-500/) describe the timing convention. In the second half, mean sampled response length fell to 287 tokens from 737 in the first half. Useful MFU fell from 2.93% to 2.09% even as updates got faster.

## Checks and source tables

The fresh Qwen3-4B-Base run used four H100s, seed 1, G = 8, LR = 1e-6 and 256 completions per update. The complete trainer history matched all 1,000 updates and planned prompt token totals. Its first 500 rows matched the published fresh run. The step-1,000 trainer state has SHA-256 `0bcbad123e4e0777ef56a46575d17b89b19e4df8d6b66c6cacf298185d1ccb1c`. All six policy files matched the evaluation hashes. The final native and exported weights both have SHA-256 `81d9af7ad9870d5925b82d24ca5a4fbdf29c0838d35250df6d2e36375c12f252`.

- [Per-puzzle correctness](outcomes.tsv), [changes from 500](against-500.tsv), [comparison with AdamW](against-old-aw.tsv) and [consecutive transitions by puzzle size](transitions.tsv)
- [Role and format checks](role-checks.tsv), [training costs](costs.tsv) and [plot data](plot.tsv)
- [Paired regrading](../../../iam_extension/compare.py), [retention](../../../iam_extension/retention.py) and [role checks](../../../iam_extension/repair_readout.py)

To redraw the figure with Kuva 0.6.0 from this directory, run

```bash
kuva line plot.tsv --x step --y correct --color-by policy --legend --palette category10 --stroke-width 3 \
    --title "4B IAM gained 17 solves over 500 more updates" \
    --subtitle "Greedy answers on 498 Knights and Knaves puzzles using the relaxed Logic-RL grader" \
    --width 880 --height 460 --x-label "IAM training updates" --y-label "Puzzles solved" \
    --x-min 500 --x-max 1000 --x-tick-step 100 --y-min 70 --y-max 105 --y-tick-step 5 \
    --na-strategy error -o solves.png
```
