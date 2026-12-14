# How often did GRPO training samples solve the puzzle?

**Input-Aware Muon learned on Knights and Knaves. AdamW learned faster at 4B.** In the first 100 updates, 503 of Input-Aware Muon's 25,600 completions gave the correct full assignment of knights and knaves. In the final 100 updates, 949–1,069 did. AdamW rose from 713–758 to 3,555–3,675 at the same rollout budget. Even the closest compatible counts leave AdamW ahead by 2,486 correct completions, or 9.71 percentage points, in the final block. Each policy used Qwen3-4B-Base, one seed, a constant learning rate of 0.000001, and eight completions for each of 32 prompts per update. [Run settings and held-out results](../4b-kk/README.md)

| GRPO updates | Input-Aware Muon correct | AdamW correct | Minimum AdamW lead |
|---|---:|---:|---:|
| 1–100 | 1.96% | 2.79–2.96% | 0.82 points |
| 101–200 | 2.05% | 6.07–7.98% | 4.01 points |
| 201–300 | 2.34% | 9.55–11.64% | 7.21 points |
| 301–400 | 2.88% | 11.92–13.09% | 9.04 points |
| 401–500 | 3.71–4.18% | 13.89–14.36% | 9.71 points |

![Minimum AdamW advantage in the fraction of sampled training completions solving the puzzle over five consecutive 100-update blocks](minimum-lead.svg)

The final block took 14.16 H100-hours for Input-Aware Muon and 4.91 for AdamW. That gives 67–76 and 725–749 fully correct completions per H100-hour, respectively. AdamW generated 2.60 million tokens in this block and Input-Aware Muon generated 14.84 million. Throughput here includes the policies' different response lengths and the cost of the optimizer implementation. [Input-Aware Muon timing](../4b-kk/iam/training-blocks.tsv) · [AdamW timing](../4b-kk/adamw/training-blocks.tsv)

### 8B training through update 500

Input-Aware Muon on Qwen3-8B-Base went from **213–243 correct training completions out of 2,560 (8.32–9.49%)** over updates 1–10 to **585 out of 2,560 (22.85%)** over updates 101–110. Across the final 100 updates, **14,699–14,759 of 25,600 completions (57.42–57.65%)** gave the correct full assignment. Late gains occurred even as fewer responses were scorable. These are different on-policy rollout batches at a learning rate of 0.00001. On the 498 held-out puzzles, exact assignments under the same relaxed grader rose from 104 at the base to 310 at update 500. The matched 8B AdamW run is pending. [Counts and denominators](blocks.tsv) · [8B dynamics, cost and audit](../8b-kk/README.md)

### How the bounds work

The training reward has four values. An invalid response format earns −3, a valid format with a missing or unparseable assignment earns −1, a parsed but wrong assignment earns −0.5, and the full correct assignment earns +3. A completion counts as correct here when it earns +3 under the replication's scorer, including its documented handling of a missing closing think tag. Each sample counts separately. [Reward function](../../../relex_replication/_vendor/logic_rl/kk.py) · [Training and evaluation wrapper](../../../relex_replication/envs.py)

TRL 1.13.0 gathers the rewards across ranks and records the mean and sample standard deviation for each batch. These runs logged every update, with one generation batch of 256 completions per update. Doubling the four reward values gives integers. From the two logged moments we recover their sum and sum of squares, then enumerate all nonnegative integer counts consistent with both and the batch size. For each block, we sum the smallest and largest possible correct counts from its updates. The ranges express ambiguity in the recorded moments. Variation across training seeds would require separate measurements. [Logged moments](moments.tsv) · [Calculation](../../knights_knaves_training_accuracy.py)

For verification we independently enumerated all 2,862,209 four-bin histograms of size 256. Both the correct counts and the scorable counts (correct plus parsed but wrong) agreed for all 1,474 distinct moment pairs across 1,500 updates. The greatest distance from the reconstructed sum of squares to the nearest integer was below 0.000574. In a separate check on 84 windows of 256 individually scored held-out completions, every directly counted correct total fell within the reconstructed bounds. The native histories also agreed with the per-update means and standard deviations in the console logs at their printed precision.

To reproduce the table and graph from the included moments, run this command from the repository root.

```sh
python -m experiments.knights_knaves_training_accuracy experiments/results/kk-training-accuracy --plot
```

The source trainer-state SHA-256 digests are `8d6c7820f085ea7e04c8b3a3b120ac0a01ad1ff5175fd13955f39626d0b8b67d` for 4B Input-Aware Muon, `923ddaa2d311d38b825a1a926b3b06898b2bdbc8d5fa453fdb65666268257d28` for 4B AdamW, and `b074d4e0bcaa788053ebc2428eab20562906f999c84ded00911a5dba1e80ecd5` for 8B Input-Aware Muon through update 500.
