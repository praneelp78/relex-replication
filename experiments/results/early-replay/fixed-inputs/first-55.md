# Why do IAM updates add up to less movement?

**From updates 33 to 55, Input-Aware Muon (IAM) made the larger individual change on 21 of 23 updates. Yet AdamW had moved 25.68 times as far from the base model by update 55.** Two things happened in this Qwen3-8B-Base run on Knights and Knaves. AdamW took much larger steps at the start, and its later steps tended to reinforce the direction it had already taken. IAM's later steps partly cancelled earlier movement.

We measured how each saved update changed the outputs of 252 hidden linear maps on the same synthetic inputs. We used IAM's damped activation second moments from update 497 to give the inputs the scale and directions of late training. This measures how much the linear maps changed in that geometry. It does not tell us whether any particular direction helped solve puzzles.

## When did the step sizes cross?

AdamW's first step produced 80.37 times as much root mean square (RMS) change as IAM's. AdamW was larger on every one of the first 32 updates. The first crossover was at update 33. During updates 33–55, the RMS step size was 62.68 millionths for IAM and 56.20 millionths for AdamW. The chart uses a logarithmic scale.

![The single-step response of IAM rises from 9 to 73 millionths while AdamW falls from 746 to 58 millionths.](sizes-55.svg)

Over the same 23 updates each optimizer sampled 5,888 answers. IAM got **860–940** right (14.61–15.96%) and AdamW got **2,261–2,291** right (38.40–38.91%). Those are [bounds from logged training reward moments](counts-100.tsv) under the Logic-RL scorer, which allows a missing closing `</think>` tag. The strict format checker accepted zero responses in the [original IAM evaluation grid](../../8b-kk/README.md). The policies generated different answers of different lengths, with 3.80 million generated tokens for IAM and 5.43 million for AdamW in this window. These counts describe on-policy samples, and the [first 100 updates](first-100.md) include a separate comparison at similar token budgets.

## Did steps keep reinforcing each other?

We compared each update with the displacement from the base through two steps earlier. For example, we compared the change from 54 to 55 with the change from 0 to 53. This leaves a gap because adjacent updates share a rounded BF16 checkpoint with opposite signs, which can create artificial anticorrelation.

Across **all 53** such comparisons, IAM's cosine was negative (mean −0.075) and AdamW's was positive (mean +0.310). In the final 23 comparisons those means were −0.080 and +0.164. A negative cosine means that one component of the update works against earlier movement. IAM's total distance from the base still grew at every step.

![Cosines to the earlier displacement stay below zero for IAM and above zero for AdamW.](alignment-55.svg)

The comparison uses each optimizer's own history. The two cumulative displacements were almost orthogonal to each other at step 55 (cosine 0.0023). Larger net movement by itself cannot establish better learning or a causal explanation for the reward difference.

## How much came from size and how much from direction?

For a window of equal length in both runs, the ratio of net distances equals the ratio of RMS step sizes times the ratio of the following quantity.

$$
A = \frac{\left\|\sum_t d_t\right\|}{\sqrt{\sum_t \|d_t\|^2}}
$$

Here $d_t$ concatenates the changes in the linear maps' outputs on the fixed inputs. Orthogonal steps give $A=1$. Reinforcement raises it, while cancellation lowers it. At 55 updates IAM had $A=0.372$ and AdamW had $A=2.748$.

| Updates included | AdamW / IAM RMS step size | AdamW / IAM accumulation factor $A$ | AdamW / IAM net distance |
|---|---:|---:|---:|
| 1–32 | 6.10× | 6.08× | 37.05× |
| 1–55 | 3.47× | 7.40× | 25.68× |
| 2–55 | 2.79× | 8.29× | 23.16× |

The first AdamW step accounts for 35.3% of its summed squared step sizes. Subtracting the first update from each measured path leaves a 23.16× gap. This arithmetic check keeps the rest of the observed updates fixed. Training from a different first step could change the entire trajectory.

For another check, expand $A^2$ into one plus the normalized cross terms. Adjacent pairs contribute −0.600 for IAM and +1.213 for AdamW. All other pairs contribute −0.262 and +5.337 respectively. The difference persists beyond neighboring rounded checkpoints. These are measurements of the deployed BF16 policies, including rounding effects. Both runs use host memory for some state, and this calculation makes no timing comparison.

## Scope and reproducibility

Both runs used one seed, a learning rate of 0.00001 and 256 completions per GRPO update. The analysis includes all 252 hidden matrices and excludes embeddings, the output head and normalization. We applied the same 128 Gaussian probes per matrix to every checkpoint in both runs, transformed by the saved IAM Cholesky factors. RMS averages over the probe columns and 1,400,832 output coordinates. Fixing IAM's metric removes changes of scale between checkpoints but gives an asymmetric view of AdamW. This is a local linear measurement at each layer, without propagating changes through the full network.

Splitting the probes into halves gave net ratios of 25.682× and 25.677×. Both halves reproduced the signs in all 53 comparisons, and IAM was larger in 21 and 22 of the last 23 individual updates respectively. This checks numerical sensitivity to the probes. There is only one training seed, and the 53 comparisons share training history.

The [paired inner products](paired-55.jsonl) were measured with [early_response_path.py](../../../early_response_path.py). Their SHA-256 is `ad6f2c86a9884e63f6c3a697657204ca8d69ff7b51f1b5b9234bbf4dea2bebb2`. We checked the overlapping blocks and the [independent step 32](cross-32.json) and [step 33](cross-33.json) measurements. The [full table](response-55.tsv) uses half 0 for the pooled probes and halves 1 and 2 for the split. Start 0 includes the first step and start 1 omits it. NA marks undefined cosines before there is a prior displacement. To regenerate the numbers in a new file and render the figures with Kuva 0.6.0, run these commands from the repository root.

```bash
d=experiments/results/early-replay/fixed-inputs
python -m experiments.summarize_response_path "$d/paired-55.jsonl" /tmp/response-55.tsv --end 55
cmp "$d/response-55.tsv" /tmp/response-55.tsv
python "$d/plot_response.py"
```
