# What changed over the first 100 GRPO updates?

**AdamW's early lead persisted after most IAM answers became scorable.** During updates 56–100 of Qwen3-8B-Base on Knights and Knaves, at least 83% of IAM samples supplied a complete role assignment. Among scorable samples, IAM got 24.77–25.05% right and AdamW got 60.04–67.68% right. These are on-policy training samples. See the [paired held-out results](../../8b-kk/README.md).

## Are longer generations enough to explain the difference?

AdamW used 23.93 million generated tokens over 100 updates, compared with 17.06 million for Input-Aware Muon (IAM). Look at the last AdamW update within IAM's token budget. **By update 76 AdamW had generated at least 6,867 correct answers in 16.93 million tokens. IAM had at most 4,278 correct answers in 17.06 million tokens by update 100.** AdamW's lead survives this budget check. The count includes repeated samples of each prompt. This comparison cannot measure generalization, unique puzzles solved or wall-clock efficiency.

![Cumulative correct training samples versus generated tokens, using the upper bound for IAM and lower bound for AdamW.](token-bounds-100.svg)

| Updates | Optimizer | Correct / all | Scorable / all | Correct / scorable |
|---|---|---:|---:|---:|
| 1–55 | IAM | 11.78–13.27% | 32.22–59.37% | 19.85–41.19% |
| 1–55 | AdamW | 30.36–30.71% | 84.03–90.49% | 33.55–36.55% |
| 56–100 | IAM | 20.87–20.91% | 83.46–84.25% | 24.77–25.05% |
| 56–100 | AdamW | 54.52–55.04% | 81.33–90.81% | 60.04–67.68% |
| 1–100 | IAM | 15.87–16.71% | 55.28–70.57% | 22.49–30.23% |
| 1–100 | AdamW | 41.23–41.66% | 82.81–90.63% | 45.49–50.31% |

Each policy generated 256 answers per update, including eight samples per prompt. The prompt token totals matched at all 100 steps. The policies generated their own continuations, and the scorable subsets can differ in difficulty. The later window begins after the 55-step prefix used for RELEX.

**How to read the ranges.** We enumerated every integer histogram of the four [Logic-RL rewards](../../../knights_knaves_training_accuracy.py) consistent with the mean and sample standard deviation at each step. A score of +3 requires the entire assignment to be correct. The bounds describe ambiguity in the logs. They do not quantify variation over prompts or training seeds. In each window the minimum correct count and maximum scorable count occur together, as do the opposite extremes. We verified both endpoints by combining the feasible pairs over updates. The scorer allows a missing closing `</think>` tag before `<answer>`. The strict check accepted zero responses across the [18 IAM evaluation settings](../../8b-kk/README.md).

[Counts by window](counts-100.tsv) · [IAM updates](../../8b-kk/iam/training-updates.tsv) · [AdamW updates](adamw-updates-100.tsv) · [Cumulative counts](token-bounds-100.tsv)

## What happened to the difference in layer movement?

The ratio of net AdamW to IAM layer-output displacement fell from **37.05× at step 32 to 19.26× at step 100**. Over that span, the distance from the base grew 2.41× for IAM and 1.25× for AdamW. Their response directions remained almost perpendicular.

| Net change from initialization | IAM RMS | AdamW RMS | AdamW / IAM | Cosine | Matrices larger for AdamW |
|---|---:|---:|---:|---:|---:|
| [Step 32](cross-32.json) | 0.00008671 | 0.003212 | 37.05× | 0.00177 | 240/252 |
| [Step 100](cross-100.json) | 0.00020926 | 0.004030 | 19.26× | 0.00263 | 238/252 |

We replayed both BF16 policy displacements on identical Gaussian probes from the damped IAM step-497 input factors, 128 probes per matrix. The median step-100 ratio across matrices was 7.12×. The final MLP down projection accounted for 35.46% of AdamW's squared response. Dropping it still gave 15.47×. Every IAM matrix's RMS agreed with the independently saved [response products](../../8b-kk/iam/response-grams.json) to within 10⁻⁸ relative error. This measures local layer outputs on common inputs. It does not estimate a multiplier for logits, learning rate or reward.

## Do initially quiet directions become more active?

In the first attention query, IAM allocated 80.85% of its squared weight change to the bottom half of the step-33 input spectrum, compared with 46.95% for AdamW. On step-497 inputs, that component's RMS was **111× larger for IAM** than for AdamW. The first query was exceptional. It contributed only 0.081% of IAM's squared response across the network on the damped probes.

We held each optimizer's first 100 query updates fixed and changed the inputs. Both saw the same retokenized IAM answers to 498 held-out puzzles. The reference uses step-100 IAM embeddings and input normalization on step-100 text. The exact first-query calculation excludes the damping term.

| Frozen change, bottom half | Step-500 weights only | Step-500 text only | Both | Puzzles with increased response from text alone |
|---|---:|---:|---:|---:|
| IAM | 1.011× | 2.265× | 2.271× | 462/498 |
| AdamW | 1.024× | 2.274× | 2.285× | 460/498 |

The absolute responses differed sharply, yet the relative increase on later answers was almost identical. This agrees with the [first 32 updates](README.md). More response to those tokens alone cannot show that the updates helped solve puzzles. In the [single-layer removal test](../README.md#testing-whether-the-directions-helped-solve-puzzles), removing IAM's early bottom-half component at step 500 changed the count from 309 to 311 correct answers. The same test on AdamW changed the count from 478 to 476. The paired change over training was inconclusive for both optimizers.

[Fixed inputs and exact training responses](fixed-100.tsv) · [Per-puzzle and token-frequency checks](mix-100.tsv)

## Reproduction

We used one seed and a constant learning rate of 0.00001. Both 8B runs use four H100s and transfer optimizer state between host and GPU. Some AdamW snapshots from steps 15–28 use shared storage. We make no timing comparison here. The original early IAM metric archive was unavailable for the AdamW control. We used the [recovered query subspaces](../README.md#recovering-the-same-input-directions-for-the-adamw-control). Agreement with IAM's original step-497 query energies was within 10⁻⁸, and the two independent text calculations agreed within 10⁻¹² relative error.

Use the [same paths and evaluation settings](README.md#reproduce) and the original step-100 BF16 policies. The model.safetensors SHA-256 digests were `7837a25ca5103a80d81c525542eb387c503408027e23c98113451b32dfdbd962` for IAM and `2229f79d804d6e2dac800f253f3e71546550a945805805b315185999ca44af8f` for AdamW.

```bash
A100="$ADAMW/trajectory/global_step_100"
python -m experiments.query_ablation.fixed_inputs "$IAM" "$ADAMW" "$I32" "$I33" "$I100" "$BASES" "$EVALS" fixed-100.tsv --ends 100
python -m experiments.query_ablation.text_mix "$IAM/base_model" "$EVALS" "$BASES" mix-100.tsv \
    --policy iam100 "$I100" --policy adamw100 "$A100" --representations "$I100" "$IAM/trajectory/global_step_500"
python -m experiments.first_step_metric --iam "$IAM" --adamw "$ADAMW" --probes 128 --seed 1 \
    --iam-weights "$I100" --adamw-weights "$A100" --metric-checkpoint "$IAM/resume/checkpoint-500" --output cross-100.json
```

For the figure, cumulatively sum generated tokens and the upper IAM or lower AdamW correct counts in each update table, beginning at zero. Each point represents a completed optimizer update. Run Kuva in this directory.

```bash
kuva line token-bounds-100.tsv --header --x million_tokens --y correct --color-by bound --stroke-width 2.6 --legend --width 880 --height 430 --palette wong --x-min 0 --x-max 24 --y-min 0 --y-max 11000 --x-label 'Generated training tokens (millions)' --y-label 'Cumulative correct samples' --title 'Correct Knights and Knaves answers during 8B training' --subtitle 'First 100 updates. Each curve uses the compatible count most favorable to IAM.' --na-strategy error -o token-bounds-100.svg
```
