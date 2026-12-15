# Did momentum help at the larger step size?

Adding 0.9 momentum to [IAM with eightfold hidden updates](../scale-32/) improved **training** solves from 187 to 314 out of 2,048 sampled completions. On the 320 development puzzles, it scored **51 correct versus 59**. The estimated difference of −2.50 percentage points is uncertain (paired 95% interval −7.63 to +2.63). Compared with ordinary IAM at 92 correct, the combined change lost 12.81 points (−18.43 to −7.20).

This comparison uses the same 32 updates, eight prompts per update and one training seed as the [predefined screen](../../../iam_extension/repair.md). The intervals capture puzzle sampling variation only, with no adjustment for multiple comparisons. The remaining standard-scale momentum arm is needed for the full factorial comparison. The primary long runs test the ceiling independently.

| Measurement | IAM | IAM ×8 | IAM ×8 with momentum | AdamW |
|---|---:|---:|---:|---:|
| Correct training samples | 214 | 187 | 314 | 474 |
| Median development answer length in tokens | 660.5 | 88 | 507.5 | 715.5 |
| Development answers with scorable assignments | 264 | 313 | 158 | 305 |
| Previously missed by the base, out of 240 | 50 | 32 | 34 | 77 |
| Retained from the base, out of 80 | 42 | 27 | 17 | 44 |
| Total correct | 92 | 59 | 51 | 121 |

## Which answers failed?

Longer responses returned. Only 2 answers were at most 128 tokens long, down from 310 with scaling alone. Yet the model produced many unusable assignments. From 320 answers, 29 failed the benchmark format check, 133 passed that check but failed role parsing, 107 were scorable and wrong, and 51 were correct. No model passed the separate strict structure check on any answer.

Of the 133 rejected assignments, **98 omitted at least one required name** from the extracted answer. Among the 68 rejected assignments that contained the expected number of knight and knave mentions, **66 omitted a required name**. The check compares whole words without regard to case against the names in the puzzle introduction. It uses the same role count as the benchmark. This is an exploratory diagnostic and leaves every grade unchanged.

Among the 153 puzzles where both scaled policies supplied a scorable assignment, momentum gained 27 and lost 10, or +11.11 points (3.50 to 18.73). That subset depends on the models' outputs. Across *all* 320 puzzles it gained 31 and lost 39. Evaluating only the subset hides the cost of incomplete answers.

## Did the optimizer accumulate updates?

The average cosine of a sampled weight update with prior movement rose from 0.0001 to 0.522. The ratio of net displacement to the root sum of squared update lengths rose from 0.99 to 3.18 on the same sampled rows. These are the [training probe](../../../iam_extension/repair.md) estimates. The increase in alignment coincided with more correct training samples, but the model did not recover development accuracy.

The [fixed late inputs](../development-32/README.md#where-did-the-weight-change-go) give a more direct test of the scale hypothesis. Across 252 hidden matrices, pooled RMS response change reached **87.6% of AdamW’s** with both changes, up from 20.9% with scale alone and 3.1% with ordinary IAM. The independent probe halves gave 87.8% and 87.5%. The cosine with AdamW’s response change was 0.0082. The larger update reached a similar overall magnitude while moving in nearly orthogonal directions on this probe.

The pooled magnitude also masks important differences across layers. The combined arm changed responses more than AdamW in 197 of 252 matrices and had 138 times its RMS weight displacement. This raises a question about how the optimizer distributes movement. These [local response measurements](geometry.tsv) and [per-matrix products](layers.tsv) use damped input moments from a separate IAM trajectory at step 497. They cannot establish that the direction of the change caused the lost solves.

## Checks and data

All 32 training records matched the saved trainer state. All six files in the evaluation manifest matched the saved policy. Every grade was recomputed on the same development prompts. The combined arm trained for 3,871 seconds on two H100s, generating 1,232,286 tokens. The [development](development.tsv), [pairwise](pairs.tsv), [base outcomes](by-base-outcome.tsv), [training](training.tsv), [assignment](roles.tsv) and [checkpoint](native.tsv) tables contain the measurements. Run the following from the repository root with the original data and fresh output paths.

```sh
python -m experiments.iam_extension.repair_readout "$SCREEN" "$READOUT"
python -m experiments.iam_extension.repair_geometry "$SCREEN" "$SEED_8B" iam-x8-m90 "$GEOMETRY"
```
