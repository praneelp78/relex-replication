# What did IAM learn in the first 32 updates?

In this small-batch development run, **27 of AdamW’s 29 extra correct answers came from puzzles the base model missed**. The two optimizers retained similar numbers of the base model’s successes. Both also lost many of those successes.

| Correct on the same 320 puzzles | Base | IAM | AdamW |
|---|---:|---:|---:|
| Previously missed by the base, out of 240 | 0 | 50 | 77 |
| Previously correct for the base, out of 80 | 80 | 42 | 44 |
| Total | 80 | 92 | 121 |
| Accuracy | 25.00% | 28.75% | 37.81% |

This is an early comparison in the [scale and momentum experiment](../../../iam_extension/repair.md). We held 320 puzzles out of training for this screen. The separate long runs use the official 498-question evaluation. The screen has one training seed and cannot identify either optimizer’s eventual ceiling.

## How much is answer formatting?

IAM solved 35 puzzles AdamW missed and missed 64 AdamW solved. The difference for IAM relative to AdamW was **−9.06 percentage points** (paired 95% interval −15.08 to −3.04). Relative to the base, IAM gained 3.75 points (−1.99 to +9.49). Across all 320 answers, IAM gave 264 scorable assignments and AdamW gave 305. The benchmark’s format check failed on 26 IAM outputs and 14 AdamW outputs. No answer, including the base model’s, passed the stricter original structure check.

Among the 253 puzzles with scorable assignments from both trained models, IAM alone solved 34 and AdamW alone solved 51. The gap narrowed to −6.72 points (−13.83 to +0.39). Restricting further to the 183 that the base missed, the counts were 21 and 40 (−10.38 points, −18.63 to −2.13). A difference remains on jointly scorable answers, especially where both models had room to improve. These subsets depend on the outputs. The breakdown by base outcome is exploratory. The intervals capture paired puzzle variation only and are unadjusted for multiple comparisons.

## Matched training budget

Both arms used Qwen3-8B-Base with GRPO, learning rate 0.00001, 8 prompts per update, 8 completions per prompt and two H100s. Across 32 updates both followed the preflight prompt plan and consumed 554,264 prompt tokens. Actual sampled responses differed from the first update. Both used host memory for optimizer state.

| Training measurement | IAM | AdamW |
|---|---:|---:|
| Correct samples out of 2,048 | 214 | 474 |
| Scorable assignments out of 2,048 | 1,054 | 1,823 |
| Generated tokens | 1,254,880 | 1,418,434 |
| Training wall seconds | 3,754.74 | 1,156.24 |
| Generated tokens per training second | 334 | 1,227 |
| H100-hours for training | 2.086 | 0.642 |

Training time includes process startup and saving the policy. Scoring is separate. The AdamW evaluation reused the original checkpoint after a scoring failure. We matched both saved policies to their scoring manifests, verified all 32 training records per arm and regraded each response. The two arms have different lengths and overheads, so these end-to-end token rates do not isolate optimizer time.

## Where did the weight change go?

**IAM moved the hidden weights 4.32 times as far as AdamW, yet AdamW changed the corresponding linear maps’ responses 32.35 times as much on the same late input probes.** Both comparisons use the exact same two step-32 policies and subtract the same initial weights.

| Measurement | IAM | AdamW |
|---|---:|---:|
| RMS weight displacement, all 252 hidden matrices | 0.00007580 | 0.00001756 |
| RMS change in linear outputs on the fixed inputs | 0.0001054 | 0.003410 |
| Share of squared weight displacement in the first block | 75.77% | 2.61% |
| Accumulation factor on the 21 sampled projections | 0.899 | 2.342 |
| Mean cosine with earlier accumulated movement on sampled rows | −0.004 | 0.309 |

The first block’s query matrix alone accounted for 49.93% of IAM’s squared weight change. AdamW also had an outlier, with 45.37% of squared response change in the last block’s MLP down projection. Even excluding **both** end blocks, IAM moved weights 2.18 times as far and AdamW changed responses 24.07 times as much. AdamW had the larger response in 233 of 252 matrices. Across the two halves of the probe set, its pooled advantage in response magnitude was 32.36 and 32.34 times. The cosine between the two optimizers’ response changes was 0.00088.

The live weight probe sampled every 64th row in three blocks including the first. It overstated the full-model ratio at 13.90 times. Recomputing those same rows from the two checkpoints reproduced both live probe readings. The [accumulation factor](../../../iam_extension/repair.md) describes the net movement relative to the sum of squared steps on this sample. Orthogonal steps give one. IAM’s steps reinforced earlier movement much less than AdamW’s.

### Scope of the measurement

For each matrix, compute the deployed BF16 weight difference from initialization in FP32. Measure the RMS of the difference itself and of its product with 128 shared random inputs. The inputs use the Cholesky factor of the **damped** input second moment collected at step 497 of the separate, original IAM trajectory. We checked all 252 factor shapes and their associated master weights against that trajectory’s step-500 policy. The random probes match the [earlier fixed-input analysis](../../early-replay/fixed-inputs/first-55.md). The two independent halves use 64 columns each. The weight calculation includes all 6,945,767,424 hidden projection entries and excludes embeddings, the output head and normalization.

These are local linear responses using one fixed IAM reference. The reference comes from another run that could have seen these development prompts. It is used only after training and scoring. The measurement does not propagate changes through the network, establish how the policies themselves would activate at step 497, or identify a causal effect on accuracy. The result motivates checking where larger steps land before increasing the global learning rate. The separate scale and momentum arms test that question. Longer training remains the test of the ceiling.

## Reproduce the checks

Use the original development folder and the preserved IAM seed folder. Run from the repository root and use new output directories.

```sh
python -m experiments.iam_extension.repair_readout "$SCREEN" "$READOUT"
python -m experiments.iam_extension.repair_geometry "$SCREEN" "$SEED_8B" iam "$GEOMETRY"
```

[Development scores](development.tsv), [paired comparisons](pairs.tsv), [outcomes by base answer](by-base-outcome.tsv), [training summaries](training.tsv) and [checkpoint receipts](native.tsv) record the two completed arms and the base. [Geometry](geometry.tsv) contains the aggregate measures. [Per-matrix products](layers.tsv) contain squared lengths for IAM and AdamW in columns `aa` and `bb` and inner products in `ab`. For a subset of matrices, sum the respective squared lengths before taking the square root of their ratio. Pool both response halves and exclude rows marked `sample` when computing full-model quantities.
