# Plain Muon and Input-Aware Muon on the same GRPO gradient

Qwen2.5-Math-1.5B takes one GRPO step with the upstream seed-1 recipe, two H100s, and 256 sampled completions. The experiment captures the globally reduced, clipped gradient of that step once, together with the first input metric. The capture contains a SHA-256 fingerprint over the named gradient tensors. The gradient has the native training precision. Both transformations use the same tensor promoted to FP32.

For a hidden linear layer with shape `[out, in]`, the ordinary direction is `sqrt(out/in) * polar(G)`. With a lower Cholesky factor `L` of the damped, nonpadding-token input second moment, the input-aware direction is `sqrt(out/in) * polar(G @ inv(L.T)) @ inv(L)`. Both arms use the same polar iteration, first-step learning rate and decoupled decay. Linear solves implement the inverses. The capture is reused for every checkpoint. Activation-space and weight-space cosines are calculated both per layer and over all hidden matrices.

The activation-space distance of a checkpoint is `sqrt(sum(||delta_W @ L||_F²) / sum(out))`, using exact matrix products. This measures local output displacement on the original inputs, with the same ridge included in both arms. All hidden update entries are retained in FP32. Each checkpoint is built by adding the scaled, signed direction to the base weight in FP32, followed by the serving cast to BF16. Calibration adjusts the scalar separately in each arm until the displacement of its **served BF16 weights** is within 0.25% of the requested distance.

The preselected distances are 0.25, 1, and 4 times 0.00659247814598717, an anchor estimated in the earlier AdamW ×1,000 experiment. Each pair receives identical FP32 first-step AdamW updates for embeddings, norms, and biases, scaled by 250, 1,000, and 4,000 respectively. Differences within a pair therefore come from the hidden-matrix update. Each checkpoint is evaluated on all 5,000 MATH test questions with the upstream greedy BF16 evaluator. `comparison.tsv` includes matched distances, accuracies and paired win/loss counts. This is one training seed.

`engram.yaml` starts the dedicated two-GPU job. `run.sh` captures the gradient, constructs both directions, calibrates the six checkpoints and runs the evaluator. The shared Engram run directory is `/shared/sky/praneel/relex-fp32-muon-20261207`. Numeric outputs are in `results/geometry.json`, `results/{muon,input_aware_muon}-distances.json` and `results/comparison.tsv`.

## Engram results

**An extrapolated Input-Aware Muon step reached 66.96% greedy MATH accuracy from a 47.14% base. Plain Muon reached 66.38% at the same distance on the same gradient.** Those are the results at the smallest of the three prespecified radii. IAM alone answered 213 questions correctly and plain Muon alone answered 184. The 29-answer difference was +0.58 percentage points, with a paired 95% interval of −0.20 to +1.36. Both optimizers used the same 256 sampled training completions, and each checkpoint was evaluated on the same 5,000 held-out questions. [Paired scores](results/comparison.tsv) · [Per-question outcomes](results/item-outcomes.tsv)

| Relative activation distance | Plain Muon | Input-Aware Muon | IAM minus Muon, percentage points (paired 95% interval) |
|---:|---:|---:|---:|
| 0.25× | 66.38% | 66.96% | +0.58 (−0.20 to +1.36) |
| 1× | 62.84% | 64.48% | +1.64 (+0.58 to +2.70) |
| 4× | 18.10% | 20.10% | +2.00 (+0.75 to +3.25) |

![MATH accuracy for each optimizer at three matched output distances](results/accuracy.svg)

The ellipsoid changed the direction of the step. Before scaling, the hidden updates had a cosine of 0.472 when measured on the original input ellipsoids. After the serving cast, each of the six checkpoints met its assigned distance within 0.25%. At each radius we verified all 142 auxiliary weights were bit-identical between optimizers and traced the 196 hidden matrices to the same captured gradient. The uncertainty intervals describe differences across questions for this single training gradient. Each radius also changes the shared auxiliary multiplier, so comparisons across rows measure the combined change. [Direction geometry](results/geometry.json) · [Checkpoint fingerprints](results/checkpoint-audit.json) · [Paired intervals](results/paired-effects.svg)

At 0.25×, IAM gained **991 net correct answers** over the base. Of those, 889 came from prompts on which the base repeated heavily or reached its length cap, and 102 from the other 3,641 prompts. Plain Muon gained 890 and 72 in the same groups. At 1×, 68 of IAM’s 82 extra correct answers over plain Muon came from those other prompts. At 4×, 76.74% of IAM responses hit the output cap, compared with 2.36% at 0.25×. The larger step impaired both policies even though its measured distance was accurate. [Behavior and repairs by base cohort](results/base-behavior.tsv) · [Generation and evaluation summaries](results/evaluations.json)

The 0.25× IAM checkpoint exceeded the ordinary 500-update IAM and AdamW models by 10.28 and 2.78 points on these items. It scored 0.52 points above the earlier 1,000× AdamW checkpoint (paired interval −0.46 to +1.50). This comparison spans separate trajectories and step sizes. The same-gradient comparison in the table isolates the choice of hidden update at each distance. Repeated training steps, other gradients and pretraining would require their own tests. [Matched comparisons with the archived checkpoints](results/ordinary-and-extrapolated-controls.tsv)

## Control for rounding before extrapolation

After seeing the FP32 scores at the two smaller radii, we specified a paired control at the original reference distance, 0.00659248. For each optimizer we replace its hidden direction `D` with `BF16(W + D) − W` before multiplying it. We recalibrate that multiplier to the same served activation distance. The base, captured gradient, input factors, auxiliary updates and greedy evaluation are shared with the FP32 pair. This isolates the effect of early hidden-weight rounding when the final step length is controlled.

**Our prediction failed.** Rounding the hidden unit step before scaling increased IAM accuracy by **1.34 percentage points**, from 64.48% to 65.82%. It gained 464 correct answers and lost 397 on the same 5,000 questions. Plain Muon gained 522 and lost 353. Its net improvement was **3.38 points**, or 2.04 points greater than IAM’s (paired 95% interval for the difference in gains, 0.70–3.38). We verified the gradient fingerprint, served distances, scored checkpoint hashes and bitwise equality of all 142 auxiliary tensors in all four checkpoints. [Paired counts and intervals](results/rounded-hidden/effects.tsv) · [Four-checkpoint audit](results/rounded-hidden/checkpoint-audit.json)

| Hidden unit step | Plain Muon accuracy | IAM accuracy | Plain Muon at output cap | IAM at output cap |
|---|---:|---:|---:|---:|
| Keep in FP32 until scaling | 62.84% | 64.48% | 3.40% | 4.48% |
| Round to BF16 before scaling | 66.22% | 65.82% | 3.58% | 3.72% |

![Paired changes from rounding for both optimizers and the difference between them](results/rounded-hidden/effects.svg)

At this distance IAM’s 1.64-point lead with the FP32 direction became a 0.40-point deficit with early rounding (paired 95% interval for IAM minus Muon after rounding, −1.25 to +0.45). On the 3,641 prompts where the base neither repeated heavily nor reached its cap, early rounding gained 43 net correct answers for IAM and 130 for plain Muon. The intervals describe question-level uncertainty for this single captured gradient. [Base-behavior counts](results/rounded-hidden/base-behavior.tsv) · [Item outcomes](results/rounded-hidden/item-outcomes.tsv)

The earlier archived IAM extrapolation scored 34.86%. This experiment rules out early rounding of the hidden update **by itself** as an explanation in this matched reconstruction. The unsuccessful archived and successful reconstructed checkpoints also differ in training or construction history. The two crossed checkpoints located almost all of the accuracy gap in the group of 142 auxiliary tensors. Substituting the reconstructed auxiliary weights into the archived model raised accuracy from 34.86% to 65.80%, keeping all 196 archived IAM hidden matrices intact. Substituting archived auxiliary weights into the reconstructed model dropped accuracy from 65.82% to 33.44%. The tensor group includes the embedding, normalization weights and attention biases. [Crossed checkpoints and paired uncertainty](https://github.com/praneelp78/relex-replication/blob/adf40dff2a424283161b5f24045d811743cc2879/experiments/results/auxiliary-swap/README.md)
