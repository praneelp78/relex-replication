# Ordinary GRPO training on MATH

These checkpoints come directly from training Qwen2.5-Math-1.5B. Both optimizers use a constant learning rate of 0.000001, a global gradient-norm clip of 1, and 32 prompts with eight sampled completions per prompt and update. Each training run uses two Engram H100s and seed 1. Greedy held-out evaluation uses the same 5,000 MATH questions as the extrapolation benchmark.

## Greedy held-out accuracy

| Ordinary checkpoint | Input-Aware Muon accuracy | AdamW accuracy | Input-Aware Muon output-cap rate | AdamW output-cap rate |
|---|---:|---:|---:|---:|
| Shared base | 47.14% | 47.14% | 26.98% | 26.98% |
| 10 updates | 46.72% | 47.02% | 27.04% | 26.66% |
| 25 updates | 47.14% | 49.92% | 26.86% | 23.98% |
| 40 updates | 47.32% | 51.34% | 26.50% | 21.54% |
| 50 updates | 47.02% | 52.22% | 27.08% | 20.28% |
| 75 updates | 47.76% | 54.28% | 25.90% | 17.64% |
| 100 updates | 47.42% | 56.30% | 26.36% | 14.96% |
| 200 updates | 50.28% | 60.08% | 23.00% | 9.84% |
| 300 updates | 51.12% | 61.80% | 21.66% | 8.16% |
| 400 updates | 54.14% | 63.00% | 17.76% | 5.58% |
| 500 updates | 56.68% | 64.18% | 14.44% | 4.92% |

![Greedy accuracy through update 500 on the same 5,000 MATH questions for both optimizers](held-out-accuracy.svg)

**At update 500, Input-Aware Muon scored 56.68% (2,834/5,000) and AdamW scored 64.18% (3,209/5,000).** Both improved over the shared 47.14% base. AdamW answered 528 questions correctly that IAM missed, and IAM answered 153 that AdamW missed. AdamW’s lead was **7.50 percentage points** (paired 95% interval over questions, 6.50–8.50). At update 300 the lead was 10.68 points. It narrowed by **3.18 points** (paired 95% interval, 1.96–4.40) as IAM gained 5.56 points and AdamW gained 2.38. IAM at step 500 scored close to AdamW at step 100 (56.30%). Both final models use one training seed and a common learning rate. [Paired results](../paired-full.tsv) · [Change in the gap](accuracy-gap-changes.tsv)

IAM repaired 605 base errors and broke 128 previously correct answers. Its 477 net additional correct answers comprised **478** among prompts where the base repeated heavily or hit its output cap and **−1** among the other 3,641 prompts. AdamW gained 809 and 43 in those respective groups. Consequently **331 of AdamW’s 375 extra correct answers over IAM** came from the repetition and cap groups. Between updates 300 and 500, IAM gained 408 correct answers and lost 130. AdamW gained 261 and lost 142. [Per-cohort results](../paired-full.tsv) · [Answer transitions](answer-transitions.tsv)

**At update 300, Input-Aware Muon scored 51.12% (2,556/5,000) and AdamW scored 61.80% (3,090/5,000)**, from a shared 47.14% base. AdamW answered 679 questions correctly that IAM missed, and IAM answered 145 that AdamW missed. AdamW’s lead was **10.68 percentage points** (paired 95% interval over questions, 9.59–11.77). On the 1,238 questions where the base repeated heavily, AdamW gained 446 net answers over IAM. Another 58 came from the 121 questions where the base hit its output cap without heavy repetition. Together those groups accounted for **504 of the 534** additional correct answers. [Matched items and cohorts](../paired-full.tsv)

Between updates 200 and 300, IAM fixed 166 previously incorrect answers and lost 124 previously correct ones, gaining **0.84 percentage points**. AdamW fixed 223 and lost 137, gaining **1.72 points**. AdamW’s lead grew by 0.88 points, with a paired interval of −0.14 to +1.90. This interval includes zero. Both policies improved, and AdamW remained substantially ahead on this seed and fixed LR. [Answer transitions](answer-transitions.tsv) · [Change in the paired lead](accuracy-gap-changes.tsv)

**At step 200, Input-Aware Muon scored 50.28% (2,514/5,000), up 3.14 percentage points from the shared base. AdamW scored 60.08% (3,004/5,000), up 12.94 points.** The paired 95% intervals over questions for these improvements were 2.39–3.89 and 11.81–14.07 points, respectively. AdamW alone answered 634 questions correctly and IAM alone answered 144, giving AdamW a 9.80-point lead (8.74–10.86). These intervals describe the sampled questions for this single trained pair. [Paired head-to-head results](../paired-full.tsv) · [Base comparisons](../measurements.json)

Most of IAM’s improvement arrived in the second hundred updates. Compared with step 100, it gained 261 previously wrong answers and lost 118 previously correct answers, for a net gain of 143 (+2.86 points). AdamW gained 317 and lost 128, for a net gain of 189 (+3.78). The point estimate for growth in AdamW’s lead was 0.92 points. The paired interval for that growth was −0.21 to 2.05, so these questions are consistent with an unchanged lead over the second hundred updates. [Per-question transitions by cohort](answer-transitions.tsv) · [Paired changes in the lead](accuracy-gap-changes.tsv)

The base had repeated heavily on 1,238 questions. By step 200 IAM had fixed 150 base errors in this group and AdamW had fixed 587, with zero regressions in either arm. This accounts for 437 of the 490 additional correct answers from AdamW. Another 49 came from the 121 questions where the base hit the token cap without heavy repetition. On the remaining 3,641 questions, the base answered 2,328 correctly, IAM answered 2,322, and AdamW answered 2,326. [Paired counts by base behavior](../paired-full.tsv)

At step 100, Input-Aware Muon answered 2,371 questions correctly and AdamW answered 2,815. Relative to the shared base, Input-Aware Muon gained 0.28 percentage points (approximate paired 95% interval over questions −0.39 to 0.95), while AdamW gained 9.16 points (8.13 to 10.19). Between steps 40 and 100, Input-Aware Muon gained five net correct answers and AdamW gained 248. The step-100 head-to-head lead for AdamW was **8.88 points** (7.87 to 9.89). AdamW alone got 571 questions right and Input-Aware Muon alone got 127 right. All intervals describe question-level uncertainty for this single training seed and learning rate. [Accuracy trajectory](held-out-accuracy.tsv) · [Paired counts and intervals](../paired-full.tsv)

AdamW corrected 594 base errors and lost 136 previously correct answers. Input-Aware Muon corrected 155 and lost 141. On the 1,238 questions where the base model repeated itself heavily, AdamW fixed 429 base errors and Input-Aware Muon fixed 51. Each lost one previously correct answer. This cohort accounts for 378 of AdamW’s 444-answer lead (85%). On the 121 questions where the base hit the output cap without heavy repetition, the gap was another 40 answers. On the remaining 3,641 questions it was 26 answers. [Repairs by base behavior](../measurements.json)

The base answered 2,328 of those remaining 3,641 questions correctly. At step 100, Input-Aware Muon got 2,291 right and AdamW got 2,317 right. Both policies lost some accuracy on questions where the base avoided heavy repetition and the output cap. AdamW’s measured improvement over the base therefore comes from the two groups with problematic base outputs. The cohort analysis alone cannot tell whether a changed answer reflects better mathematical reasoning or a more usable completion. [Paired cohort counts](../paired-full.tsv)

At step 40, Input-Aware Muon answered 2,366 questions correctly, nine more than the base model. AdamW answered 2,567 correctly, a gain of 210. AdamW alone got 319 questions right and Input-Aware Muon alone got 118 right. The AdamW lead was 4.02 percentage points (approximate 95% paired interval over questions, 3.21–4.83). The interval measures uncertainty over questions in this trained pair. [Checkpoint scores](held-out-accuracy.tsv) · [Paired results](../paired-full.tsv)

Most of the difference arose on the 1,238 questions where the base model repeated itself heavily. AdamW fixed 208 previously incorrect answers in that group and Input-Aware Muon fixed 48. Both lost two previously correct answers, leaving a net difference of 160 out of the overall 201. Across the full test set, Input-Aware Muon fixed 156 answers and lost 147. AdamW fixed 333 and lost 123. [Evaluation summaries and repairs by cohort](../measurements.json)

At step 25, Input-Aware Muon corrected 157 base errors and introduced 157 errors on previously correct answers. AdamW corrected 262 and introduced 123. On the same 5,000 items, Input-Aware Muon alone got 116 right and AdamW alone got 255 right. The resulting Input-Aware Muon accuracy difference was −2.78 percentage points (approximate 95% paired interval over questions −3.53 to −2.03). These results come from one training seed and one shared learning rate. [Paired scores](../paired-full.tsv).

## How much did the hidden layers change on the original inputs?

For each of the 196 hidden weight matrices, we measured the BF16 policy’s cumulative change from the shared base at updates 1, 40, 100, 200, 300 and 400. We held the input distribution fixed across optimizers and checkpoints using the regularized input second moment from the first GRPO update. For a matrix change `D` and input factor `L`, the probe measures `D L z` with 128 shared standard Gaussian draws `z`. The table pools squared responses across all hidden outputs before taking the square root. The cosine compares the directions of the two optimizers’ pooled layer responses. [Measurement code](../../first_step_metric.py) · [Per-layer measurements](hidden-output-displacement-by-layer.tsv)

| Update | Input-Aware Muon output RMS | AdamW output RMS | AdamW / Input-Aware Muon | Response cosine |
|---:|---:|---:|---:|---:|
| 1 | 0.000000923 | 0.00000659 | 7.14× | 0.0125 |
| 40 | 0.00000710 | 0.0000496 | 6.98× | 0.0090 |
| 100 | 0.0000121 | 0.000106 | 8.70× | 0.0088 |
| 200 | 0.0000192 | 0.000185 | 9.62× | 0.0114 |
| 300 | 0.0000251 | 0.000244 | 9.72× | 0.0108 |
| 400 | 0.0000306 | 0.000292 | 9.56× | 0.0117 |

At updates 100, 200 and 300, AdamW changed outputs more in 193 of 196 matrices on these probes. The responses were nearly orthogonal. The learning-rate sweep can test whether larger steps produce both larger layer responses and better held-out answers. The probes measure individual linear maps on the initial ellipsoid. They exclude changes in the activations reaching later layers and in the model’s final logits. [Aggregate measurements](hidden-output-displacement.tsv)

### Did later updates continue in the earlier direction?

We compared each optimizer’s cumulative displacement from the base through update 40 with its subsequent displacement from update 40 to update 100. Both displacements act on the same 128 probes for each of 196 matrices. Input-Aware Muon’s pooled cosine was **−0.280**, and the later displacement had a negative dot product with the earlier displacement in 155 of 196 matrices. AdamW’s pooled cosine was **+0.821** and all 196 matrix dot products were positive. The negative IAM cosine means its later movement partly reversed its earlier movement in this metric. It describes the net change over two intervals on one training trajectory. [Interval measurements](interval-output-displacement.tsv) · [Per-matrix measurements](interval-output-displacement-by-layer.tsv)

From update 100 to 200 the same pattern recurred. The cosine between IAM’s new movement and its movement from the base through step 100 was **−0.299** (128 of 196 matrices negative). AdamW’s cosine was **+0.860** (all 196 positive). During these 100 updates AdamW moved hidden outputs 4.53× farther than IAM, and their interval displacements had a cosine of 0.0055. We checked the within-optimizer dot products against the three measured distances (base to interval start, base to interval end, and start to end) for every matrix. [Interval measurements](interval-output-displacement.tsv)

During **updates 201–300**, IAM moved **2.63× as far as AdamW** in the exact Frobenius norm of the 196 hidden matrices. On probes drawn from the initial activation ellipsoid, AdamW changed hidden-layer outputs **2.95× as far as IAM**. Replacing the initial ellipsoid with the one collected at update 193 gave a ratio of **3.00×**. Relative to the displacement from initialization through update 200, the next 100 updates had cosines of **−0.319 for IAM** and **+0.812 for AdamW** on the initial ellipsoid. IAM partly reversed earlier movement in 135 of 196 matrices. All 196 AdamW matrices continued in a direction with a positive dot product. The output-displacement ratio narrowed from 4.53× in updates 101–200. These measurements describe BF16 weights at the interval endpoints and use one training seed. [Exact and activation-weighted comparisons](metric-sensitivity-200-300.tsv) · [Per-matrix interval measurements](interval-output-displacement-by-layer.tsv)

Between checkpoints 300 and 400, IAM’s net hidden-weight displacement was **3.58×** AdamW’s. The initial input ellipsoid gave AdamW **2.10×** IAM’s layer-output displacement, down from 2.95× in the preceding interval. Using inputs sampled at update 337 gave **2.14×**. IAM’s cosine with its earlier movement was **−0.310** on initial inputs and AdamW’s was **+0.816**. The first MLP’s gate and up projections still accounted for **92.66%** of squared hidden-weight displacement in IAM and **2.67%** in AdamW. [Distances and directions](metric-sensitivity-300-400.tsv) · [First-MLP shares by interval](first-mlp-displacement-by-interval.tsv)

In the final 100 updates, IAM moved **3.93×** as far as AdamW in hidden-weight norm. Measuring each layer on the initial input ellipsoid gave AdamW **1.86×** the RMS output displacement of IAM. The update-401 ellipsoid gave the same ratio to two decimals. The first MLP gate and up projections accounted for 91.91% of IAM’s squared weight movement versus 2.85% for AdamW. These comparisons use the BF16 checkpoints seen by the policy. [Final interval measurements](metric-sensitivity-400-500.tsv) · [Per-block shares](first-mlp-displacement-by-interval.tsv)

![Distribution of cosines between earlier and later movement in the 196 hidden matrices of each optimizer](direction-persistence.svg)

On the 5,000 held-out questions, 147 Input-Aware Muon answers changed from wrong to right between steps 40 and 100, and 142 changed from right to wrong. AdamW gained 372 and lost 124. Among errors the base had made, IAM retained 83 of the 156 repairs present at step 40 and made 72 new repairs. AdamW retained 276 of 333 and made 318 new repairs. The repair counts and alignment are observational. Attributing a particular answer change to a weight direction would require an intervention. [Answer transitions by base cohort](answer-transitions.tsv) · [Analysis code](../../rl_transitions.py)

### Does the FP32 optimizer state also reverse direction?

**Rounding IAM’s master weights to BF16 changed the sign of the measured alignment in three successive intervals.** IAM accumulates hidden-weight updates in FP32, then copies the rounded weights into the BF16 policy used to generate answers and compute gradients. We checked all 1,310,195,712 hidden entries at checkpoints 200, 350, 410 and 500. Rounding each saved master to BF16 reproduced every corresponding policy weight exactly. This compares two representations of the same training run. [Optimizer implementation](../../../relex_replication/input_aware_muon.py) · [Measurement code](../../master_policy_geometry.py)

| Checkpoint interval | Earlier vs. later movement, FP32 master | Earlier vs. later movement, BF16 policy | Master vs. policy movement within the interval | Matrices with negative alignment, master / policy |
|---|---:|---:|---:|---:|
| 200–350 | +0.404 | −0.306 | +0.058 | 0 / 105 |
| 350–410 | +0.339 | −0.297 | +0.037 | 0 / 153 |
| 410–500 | +0.427 | −0.284 | +0.050 | 0 / 141 |

The first two columns compare movement from the shared base to the start of the interval with movement during that interval. The third compares the FP32 and BF16 interval changes directly. All three are cosines of the changes in layer outputs on the same initial input ellipsoid, using 128 Gaussian probes per matrix. A second probe seed and an ellipsoid collected just before each interval (updates 193 and 337) preserved the sign in both intervals. Exact weight-space cosines also changed sign after rounding. An independent implementation reproduced the BF16 output norms and cosines for all 196 matrices for 200–350. [Pooled results and controls](master-policy-geometry.tsv) · [Per-matrix dot products](master-policy-geometry-by-layer.tsv) · [Aggregation code](../../summarize_master_geometry.py)

![FP32 master and BF16 policy alignment on the same inputs in three GRPO intervals](master-policy-alignment.svg)

During 200–350, **99.85%** of hidden master entries changed and **1.44%** of BF16 policy entries changed. During 350–410 those fractions were **99.76%** and **1.08%**. The first MLP’s gate and up matrices accounted for about 79–80% of squared master-weight movement and 93% of squared BF16 movement. On fixed inputs, those two matrices accounted for only **4.1% and 4.2%** of the master’s squared output movement but **63.0% and 63.7%** of the policy’s. Rounding therefore changes both the apparent direction and the share attributable to the first block.

The BF16 policy really used these weights. The master continued in its earlier direction on this diagnostic, and a different precision during training could also change the rollouts and gradients. An effect on reward requires a matched training comparison. **The prospectively specified 410–500 sign test passed on both input distributions.** The FP32 master and BF16 policy cosines were +0.427 and −0.284 on the update-1 inputs, and +0.428 and −0.284 on the update-401 inputs. This later interval comes from the same training seed. [Recorded prediction](https://github.com/praneelp78/relex-replication/blob/ec3015c841e583685577df96d3b7f87c89051288/experiments/results/rl-stability/README.md#does-the-fp32-optimizer-state-also-reverse-direction) · [Final training reward and elapsed time](#reward-through-500-updates)

### Does reversal persist across a checkpoint gap?

**The BF16 movement from update 350 to 410 was almost perpendicular to the earlier movement from the base to update 200.** Its cosine on the initial input ellipsoid was **−0.020**. Using base to update 350 as the earlier movement gave **−0.297**. The first comparison leaves a 150-update gap. In the second, the two differences share checkpoint 350 with opposite signs. The FP32 master stayed aligned in both comparisons (+0.299 and +0.339). The BF16 result supports a local reversal. It gives little evidence that the policy was systematically undoing its movement through update 200. Both comparisons follow the same training seed, and changing the earlier endpoint also changes the length of the earlier interval. [Disjoint and adjacent intervals on two probe draws](disjoint-directions.tsv) · [Per-matrix measurements from 200 to 410](bridge-200-410-by-layer.tsv) · [Inner-product checks](../../disjoint_directions.py)

![FP32 and BF16 alignment with different earlier checkpoints for the 350–410 and 410–500 intervals](disjoint-directions.svg)

We also held the checkpoint times fixed and varied which saved precision represented each endpoint in the measurement. Each row compares base-to-middle movement with middle-to-end movement on the same initial input ellipsoid. The base is exactly representable in both precisions.

| Middle → end update | BF16 middle, BF16 end | FP32 middle, BF16 end | BF16 middle, FP32 end | FP32 middle, FP32 end |
|---|---:|---:|---:|---:|
| 200 → 350 | −0.306 | −0.543 | −0.496 | +0.404 |
| 350 → 410 | −0.297 | −0.661 | −0.579 | +0.339 |
| 410 → 500 | −0.284 | −0.645 | −0.545 | +0.427 |

Using the FP32 master at the shared middle checkpoint alone made the measured alignment **more negative**. Changing the end alone also left it negative. Positive alignment appeared with FP32 at both endpoints. A second draw of 128 probes preserved all signs. A separate direct calculation over all 196 matrices reproduced the gapped BF16 cosine and the BF16-middle / FP32-end cosine for 350–410 within 0.00000001. These substitutions are geometric measurements on saved tensors. The policy generated its answers with BF16 weights. [Endpoint comparisons](master-policy-geometry.tsv) · [Per-matrix dot products](master-policy-geometry-by-layer.tsv) · [Measurement implementation](../../master_policy_geometry.py)

**The prospectively specified gap check also passed.** For the same movement from 410 to 500, measuring against base-to-350 movement gave BF16 a cosine of −0.079, compared with −0.284 against base-to-410 movement. The FP32 master stayed positive in both comparisons (+0.413 and +0.427). A second probe draw gave the same ordering. [Recorded prediction](https://github.com/praneelp78/relex-replication/blob/ec3015c841e583685577df96d3b7f87c89051288/experiments/results/rl-stability/README.md#does-reversal-persist-across-a-checkpoint-gap) · [Per-matrix measurements from 350 to 500](bridge-350-500-by-layer.tsv) · [Both gap checks](disjoint-directions.tsv)

### Which matrices account for IAM’s larger weight displacement?

Between checkpoints 200 and 300, the **gate and up projections in the first MLP block accounted for 93.37% of IAM’s squared hidden-weight displacement**, compared with **2.69% for AdamW**. The numerator sums the squared changes to entries in those two matrices. Each optimizer’s denominator sums the same quantity over all 196 hidden matrices. On those two projections, IAM’s weight displacement in Frobenius norm was 15.49× AdamW’s. Across the other 194 matrices combined, it was 0.69× AdamW’s. [Per-matrix norms and shares](layer-displacement-200-300.tsv)

This concentration was already visible earlier in the run. The same two matrices accounted for **94.73%** of IAM’s squared hidden-weight displacement between checkpoints 40 and 100 and **93.90%** between checkpoints 100 and 200. AdamW’s corresponding shares were **2.69%** and **2.94%**. Each percentage uses the net weight change between that pair of checkpoints. [Exact norms in all three intervals](first-mlp-displacement-by-interval.tsv)

On the first-update activation probes, the same two matrices accounted for 62.93% of IAM’s squared output displacement and 0.062% of AdamW’s. Across the remaining 194 matrices, AdamW changed outputs 4.85× as far. These are measurements of individual linear layers on fixed inputs. The contribution of those two matrices to reward requires a direct intervention. [Measurements by transformer block](weight-displacement-by-block-200-300.tsv)

![Percentage of hidden-weight displacement by transformer block for IAM and AdamW between updates 200 and 300](weight-displacement-by-block-200-300.svg)

### How much of the difference comes from the layers each optimizer moves?

Across updates 200–300, a unit of squared weight displacement produced **60.4× more squared layer-output displacement for AdamW than for IAM** on the update-1 ellipsoid. There are two measurable contributors. AdamW put its weight change into layers with **10.95× more mean input energy** when weighted by each optimizer’s squared movement. Within those layers, AdamW’s directions produced **5.51× more output energy relative to isotropic directions** than IAM’s did. Multiplying the two factors gives 60.4. The ellipsoid from update 193 gave nearly the same decomposition. [Aggregate energies](normalized-response-summary-200-300.tsv) · [Per-matrix measurements](normalized-layer-response-200-300.tsv)

| Common input metric | Relative layer input scale, AdamW / IAM | Relative within-layer directional effect, AdamW / IAM | Output energy per unit weight energy, AdamW / IAM |
|---|---:|---:|---:|
| Update 1 | 10.95× | 5.51× | 60.37× |
| Update 193 | 11.03× | 5.61× | 61.88× |

![Layer-output energy compared with the isotropic expectation at equal weight displacement](normalized-response-200-300.svg)

The first MLP’s gate and up matrices receive the same input. On the initial metric, their mean regularized input square was **0.0294**, compared with a median of **0.2426** across the other 27 MLPs. Even within this low-energy layer, the directions IAM moved yielded only **56.4%** of the output energy expected for isotropic directions of the same weight norms. AdamW yielded **115.6%**. Across the other 194 matrices, the corresponding ratios were **0.98×** and **3.70×**. In this interval IAM’s large raw weight movement had a small effect on the measured inputs both because of where it moved and because of its direction within each layer.

For each matrix change `D`, define `W = ‖D‖²_F`, input moment `C = LLᵀ`, and output energy `E = ‖DL‖²_F`. An isotropic rotation of `D` in its input coordinates has expected energy `I = W × trace(C) / input_width`. The decomposition uses `ΣE / ΣW = (ΣI / ΣW) × (ΣE / ΣI)`, with each sum taken over the same matrices. We computed the factor traces, weight norms and the two first-MLP output energies from all entries, and estimated the other output energies with 128 common Gaussian probes per matrix. All figures concern fixed layer inputs on one training trajectory per optimizer. [Measurement code](../../normalized_layer_response.py)

**Exchanging the first MLP’s gate and up weights moved held-out accuracy by about one point.** We evaluated the IAM checkpoints at 200 and 300 and both crossed models on the same 5,000 questions. With the rest of the model fixed at 200, replacing those two matrices with their update-300 values increased accuracy by 0.96 points (paired 95% interval 0.26–1.66) and reduced output-cap hits by 1.36 points. With the rest fixed at 300, the same change increased accuracy by 0.88 points (0.19–1.57) and reduced cap hits by 1.80 points. Updating the rest of the model alone changed accuracy by −0.04 or −0.12 points, depending on which first MLP was held fixed. Both intervals for those changes include zero. These two saved matrices account for the observed 0.84-point net accuracy gain between the parents in this inference intervention. The experiment leaves open how the rest of the model contributed during training. [Paired effects, counts and intervals](first-mlp-swap-200-300.tsv) · [Checkpoint construction](../../first_mlp_swap.py) · [Evaluation checks](../../first_mlp_effects.py)

### Does the choice of activation ellipsoid explain the reversal?

The BF16 policy’s partial reversal persisted when we measured the same saved weights on three different sets of policy inputs. For each optimizer, the cosine compares movement from initialization to update 100 with movement from update 100 to 200. A negative value means that some of the later movement undid earlier movement. Each comparison pools the same 196 hidden matrices. [Aggregate measurements](metric-sensitivity.tsv) · [Per-matrix measurements](metric-sensitivity-by-layer.tsv)

| Geometry used for both intervals | IAM cosine | AdamW cosine | AdamW / IAM net distance, updates 100–200 | IAM matrices with negative dot product | AdamW matrices with negative dot product |
|---|---:|---:|---:|---:|---:|
| IAM inputs from update 1 | −0.299 | +0.860 | 4.53× | 128 | 0 |
| IAM inputs from update 177 | −0.301 | +0.860 | 4.62× | 126 | 0 |
| IAM inputs from update 193 | −0.301 | +0.860 | 4.60× | 130 | 0 |
| Raw weights, exact Frobenius inner product | −0.095 | +0.819 | 0.60× | 142 | 0 |

Over updates 100–200, **IAM’s net hidden-weight change was about 1.67× as large as AdamW’s**. Applied to the same layer inputs, **AdamW’s change produced 4.53–4.62× the RMS output displacement of IAM’s**. This reversal in ordering is consistent with IAM putting more of its net change into directions that these inputs express weakly.

Weighting each change by the inputs that reached its layer made the pooled IAM reversal larger in magnitude. The choice among early and late inputs had little effect on that result. AdamW continued mostly in its earlier direction under all four measurements. These are measurements of one training run per optimizer at a shared learning rate. They describe the path each optimizer took and leave open what reward a deliberately extrapolated step would earn.

The table uses 128 shared Gaussian probes per matrix for the activation metrics and every saved weight entry for the raw-weight calculation. Both optimizers are evaluated on IAM’s input ellipsoids. The two late metrics come from checkpoints 190 and 200, which retain factors collected at updates 177 and 193 under the 16-step refresh schedule. Across both probe seeds and all three activation snapshots, the IAM cosine ranged from −0.302 to −0.299 and the AdamW cosine from +0.860 to +0.861. [Activation metric calculation](../../first_step_metric.py) · [Exact weight-space calculation](../../weight_alignment.py)

## On-policy rewards and numerical checks

### Reward through 500 updates

Both optimizers finished 500 ordinary GRPO updates. Over **128,000 sampled completions per optimizer**, IAM earned reward on **50,161 (39.19%)** and AdamW on **55,551 (43.40%)**. They generated almost the same number of output tokens across training, **109.69M** and **109.67M**, respectively. The gap in sampled reward widened from 1.13 points in the first 100 updates to 5.77 in the final 100. These are the on-policy training samples from the branches that produced the final checkpoints. [Counts and tokens in each 100-update block](grpo-reward-blocks-500.tsv)

| Optimizer | Rewarded completions, updates 401–500 | Generated tokens | Elapsed on two H100s | H100-hours |
|---|---:|---:|---:|---:|
| Input-Aware Muon | 10,293 / 25,600 (40.21%) | 21,912,192 | 3 h 00 m 45 s | 6.03 |
| AdamW | 11,769 / 25,600 (45.97%) | 21,925,512 | 2 h 47 m 27 s | 5.58 |

Over the final 100 updates, IAM took **13 minutes 18 seconds longer** and received reward on **1,476 fewer completions**. Its reward rate changed by +0.04 points from the previous 100 updates. Both final numerical audits found finite policy weights, optimizer state and logged training metrics. All 196 IAM input factors had positive diagonals. Greedy held-out MATH accuracy at 500 was 56.68% for IAM and 64.18% for AdamW. [IAM audit](iam-500.json) · [AdamW audit](adamw-500.json) · [Final interval timings](grpo-timing-summary-400-500.tsv) · [Per-update measurements](grpo-timing-400-500.tsv)

### Reward and elapsed time over updates 301–400

Both policies generated about **21.85 million output tokens** over 25,600 sampled completions. IAM took **14 minutes 30 seconds longer** to complete these 100 updates and earned reward on **1,432 fewer completions**. Both native step-400 checkpoints had finite weights, optimizer state and logged metrics. IAM’s 196 input factors had positive diagonals. At update 400 IAM answered 2,707 questions correctly (54.14%) and AdamW answered 3,150 (63.00%). AdamW’s lead narrowed from 10.68 points at update 300 to 8.86 at update 400 and 7.50 at update 500. [IAM audit](iam-400.json) · [AdamW audit](adamw-400.json) · [Interval totals](grpo-timing-summary-300-400.tsv)

| Optimizer | Rewarded training completions | Generated output tokens | Elapsed time on two H100s | Output tokens per elapsed second |
|---|---:|---:|---:|---:|
| Input-Aware Muon | 10,282 / 25,600 (40.16%) | 21,847,055 | 3 h 00 m 30 s | 2,017 |
| AdamW | 11,714 / 25,600 (45.76%) | 21,860,207 | 2 h 46 m 00 s | 2,195 |

Elapsed time runs from the first completion marker for update 300 to the corresponding marker for 400, within an uninterrupted process for each optimizer. It includes rollout generation, training and intervening checkpoint writes. The two jobs consumed **6.02 and 5.53 H100-hours** in this interval. IAM took **8.7% more elapsed time** at the shared learning rate and rollout budget. Each policy generated its own answers. Attributing the elapsed-time difference to the optimizer kernels would require separate profiling. The trainer’s internal step timers summed to 10,232 s and 9,866 s respectively. [Per-update timing and token counts](grpo-timing-300-400.tsv) · [Timing analysis](../../grpo_interval_timing.py)

### Earlier training checkpoints

From updates 301 through 350, IAM earned reward on **4,993 of 12,800 sampled completions (39.01%)** and AdamW on **5,824 of 12,800 (45.50%)**. AdamW’s lead in this window was **6.49 percentage points**, compared with 4.83 points in updates 201–300. Both native step-350 checkpoints had finite weights, optimizer state and logged metrics. All 196 IAM input factors had positive diagonals. The latest matched greedy evaluation is at update 300. [IAM step-350 audit](iam-350.json) · [AdamW step-350 audit](adamw-350.json)

At **update 300**, all 1,543,714,304 IAM model weights, its saved optimizer tensors, and all logged training metrics were finite. All 196 activation factors had positive diagonals. In updates 201–300, **10,035 of 25,600 IAM completions (39.20%)** and **11,271 of 25,600 AdamW completions (44.03%)** earned reward. Over the first, second and third 100-update blocks, AdamW’s training-reward lead was **1.13, 3.73 and 4.83 percentage points**, respectively. These rewards are sampled on-policy. Both runs use the same fixed LR, and these histories match the prefixes used in the earlier comparisons. [IAM step-300 audit](iam-300.json) · [AdamW step-300 audit](adamw-300.json)

AdamW finished 500 updates. Its native checkpoint contained 1,543,714,304 finite model weights, finite optimizer state and finite metrics at every update. On-policy training reward averaged 39.55%, 41.69%, 44.03%, 45.76% and 45.97% in successive blocks of 100 updates (25,600 sampled completions per block). Its greedy accuracy rose from 60.08% at update 200 to 64.18% at update 500 on the same held-out questions, while cap hits fell from 9.84% to 4.92%. The latest matched held-out comparison is at update 300. [Step-500 training history and audit](adamw-500.json) · [Held-out scores](../measurements.json)

During updates **201–280**, IAM earned reward on **7,951 of 20,480 sampled completions (38.82%)** and AdamW on **8,973 of 20,480 (43.81%)**, a gap of **4.99 percentage points**. The gap was 3.73 points in updates 101–200. Each policy sampled its own answers at the same rollout budget and fixed LR. These are training rewards on one seed. The IAM prefix matches its evaluated step-200 checkpoint history, and AdamW’s rewards match its completed step-500 trajectory. [Per-update correct completion counts](training-completions-through-280.tsv)

Through update 100, the fraction of sampled training completions earning reward was 38.42% for Input-Aware Muon and 39.55% for AdamW. At that checkpoint, the global L2 displacement from the base divided by its weight norm was 0.00003705 and 0.00003826, respectively. The displacements differ by about 3%, whereas the held-out gains differ by 8.88 percentage points. Global parameter distance alone does not explain which questions the two updates repaired. [Input-Aware Muon audit at 100](iam-100.json) · [AdamW audit at 100](adamw-100.json)

Through 200 updates, IAM earned reward on 19,551 of 51,200 training completions (38.19%) and AdamW on 20,797 (40.62%). Considering only updates 101–200, the rates were 37.95% and 41.69%. The IAM step-200 native checkpoint and AdamW step-400 native checkpoint passed the full numerical audits. All 196 IAM factors had finite, positive diagonals. The matched counts use each saved policy’s training history through 200. [IAM audit](iam-200.json) · [AdamW audit at 400](adamw-400.json)

Through 190 updates, Input-Aware Muon earned reward on 18,587 of 48,640 on-policy completions (38.21%). AdamW earned reward on 19,712 of 48,640 (40.53%). These totals follow the saved model histories. Earlier audits covered Input-Aware Muon at 190 and AdamW at 270. Both had finite policy weights, optimizer tensors and logged metrics. All 196 input-metric factors passed the diagonal check at 190. [Input-Aware Muon audit at 190](iam-190.json) · [AdamW audit at 270](adamw-270.json)

Across the first 180 updates, Input-Aware Muon earned reward on 17,619 of 46,080 sampled completions (38.24%) and AdamW on 18,666 (40.51%). Through step 150, the corresponding totals were 14,765 and 15,497 out of 38,400 (38.45% and 40.36%). Each policy generated its own training completions. Both step-180 checkpoints had finite policy weights, optimizer entries and logged metrics. All 196 Input-Aware Muon factors had positive diagonals. The global L2 weight displacement from the base, divided by the base weight norm, was 0.00005598 for Input-Aware Muon and 0.00005867 for AdamW. [Input-Aware Muon audit](iam-180.json) · [AdamW audit](adamw-180.json) · [Matched rewards through step 40](paired-40/README.md)

The [checkpoint summary](checkpoint-summary.tsv) counts nonfinite values across every serialized policy weight and optimizer tensor. It also records nonfinite training metrics, invalid Cholesky diagonals, and the global L2 weight displacement divided by the base model's L2 norm. The per-checkpoint JSON files contain the logged gradient norms, loss, training reward, completion lengths, token entropy, policy clipping, and KL estimate against the reference policy. Training reward is the fraction of sampled completions accepted by the training answer checker. The chart averages five successive updates and ends at the last update present in both training histories.

![Five-update mean training reward for Input-Aware Muon and AdamW](training-reward.svg)

AdamW encountered a distributed communication timeout after step 104 and resumed from its native step-100 checkpoint. Input-Aware Muon encountered a communication timeout after step 184 and restarted from its native step-180 checkpoint. Both recovery launches selected NCCL host transport on their original H100 pairs and disabled vLLM custom all-reduce. The evaluated step-100 weights in both arms predate these transport changes.

Input-Aware Muon replayed updates 181–184 after recovery. The two attempts produced different sampled training rewards at each of those four updates. For example, update 181 earned 40.23% reward on the interrupted branch and 42.19% on the continuation. Subsequent learning curves follow the history saved with the continuing model and count each update once. This trainer reached update 195 before its Slurm allocation ended. The step-190 native checkpoint, including optimizer state and both ranks’ random-number states, was copied to shared storage and verified by SHA-256. IAM then resumed from 190 on another H100 pair and saved native and inference checkpoints at 200. Updates 191–195 were replayed. The reward curve includes only the branch that produced the evaluated checkpoint. AdamW’s step-200 model predates a later timeout while gathering training rewards after update 296.

### Numerical checks at step 30

The step-30 checkpoints passed the full numerical audit in both runs. Every one of the 1,543,714,304 serialized policy weights was finite, as was every saved optimizer tensor. All 196 Input-Aware Muon activation factors had positive diagonals. Across updates 1–30, mean training reward was 37.86% with Input-Aware Muon and 38.16% with AdamW. Mean token entropy was 0.679 and 0.682, and mean estimated KL to the reference policy was 0.000246 and 0.000252. The originally attempted FP32-only factorization failed at update 17. The repaired optimizer used FP64 in two layers at that update with the original ridge. Its next refresh at update 33 completed in FP32. [Refresh records](refreshes.json).

Numerical audits are scheduled at updates 20, 30, 40, 50, 100, 250 and 500 in each arm. The checkpoint includes the full training history through that update. To repeat an audit on a retained native checkpoint, run the following from the fork root.

```sh
python -m experiments.rl_stability --run runs/1.5b-math-iam --step 20 --output iam-20.json
python -m experiments.rl_stability --run runs/1.5b-math-adamw --step 20 --output adamw-20.json
python -m experiments.plot_rl_stability --iam iam-20.json --adamw adamw-20.json --output figures
```
