# GRPO and checkpoint extrapolation on 4B Knights and Knaves

**AdamW solved 101 of 498 puzzles after 500 updates, compared with 74 for Input-Aware Muon (IAM).** AdamW alone solved 58 and IAM alone solved 31. The difference was 5.42 percentage points in AdamW’s favor, with a paired 95% interval of 1.74–9.11 points over puzzles. Both policies improved over the starting model. AdamW required 26.90 H100-hours for training and IAM required 69.63. [Paired outcomes](matched-ordinary.tsv) · [Training costs](ordinary-costs.tsv)

| Policy | Solved | Accuracy | Scorable assignments | Generated training tokens | H100-hours |
|---|---:|---:|---:|---:|---:|
| IAM at update 75 | 23 | 4.62% | 184 | 14.97M | 11.09 |
| AdamW at update 75 | 58 | 11.65% | 451 | 15.39M | 4.98 |
| IAM at update 500 | 74 | 14.86% | 497 | 94.09M | 69.63 |
| AdamW at update 500 | 101 | 20.28% | 498 | 37.18M | 26.90 |

Both Qwen3-4B-Base runs used the same initial weights, a constant learning rate of 0.000001, training seed 1, 32 prompts per update and eight sampled completions per prompt. Each generated 128,000 completions over 500 updates. The intervals describe uncertainty over these puzzles. Independent learning-rate tuning and additional training seeds are still needed to compare the optimizers at their best settings.

## Why the accuracy gap changed

At update 75, AdamW solved **35 more puzzles**. Among the 271 puzzles with a scorable assignment from just one policy, AdamW solved 41 and IAM solved one. On the 182 puzzles where both supplied scorable assignments, IAM solved 22 and AdamW solved 17. The lead came from getting more complete answers into the expected format.

At update 500, **26 of AdamW’s 27 additional correct answers came on puzzles where both answers were scorable**. On these 497 puzzles AdamW solved 100 and IAM solved 74. The remaining puzzle had a correct answer from AdamW alone. These groups are defined separately at each checkpoint and describe the sources of the gap. [Paired counts](matched-ordinary.tsv) · [Calculation](../../knights_knaves_comparison.py)

![At update 75 the net advantage from one scorable answer was 40, offset by five more correct IAM answers where both were scorable. At update 500 the corresponding contributions were one and 26.](gap-components.svg)

## Training efficiency

In the final 100 updates, **3.71–4.18% of Input-Aware Muon training completions and 13.89–14.36% of AdamW completions solved the puzzle**. Both policies sampled 25,600 completions. The saved reward mean and standard deviation bound how many received full credit in each update. Across the five 100-update blocks, AdamW's minimum lead grew from 0.82 to 9.71 percentage points. [All five blocks and how the bounds were recovered](../kk-training-accuracy/README.md)

At update 75 the runs had generated similar token counts, yet IAM had already used 2.23 times the H100-hours. By update 500 IAM had used **2.59 times the H100-hours** and generated **2.53 times as many tokens**. AdamW’s sampled outputs shortened earlier. In the final 100 updates they averaged 101 tokens, versus 580 for IAM. Mean shaped training reward rose from −1.957 to −0.139 for AdamW and from −2.250 to −1.604 for IAM between the first and last 100 updates. The held-out scores above require the full role assignment to be correct. [IAM training blocks](iam/training-blocks.tsv) · [AdamW training blocks](adamw/training-blocks.tsv)

Time is the trainer’s elapsed progress clock multiplied by four H100s. It includes rollout generation, training and intervening checkpoint writes. IAM used CPU storage for its activation factors. The measured cost ratio therefore depends on this implementation and on how each policy changed response length. Each final audit verified 4,022,468,096 finite model elements and finite optimizer state. All 252 IAM factors had positive diagonals. Each final model’s native, trajectory and evaluated weights matched by SHA-256. [IAM checkpoint audit](iam/checkpoint-audit.json) · [AdamW checkpoint audit](adamw/checkpoint-audit.json)

### Would faster activation updates close the cost gap?

**Speeding up the activation refresh alone cannot close the gap on these trajectories.** IAM recomputed its input metric at updates 1, 17, 33 and every 16 updates thereafter. These were the 32 longest updates. Together they took 30.72 H100-hours, or 44.1% of IAM training time. That includes generating answers and training the policy on those updates. Even assigning them zero time leaves **38.91 H100-hours**, 44.6% more than AdamW used for all 500 updates. The bound holds the other updates fixed. It does not predict what changing the refresh frequency would do to learning.

![IAM used 69.63 H100-hours. Excluding all 32 refresh intervals leaves 38.91 hours, above AdamW at 26.90.](refresh-costs.svg)

IAM took longer at **all 468 updates between refreshes** than AdamW at the same update number. The first 75 updates provide a useful check on response length. Over the 70 intervals without a refresh, IAM generated 14.03M tokens and AdamW generated 14.40M. IAM produced fewer tokens on 40 of those 70 updates and still took longer on each. Even excluding the five refresh intervals leaves 6.30 H100-hours for IAM versus 4.98 for AdamW through update 75. The policies solved 23 and 58 held-out puzzles respectively.

Each interval ends at the first progress timestamp for the completed update. This includes intervening saves and excludes the final checkpoint write. The clocks cannot separate decoding, host transfers and optimizer computation. Prompt token totals agreed at each update, which alone cannot establish identical prompts. We checked both 500-update histories against their console logs, the published reward moments, all ten training blocks and both checkpoint budgets. [IAM intervals](iam/training-updates.tsv) · [AdamW intervals](adamw/training-updates.tsv) · [Cost bounds](refresh-costs.tsv) · [Clock reconciliation](../../knights_knaves_costs.py) · [Calculation and figure](../../knights_knaves_refresh.py)

## Evaluation controls

The two greedy evaluations of the initial model used identical weight hashes, configuration and 498 puzzles. They yielded 27 correct answers for the IAM run and 30 for the AdamW run. Only 144 response texts were byte-identical. Fifteen puzzles were correct only in the AdamW base evaluation and 12 only in IAM’s. This observed variability matters for small differences. The main comparison pairs the two trained policies directly by puzzle ID.

Relative to each run’s own base, IAM repaired 61 errors and broke 14 correct answers. AdamW repaired 91 and broke 20. For the 182 puzzles that had a scorable answer at the IAM base, IAM’s solved count fell from 27 to 21. It gained 53 on the other 316. AdamW went from 30 to 32 on its own 180 initially scorable puzzles and gained 69 on the other 318. The shared comparison file uses the IAM base as a common reference for both policies, so its AdamW repair counts use a different baseline. [IAM cohorts](iam/base-parsing-cohorts.tsv) · [AdamW cohorts](adamw/base-parsing-cohorts.tsv) · [Shared-reference comparisons](../paired-full.tsv)

![IAM exact matches grouped by whether its initial policy produced a scorable assignment](iam/paired-accuracy.svg)

**Grader sensitivity.** The replication’s Logic-RL grader inserts a missing closing think tag when that edit makes the structure valid. The strict structure check accepted zero outputs at all three ordinary checkpoints in each run. The reported accuracy therefore depends on this relaxation. Each correct answer still has to give the correct role for every person in the puzzle. [Scoring implementation](../../../relex_replication/envs.py) · [IAM item outcomes](iam/puzzle-outcomes.tsv) · [AdamW item outcomes](adamw/puzzle-outcomes.tsv)

**Puzzle-specific information.** We reassigned complete predicted role vectors across scorable puzzles with the same number of people, preserving role frequencies and ordering by introduction. At update 500 IAM solved 74 puzzles versus 25.01 expected under reassignment (central 95% of 20,000 shuffles, 16–34). AdamW solved 101 versus 28.75 expected (20–38). Both base evaluations already exceeded their shuffle expectations. This diagnostic shows that assignments depend on the specific prompt. Either policy could exploit regularities short of deductive reasoning. [Analysis](../../knights_knaves_outcomes.py) · [IAM results](iam/ordinary-checkpoints.tsv) · [AdamW results](adamw/ordinary-checkpoints.tsv)

## Scaling the first saved update

For IAM, the 1× reconstruction had the highest observed accuracy among Baseten’s seven first-update multipliers, solving **34 of 498 puzzles (6.83%)**. The six larger multipliers (3× through 500×) solved 23–30. At 1× the model repaired 16 base errors and broke nine previously correct answers. Its gain over the base was 1.41 percentage points (paired 95% interval −0.56 to +3.37). The ordinary step-500 policy solved 74, a lead of 8.03 points over 1× (4.36 to 11.70). This sweep uses the first saved parameter difference with the replication’s FP16 delta convention. Each multiplier was scored on the same test puzzles, so the observed maximum is descriptive. [Scores, paired changes and intervals at all seven multipliers](iam/first-step-scales.tsv)

AdamW’s best first-step settings, 3× and 30×, tied its own base at 30 correct. At 100×, 300× and 500× AdamW solved zero puzzles. At 500× all 498 outputs reached the 2,048-token cap. IAM retained 27 correct answers at 500×, exactly its own base score. Avoiding this failure preserved baseline performance without reproducing the gains from ordinary GRPO. [AdamW first-step scores](adamw/first-step-scales.tsv) · [Generation summaries](../measurements.json)

![Accuracy of seven first-step multipliers with the base and ordinary 500-update policy as references](iam/first-step-scales.svg)

## Extrapolating the first 75 updates

**At half the projected distance, AdamW gained 18 correct answers and IAM lost four relative to their own step-75 checkpoints.** The optimizer gap was already 35 puzzles at step 75. Extrapolation widened it by 22 puzzles to 57. The difference between the two gains was 4.42 percentage points, with a paired 95% interval of 1.34–7.50 points over these 498 puzzles. [Changes at all six scales](scale-gains.tsv)

Baseten’s method fits a rank-one direction separately to each tensor using its first 75 saved updates, projects the coefficient to update 500, and scales the resulting displacement from the base. The 0.5× setting had the highest observed score in Baseten’s published 4B logic sweep and in our AdamW replication. The table compares exact matches on the same 498 puzzles. Parentheses show the net change from the corresponding step-75 policy. [Baseten’s Table 6](https://labs.baseten.co/articles/the-unreasonable-efficiency-of-a-single-gradient-step)

| Checkpoint | Input-Aware Muon | AdamW | Baseten published |
|---|---:|---:|---:|
| Actual step 75 | 23 | 58 | 12.25% |
| 0.15× | 24 (+1) | 53 (−5) | 10.44% |
| 0.3× | 21 (−2) | 74 (+16) | 13.25% |
| 0.5× | 19 (−4) | 76 (+18) | 14.26% |
| 0.75× | 19 (−4) | 70 (+12) | 8.43% |
| 1× | 14 (−9) | 41 (−17) | 3.61% |
| 1.5× | 18 (−5) | 9 (−49) | 1.20% |
| Actual step 500 | 74 (+51) | 101 (+43) | 19.88% |

![Accuracy on 498 logic puzzles for ordinary checkpoints and six extrapolation scales, with Baseten’s published run for context](scale-comparison.svg)

**How much did the AdamW projection recover?** At 0.5×, accuracy rose from 11.65% to 15.26%. The projection repaired 30 step-75 errors and broke 12 correct answers. Of its 18 net gains, 11 came from newly scorable assignments and seven from the 450 puzzles with scorable assignments at both checkpoints. The projection recovered 18 of the 43 net gains seen by step 500. It still solved 25 fewer puzzles than the final policy (5.02 points, paired 95% interval 1.46–8.58). At 1× the number of scorable assignments fell to 290 from 497 at 0.5×. [AdamW grid and paired counts](adamw/full-grid.tsv)

**Why the same scale failed for IAM.** At 0.5×, IAM repaired seven step-75 errors and broke 11 correct answers. It produced 168 scorable assignments, down from 184. Two net losses came on the 151 puzzles scorable at both checkpoints. The largest observed gain across all six scales was a single puzzle at 0.15× (11 repairs, 10 regressions). All 11 fitted-trajectory settings scored below IAM’s base of 27. Its best result across all 18 extrapolations was 34 at 1× the first saved update. Ordinary training solved 74. [IAM grid and paired counts](iam/full-grid.tsv)

**Short prefixes also expose a failure mode.** Extrapolating AdamW from just 2, 5, 10, 20 or 50 checkpoints to step 500 at full scale solved 1, 4, 2, 0 and 0 puzzles. At 20 and 50 every generation hit the output cap. IAM avoided that complete collapse, but none of those five fits improved over its base. [Generation summaries](../measurements.json)

### Verification and scope

We regraded 20,916 saved generations across 42 settings using the pinned Logic-RL grader. The two grid tables identify each set of generations, scores and evaluated model files by SHA-256. For IAM, the cached 75-step fit reproduced all three shards of an independently reconstructed unscaled model byte for byte. For AdamW, each cached fit at 20, 50 and 75 steps covered all 398 tensors. Two tensors per fit were independently recomputed and matched bitwise. [Regrading code](../../knights_knaves_grid.py) · [IAM checkpoint verification](iam/prefix-75-cache-verification.json) · [AdamW factor checks](adamw/prefix-cache-verification.json) · [Figure data](scale-comparison.tsv)

For each scale we computed the change in correctness for each puzzle relative to the same optimizer’s step-75 answer, then subtracted IAM’s change from AdamW’s. The intervals use the standard error of those 498 paired differences. They are pointwise, with one training seed and six scales measured on the same test set. These results test offline extrapolation of saved weights. Online pretraining steps chosen from the activation ellipsoid remain a separate question. [Paired calculation](../../knights_knaves_comparison.py)
