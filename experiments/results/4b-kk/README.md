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

At update 75 the runs had generated similar token counts, yet IAM had already used 2.23 times the H100-hours. By update 500 IAM had used **2.59 times the H100-hours** and generated **2.53 times as many tokens**. AdamW’s sampled outputs shortened earlier. In the final 100 updates they averaged 101 tokens, versus 580 for IAM. Mean shaped training reward rose from −1.957 to −0.139 for AdamW and from −2.250 to −1.604 for IAM between the first and last 100 updates. The held-out scores above require the full role assignment to be correct. [IAM training blocks](iam/training-blocks.tsv) · [AdamW training blocks](adamw/training-blocks.tsv)

Time is the trainer’s elapsed progress clock multiplied by four H100s. It includes rollout generation, training and intervening checkpoint writes. IAM used CPU storage for its activation factors. The measured cost ratio therefore depends on this implementation and on how each policy changed response length. Each final audit verified 4,022,468,096 finite model elements and finite optimizer state. All 252 IAM factors had positive diagonals. Each final model’s native, trajectory and evaluated weights matched by SHA-256. [IAM checkpoint audit](iam/checkpoint-audit.json) · [AdamW checkpoint audit](adamw/checkpoint-audit.json)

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

**All 11 IAM fitted-trajectory checkpoints scored below the base model’s 27 correct answers.** The six 75-update scales solved 24, 21, 19, 19, 14 and 18 puzzles at multipliers of 0.15, 0.3, 0.5, 0.75, 1 and 1.5. The best of these solved one more puzzle than the actual step-75 policy. It gained 11 and lost 10 on the same questions, a difference of 0.20 percentage points (paired 95% interval −1.60 to +2.01). Across all 18 extrapolations, the highest observed score was the 1× first-step reconstruction at 34. Ordinary training solved 74. These maxima describe the tested settings on the same puzzles and training seed. [All 21 settings and comparisons](iam/full-grid.tsv)

Baseten’s procedure fits a rank-one direction to each tensor’s first 75 updates, projects its coefficient to update 500, and scales that displacement from the base weights. Applied to the Input-Aware Muon trajectory, the unscaled projection solved **14 of 498 puzzles (2.81%)**. The actual step-75 checkpoint solved **23 (4.62%)**. On the same puzzles the projection gained six correct assignments and lost 15 relative to step 75. The number of complete, scorable assignments fell from 184 to 149. [Paired outcomes and checkpoint fingerprints](iam/full-grid.tsv)

At half the projected displacement, Input-Aware Muon solved **19 puzzles (3.82%)**. Baseten reported **14.26%** at this multiplier in its own training run. There was already a substantial difference before extrapolation. The actual step-75 accuracies were **4.62%** here and **12.25%** in the published run. The matched Engram AdamW run solved 58 of 498 (11.65%) at update 75. Its fitted-trajectory evaluation is in progress. [Baseten’s Table 6](https://labs.baseten.co/articles/the-unreasonable-efficiency-of-a-single-gradient-step)

![Accuracy on 498 logic puzzles for ordinary checkpoints and six extrapolation scales, with Baseten’s published run for context](scale-comparison.svg)

Each of the 10,458 saved IAM answers was regraded from its generation using the pinned Logic-RL grader. The table includes format failures, complete assignments, exact matches, output lengths, paired gains and losses, and file fingerprints. For the six multipliers on the 75-update fit, the cached factors reproduced every byte of the independently reconstructed unscaled checkpoint across all three weight shards. This experiment measures offline extrapolation of saved policies. An online update sized from an activation ellipsoid requires its own experiment. [Regrading code](../../knights_knaves_grid.py) · [Checkpoint verification](iam/prefix-75-cache-verification.json) · [Figure data](scale-comparison.tsv)
