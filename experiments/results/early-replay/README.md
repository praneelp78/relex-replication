# Do early updates become more useful on later inputs?

**Early low-variance query updates respond more to later answers, but we found no clear evidence that IAM increasingly relies on them to solve puzzles.** At step 500, subtracting the lowest-variance half of that early change made IAM gain 48 solves and lose 46. AdamW gained eight and lost ten. The [matched test](#testing-whether-the-directions-helped-solve-puzzles) covers the first query projection of one 8B model on one task. It leaves open whether these updates helped shape learning in other layers.

**[What changed on held-out answers?](fixed-inputs/README.md)** For the low-variance half of the first 100 IAM query updates, changing only the generated text raised the response by 126.5%. Changing only the embedding and normalization weights raised it by 1.1%. Early AdamW and IAM query changes showed similar sensitivity to the same token frequencies. The two optimizers differed sharply in how far their hidden layers moved over the first 32 updates.

We froze the change in the actual BF16 policy between the base and update 100. We also isolated a single update made on a refresh batch, update 33 on Qwen3-8B-Base Knights and Knaves and update 1 on Qwen2.5-Math-1.5B. Both GRPO runs used seed 1. For 1.5B we applied IAM and AdamW changes to **the same IAM input distributions**. This holds the inputs constant across optimizers. It does not tell us what AdamW encountered on its own rollouts. The [8B AdamW run](../8b-kk/README.md) reached the plateau criterion at 710.

## All hidden matrices

For each matrix let D be its frozen weight change, M the early uncentered input second moment, and r the optimizer's initial ridge. We use a smooth filter P = r(M + rI)⁻¹. A direction of variance s gets multiplied by r/(s+r), so a direction at the damping scale retains half its amplitude. This filter deliberately emphasizes the quietest directions. It is different from keeping half the eigenvectors.

At every later snapshot we apply **the same D and P**. The reported RMS is the square root of the sum of tr(A Mₜ Aᵀ) over matrices divided by the total number of output coordinates, with A = D or DP. The energy ratio is the squared RMS of DP divided by the squared RMS of D at the same time. Components can reinforce or cancel, so their energy ratios need not sum to one.

We used 128 paired Gaussian **output** probes per matrix. For each probe z, we computed v = Dᵀz and Pv, then evaluated ‖Lₜᵀv‖² − rₜ‖v‖², where Lₜ is the saved Cholesky factor. We checked the floor in the ridge definition and the recovery logs. The two halves use 64 probes each. All input batches were drawn during training, so changes mix representation drift, prompt sampling, response lengths and policy-generated text. Selecting quiet directions on a single batch can produce apparent growth on a new batch even if the underlying distribution is stationary.

For 1.5B, layer 2's MLP down projection yielded negative estimates after subtracting the ridge on some early filtered probes. An empirical second moment should be positive semidefinite. We exclude this matrix at **every** step for **both** arms and provide the signed all-196-matrix sensitivity check separately. All 252 matrices were retained on 8B.

| Frozen policy change | Input steps | Low-variance RMS growth | Full RMS growth | Late filtered energy / full energy |
|---|---:|---:|---:|---:|
| 8B IAM, base to 100 | 33 → 497 | 1.239× | 0.993× | 0.1245% |
| 1.5B IAM, base to 100 | 1 → 497 | 2.556× | 1.000× | 0.1283% |
| 1.5B AdamW, base to 100 | 1 → 497 | 1.675× | 0.992× | 0.0031% |
| 1.5B IAM, update 1 alone | 1 → 497 | 2.778× | 0.996× | 0.0690% |
| 1.5B AdamW, update 1 alone | 1 → 497 | 1.668× | 0.997× | 0.0029% |

**The timing matters.** On MATH, the first 100 updates had already reached 1.93× their initial filtered RMS on step-81 inputs for IAM and 1.60× for AdamW. Comparing two snapshots strictly after those updates, 193 to 497, the change was only +3.1% for IAM and −1.7% for AdamW. IAM's response fell in 175 of 195 matrices across that later window. The first attention output projection more than offset the decline elsewhere. The peak at 401 is one batch, and only there did IAM's absolute filtered RMS exceed AdamW's. This is weak evidence for a sustained late advantage.

![Filtered RMS for the two optimizers on six identical IAM input snapshots. IAM starts lower, rises above AdamW at 401 and ends lower.](response.svg)

On 8B, filtered RMS increased in 225 of 252 matrices. The two probe halves gave 1.241× and 1.237× growth. We have only two late training snapshots and one early one, so this cannot locate when the growth occurred. On MATH, including the numerically problematic matrix gives 2.600× for IAM versus 1.745× for AdamW, with the same ordering. The ratios from the 195-matrix calculation use RMS values of 1.635 to 4.179 for IAM and 2.886 to 4.835 for AdamW in units of 10⁻⁷. The corresponding ratio of filtered to full **squared weight** norms was 16.42% for IAM and 0.79% for AdamW. The smooth filter is not an orthogonal projection.

[Results by snapshot and probe half](summary.tsv) · [8B probes](kk-network.tsv) · [1.5B probes](math-network.tsv) · [Replay](../../replay_network.py) · [Aggregation](../../summarize_early_replay.py)

## Exact eigenspaces of the largest early movements

We selected the first attention query on 8B and the first MLP gate and up projections on 1.5B from prior weight-movement measurements. Using FP64, we held fixed the eigenvectors of the first available training ellipsoid. The percentages below describe the squared Frobenius norm in the lowest-variance half. The ratios compare output RMS on update 497 to output RMS on the initial ellipsoid. For the MLP we sum both projections' squared responses before taking the square root.

| Model and frozen change | First metric | Weight in bottom half | Bottom half | Bottom quarter | Full change |
|---|---:|---:|---:|---:|---:|
| 8B IAM, update 33 alone | 33 | 90.3% | 1.024× | 1.324× | 1.001× |
| 8B IAM, base to 100 | 33 | 80.8% | 0.795× | 1.167× | 0.538× |
| 1.5B IAM, update 1 alone | 1 | 62.9% | 1.365× | 1.586× | 1.000× |
| 1.5B AdamW, update 1 alone | 1 | 49.5% | 1.355× | 1.568× | 1.001× |
| 1.5B IAM, base to 100 | 1 | 71.4% | 1.373× | 1.597× | 1.000× |
| 1.5B AdamW, base to 100 | 1 | 50.7% | 1.354× | 1.573× | 1.002× |

**8B.** The bottom half of the base-to-100 query change shrank on both late snapshots, to 0.742× at 481 and 0.795× at 497. Its bottom quarter grew to 1.093× and 1.167×. For comparison, an isotropic update restricted to that quarter would see 1.218× at 497 from the change in input trace alone. Moving the early endpoint to 32 or 55 preserved the split between a shrinking lower half and a growing lowest quarter. The first query input is normalized token embeddings, so changes in token mix alone can move this ellipsoid.

**1.5B.** In the first MLP the input RMS itself grew 1.354× in the bottom half and 1.570× in the bottom quarter. The response increases of both optimizers track these values closely. The bottom-half response of the base-to-100 IAM update had already reached 1.358× on batch 81. It reached 1.628× at 401 and fell to 1.373× at 497. The same sequence for AdamW was 1.363×, 1.599× and 1.354×.

[8B exact](kk.tsv) · [8B single](kk-single.tsv) · [8B endpoints and K/V checks](kk-prefix.tsv) · [1.5B exact](math.tsv) · [1.5B single](math-single.tsv) · [Eigenspace calculation](../../replay_early_updates.py)

## Testing whether the directions helped solve puzzles

If early low-variance updates become useful later, removing them should hurt more at step 500 than at step 100. We tested this with Qwen3-8B-Base on the same 498 held-out Knights and Knaves puzzles.

We ranked input directions for the first attention layer's query projection by mean squared activation on IAM's step-33 training batch. We use “low variance” as shorthand for a small uncentered second moment. We projected each optimizer's own base-to-100 weight change onto the same lowest half or quarter of those directions. For each optimizer we subtracted that fixed component from its step-100 and step-500 policies. The control used the same arithmetic and subtracted zero. The [vLLM plugin](../../query_ablation/model.py) computes this query in FP32 before rounding the output. Keys, values and all other weights stay fixed. Recasting edited weights to BF16 would introduce large response errors, especially for AdamW.

### Effect on accuracy

A positive effect means removal helped. Counts are out of 498. Each interval pairs the same puzzles across conditions.

| Removed | Step | Optimizer | Control → removed | Gained / lost | Effect in points | Paired 95% interval |
|---|---:|---|---:|---:|---:|---:|
| Lowest half | 100 | IAM | 144 → 157 | 54 / 41 | +2.61 | −1.22 to +6.44 |
| Lowest half | 100 | AdamW | 318 → 324 | 54 / 48 | +1.20 | −2.77 to +5.18 |
| Lowest half | 500 | IAM | 309 → 311 | 48 / 46 | +0.40 | −3.42 to +4.22 |
| Lowest half | 500 | AdamW | 478 → 476 | 8 / 10 | −0.40 | −2.07 to +1.27 |
| Lowest quarter | 100 | IAM | 144 → 149 | 46 / 41 | +1.00 | −2.67 to +4.68 |
| Lowest quarter | 100 | AdamW | 318 → 322 | 64 / 60 | +0.80 | −3.58 to +5.19 |
| Lowest quarter | 500 | IAM | 309 → 327 | 53 / 35 | +3.61 | −0.07 to +7.30 |
| Lowest quarter | 500 | AdamW | 478 → 472 | 8 / 14 | −1.20 | −3.05 to +0.64 |

**Does removal become more costly with training?** For each puzzle we subtracted the removal effect at 100 from the effect at 500. A negative change would support growing dependence. The last column compares that change across optimizers. All six intervals in this table include zero. The data still allow effects of several percentage points in either direction.

| Component | IAM change in points (95% interval) | AdamW change | IAM minus AdamW |
|---|---:|---:|---:|
| Lowest half | −2.21 (−7.53 to +3.12) | −1.61 (−5.88 to +2.67) | −0.60 (−7.48 to +6.28) |
| Lowest quarter | +2.61 (−2.38 to +7.60) | −2.01 (−6.77 to +2.75) | +4.62 (−2.67 to +11.90) |

**The quarter at 500 is worth checking again.** IAM gained 18 net solves, all on puzzles with scorable answers in both conditions. AdamW lost six. The difference in effects was +4.82 points (individual 95% interval +0.63 to +9.00). We examined six between-optimizer comparisons, covering two cuts at each checkpoint and their changes over time. The approximate simultaneous 95% interval using Bonferroni across those six comparisons is −0.81 to +10.45. This exploratory result gives too little evidence to recommend dropping those updates during training.

### How steady were individual answers?

**Similar scores can hide different answers.** At step 500 IAM switched between right and wrong on 94 puzzles after removing the bottom half. AdamW switched on 18. Even with no component removed, ordinary decoding and the FP32 query control disagreed on correctness on 105 puzzles for IAM and 12 for AdamW. The ordinary and zero-removal scores were 310 and 309 for IAM, and 478 and 478 for AdamW. We cannot separate the numerical precision change from other run-to-run differences in these comparisons.

We also checked the 251 puzzles both optimizers solved under both ordinary decoding and the zero-removal control at 500. Removing the bottom half cost IAM 25 of those solves and AdamW zero. Removing the bottom quarter cost IAM 15 and AdamW three. This subset can only lose solves. It measures retention on previously correct answers and omits gains elsewhere.

The interventions removed different amounts of weight. The bottom-half component's Frobenius norm was about 144 times as large for IAM as for AdamW (7.424 vs 0.0517). These comparisons cannot establish which optimizer is more sensitive to a perturbation of equal size.

### Checks and data

We verified the model and component hashes, both tensor-parallel ranks, and all 5,976 responses from the 12 control and removal settings. The relaxed Logic-RL scorer accepts a missing closing think tag when inserting it makes the response valid. Zero responses passed the strict tag check. Independent truth-table checks agreed with the credited assignments. Counting only exact sets of final role lines also reproduced all 12 solve totals. Intervals use the sample standard error of paired per-puzzle changes. They do not capture variation across training seeds. A removal at evaluation time tests what a frozen model relies on. The effect of withholding that component throughout training remains an open question.

[Per-puzzle outcomes](query-solves.tsv) · [Paired comparisons](query-contrasts.tsv) · [Answer changes and component sizes](query-sensitivity.tsv) · [IAM effects](iam-query-effects.tsv) · [AdamW effects](adamw-query-effects.tsv)

[IAM scores and hashes](iam-query-audit.tsv) · [AdamW scores and hashes](adamw-query-audit.tsv) · [IAM BF16 check](bf16-fidelity.jsonl) · [AdamW BF16 check](adamw-bf16-fidelity.jsonl) · [Component extraction](../../remove_early_component.py) · [Paired analysis](../../query_ablation/effects.py) · [Comparison code](../../query_ablation/contrast.py)

## Reproduction notes

Run the paired comparison from the repository root after checking the policy and component hashes. Each ordinary directory must contain `raw-100` and `raw-500`. Each replay directory must contain the six `step-STEP-remove-PERCENT` folders and their rank logs. The comparison regrades all settings and checks that each replay used its original policy weights.

```bash
python -m experiments.query_ablation.contrast \
    --iam "$IAM_ORDINARY" "$IAM_REPLAY" --adamw "$ADAMW_ORDINARY" "$ADAMW_REPLAY" \
    --output "$OUTPUT"
```

Use the same evaluated BF16 weights and saved IAM optimizer states. Each native directory must end in its checkpoint number. For 8B use native 40, 490 and 500 for input batches 33, 481 and 497. For 1.5B use 10, 90, 200, 350, 410 and 500 for batches 1, 81, 193, 337, 401 and 497. The outputs contain summary statistics only.

- Run `python -m experiments.replay_early_updates BASE OUTPUT --arm iam EARLY FINAL --metrics NATIVE... --names MATRICES...` for exact projections. For the isolated 8B update, BASE is step 32 and EARLY is step 33. Add `--arm adamw EARLY FINAL` on 1.5B.
- Run `python -m experiments.replay_network BASE OUTPUT --arm iam EARLY --metrics NATIVE...` for the smooth filter. For 8B use only the first and last metric. On 1.5B specify the four arms in order, iam and adamw for update 100, iam1 and adamw1 for update 1.
- Run `python -m experiments.summarize_early_replay experiments/results/early-replay --plot` to pool the two network files. Half zero uses all probes.
- To prepare the matched 8B AdamW query intervention, run `python -m experiments.remove_early_component ADAMW_RUN IAM_NATIVE_40 ADAMW_PARTS --metric-run IAM_RUN` before compacting the update-100 policy. The script checks the two runs' task, model and base query weights. It projects AdamW's own change from the base to update 100 onto the same IAM input directions used for IAM. Run `python -m experiments.query_ablation.prepare ADAMW_RUN ADAMW_EVALUATIONS ADAMW_PARTS DESTINATION` on the policy filesystem after verifying the raw evaluations. The prepared directories share the original weights and require the vLLM plugin during evaluation.

### Recovering the same input directions for the AdamW control

The original step-40 optimizer archive containing the step-33 input moments became unavailable after the IAM measurements. We retained the logged IAM responses and both intervention matrices. For a projected change C = D P, the row space of C lies in the range of P. When the numerical rank of C equals the dimension of the intended subspace, its right singular vectors recover that subspace. We verified ranks 1,024 and 2,048, a clear spectral gap, and nesting of the two spaces. Reprojecting the original change reproduced both stored matrices with relative error below 2.5 × 10⁻⁸. This recovers the two projectors for the matched query removal. The archive's full second moments, including other layers, cannot be obtained from them.

Run `python -m experiments.query_ablation.recover BASE IAM_100 IAM_PARTS BASES.pt` and use `BASES.pt` in place of `IAM_NATIVE_40` with `--recovered-bases` in the extraction command above. This path provides only the late-metric fidelity checks. [Recovery code](../../query_ablation/recover.py) · [Spectral checks](recovered-subspaces.json)
