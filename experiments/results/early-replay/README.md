# Do early updates become more useful on later inputs?

**Some initially quiet directions have a larger response on later training batches. The size of that increase depends on how we pick directions, and the measured component remains small.** These are local responses of individual linear maps. They do not directly measure a change in reward, logits or held-out accuracy.

We froze the change in the actual BF16 policy between the base and update 100. We also isolated a single update made on a refresh batch, update 33 on Qwen3-8B-Base Knights and Knaves and update 1 on Qwen2.5-Math-1.5B. Both GRPO runs used seed 1. For 1.5B we applied IAM and AdamW changes to **the same IAM input distributions**. This holds the inputs constant across optimizers. It does not tell us what AdamW encountered on its own rollouts. The 8B AdamW training run is pending.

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

For the 8B first query projection the intervention subtracts the bottom half or quarter of the **base-to-100** weight change from the update-100 and update-500 policies. The matched control subtracts zero. Recasting the edited weights to BF16 produced a 52% relative response error for the bottom half at update 500 on the 497 metric. Instead the [vLLM plugin](../../query_ablation/model.py) computes this one query with FP32 weights before rounding the query output in all arms. Keys, values and all other weights remain unchanged.

The six runs use the same 498 held-out puzzles and generation settings. The primary comparison is removal minus control for the bottom half, paired by puzzle, at each checkpoint. A more negative effect at 500 than at 100 would support increased dependence. The lowest quarter is a sensitivity check. This intervention tests dependence at evaluation time, without retraining. The replication accepts a missing closing think tag when inserting it makes the response valid. Strict formatting accepted zero ordinary 8B responses. Results are pending.

[BF16 check](bf16-fidelity.jsonl) · [Component extraction](../../remove_early_component.py) · [Control and intervention preparation](../../query_ablation/prepare.py) · [Paired analysis](../../query_ablation/effects.py) · [Ordinary held-out runs](../8b-kk/README.md)

## Reproduction notes

Use the same evaluated BF16 weights and saved IAM optimizer states. Each native directory must end in its checkpoint number. For 8B use native 40, 490 and 500 for input batches 33, 481 and 497. For 1.5B use 10, 90, 200, 350, 410 and 500 for batches 1, 81, 193, 337, 401 and 497. The outputs contain summary statistics only.

- Run `python -m experiments.replay_early_updates BASE OUTPUT --arm iam EARLY FINAL --metrics NATIVE... --names MATRICES...` for exact projections. For the isolated 8B update, BASE is step 32 and EARLY is step 33. Add `--arm adamw EARLY FINAL` on 1.5B.
- Run `python -m experiments.replay_network BASE OUTPUT --arm iam EARLY --metrics NATIVE...` for the smooth filter. For 8B use only the first and last metric. On 1.5B specify the four arms in order, iam and adamw for update 100, iam1 and adamw1 for update 1.
- Run `python -m experiments.summarize_early_replay experiments/results/early-replay --plot` to pool the two network files. Half zero uses all probes.
- To prepare the matched 8B AdamW query intervention, run `python -m experiments.remove_early_component ADAMW_RUN IAM_NATIVE_40 ADAMW_PARTS --metric-run IAM_RUN` before compacting the update-100 policy. The script checks the two runs' task, model and base query weights. It projects AdamW's own change from the base to update 100 onto the same IAM input directions used for IAM. Run `python -m experiments.query_ablation.prepare ADAMW_RUN ADAMW_EVALUATIONS ADAMW_PARTS DESTINATION` on the policy filesystem after verifying the raw evaluations. The prepared directories share the original weights and require the vLLM plugin during evaluation.
