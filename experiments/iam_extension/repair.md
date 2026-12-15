# Can we improve early 8B learning?

The [completed comparison](../results/iam-extension/factorial-32/) includes all five training runs, the base model and the paired development outcomes.

In the [earlier experiment](../results/early-replay/fixed-inputs/first-55.md), AdamW changed the hidden maps much more in the first 32 updates. Later, individual IAM steps were often larger, but they reinforced prior movement less. The [training gap](../results/8b-kk/groups-200/README.md) persisted even among answers with scorable assignments. Neither observation proves that IAM converges to a worse solution.

## Experiment fixed before scoring

Use Qwen3-8B-Base, GRPO, one seed, eight Knights and Knaves puzzles per update and eight rollouts per puzzle. Compare five runs from the same base for 32 updates (2,048 samples each). Score the base once. Every run uses two H100s, constant learning rate 1e-5, activation checkpointing, the same ordered prompt stream, and the same sampling and length settings. This smaller batch is specific to the diagnostic. The independent 1,000-step runs use 32 puzzles per update.

| Arm | Hidden step multiplier | Momentum before whitening |
|---|---:|---:|
| AdamW | — | — |
| IAM | 1 | 0 |
| IAM with larger steps | 8 | 0 |
| IAM with momentum | 1 | 0.9 |
| IAM with both changes | 8 | 0.9 |

The multiplier probes a sizable fraction of the gap without attempting to match an 80-fold first-step difference that shrank rapidly. It multiplies the dualized update on hidden matrices. Decay and the AdamW update on other parameters stay fixed. Momentum accumulates clipped FP32 gradients in the original parameter coordinates before applying the current input metric and polar map. The first direction is identical to IAM. Both factors leave the covariance refresh period at 16 and damping at 0.001.

We selected 64 training puzzles per size (three through seven people) for development by deterministic hash, retaining only prompts unique after renaming participants by introduction order. These 320 puzzles are excluded from the remaining 4,180 training examples. The five runs visit the same 256 training puzzles. The official 498-question set is untouched by this experiment. The held-out training subset may have been seen by the separate long runs, which are never used to initialize these arms.

## Interpretation

The primary outcome is correct role assignments on all 320 puzzles at step 32, using the usual Logic-RL grading rule. Report the paired difference in percentage points for each change, averaged over the other factor, and their interaction (the extra effect of scaling when momentum is on). Compare individual arms to unmodified IAM, AdamW and the base. The intervals reflect variability across matched puzzles. They exclude variation across training seeds and are unadjusted for multiple comparisons.

* A larger step that improves answers supports a scale problem. A larger displacement alone gives no such evidence.
* Momentum that increases alignment with prior movement and improves answers supports cancellation as a contributor. Alignment alone could reinforce a bad direction.
* Inspect parseable answers in common, strict formatting, capped responses and length. A gain driven only by formatting is a weaker signal for reasoning. The common subset depends on the policies.
* If both changes move the weights farther without improving answers, test the effect of the input metric itself before simply increasing the learning rate again.

Measure sampled rewards and bounds on correct training answers in updates 1–16, 17–32 and 1–32. The movement probe samples every 64th output row in seven projections in blocks 0, 17 and 35, using the BF16 policy visible to the model. Compare each step with the negative current gradient and with displacement from initialization through two steps earlier to avoid sharing a rounded endpoint. These are weight-space measurements. The earlier analysis used a fixed activation metric across all layers. Their magnitudes are on different scales.

An early advantage calls for confirmation using the original prompt batch and a longer horizon. The separate 500-to-1,000 comparison tests how much more training helps unmodified IAM. Neither experiment can establish a global optimum.

## Regrade saved outputs

Run from the repository root with a directory containing the frozen plan, per-arm manifests, metrics, result JSON and development evaluations. Use a fresh output directory per snapshot.

```sh
python -m experiments.iam_extension.repair_readout INPUT_DIR OUTPUT_DIR
```

The readout rejects changed plans, mismatched questions or grades, incorrect sample counts and incomplete histories. It reports only completed evaluations. The factorial table appears when all four IAM variants are present.

The exploratory columns ending in `_from_base` always cover the full path from initialization through the last update in the row. They separate how far the sampled weights move per update from how much those updates reinforce one another. For step RMS values $s_t$ and net RMS displacement $d_T$, the RMS step is $\sqrt{\sum_t s_t^2/T}$ and the accumulation factor is $d_T/\sqrt{\sum_t s_t^2}$. Orthogonal steps give one, cancellation lowers it, and reinforcement raises it. A stationary path leaves the factor undefined. For rows covering steps 17–32, the two cumulative quantities use all 32 steps and the block means use only steps 17–32. The earlier fixed-input analysis applied the same arithmetic to changes in layer outputs, which can behave differently from movement in weights.

For rescored checkpoints, the readout checks any original policy digest recorded in `training.json` against the evaluated weights. Training seconds come from the original run. Evaluation seconds cover the successful scoring attempt.

The [first step-32 comparison](../results/iam-extension/development-32/README.md) separates new solves from retention on the development set. It also checks sampled weight movement against all hidden matrices and measures their output changes on the same late input probes. These are exploratory diagnostics. The primary outcome remains accuracy across all 320 puzzles.

## Does momentum help at the full batch size?

The 32-step screen suggested that momentum might increase new solves at the cost of some previously solved puzzles. To test whether the net gain persists, start two fresh 8B policies from the same base. Use standard IAM in one and change only the hidden gradient momentum to 0.9 in the other. Both see the same 3,200 training puzzles in 100 updates of 32 prompts with eight completions each. Each run uses four GPUs, one completion per microbatch, and learning rate 1e-5.

Reserve 180 new training-split puzzles for each size, excluding everything used in the first screen. Exclude those 900 puzzles and the original 320 development puzzles from both arms. The primary outcome is the paired difference in accuracy on all 900 at step 100, in percentage points, with standard IAM as the reference. Step 32 is secondary. Report gains, losses, strict and jointly scorable results, weight movement and compute cost. The paired intervals cover puzzle variability for one seed. This short study cannot establish the long-run ceiling. The independent 1,000-step runs use the official 498 questions.

The [launcher](confirmation.py) checks the frozen plan and recipes before training and verifies every update's prompt token count. It exports weights at 32 and 100 without optimizer state. The [readout](confirmation_readout.py) independently regrades all four evaluations and checks policy hashes, timing and metrics. On Engram, run the following from the project root in the prepared environment. The first command is a CPU preflight. The second runs both arms sequentially in one four-GPU SkyPilot allocation.

```sh
bash experiments/iam_extension/confirmation.sh prepare
bash experiments/iam_extension/confirmation.sh iam iam-m90
```
