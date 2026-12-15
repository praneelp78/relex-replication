# Does a larger IAM step close the early gap?

**Multiplying only the hidden IAM update by eight reduced accuracy from 92 to 59 correct answers on 320 development puzzles.** The larger step made almost every answer scorable, but the model solved fewer puzzles than the untrained base. We kept the main long run unchanged.

This is the scale comparison at zero momentum from the [predefined experiment](../../../iam_extension/repair.md). Each 8B policy trained for 32 GRPO updates on the same ordered prompts with eight prompts per update and eight samples per prompt. The samples themselves differ. There is one training seed. These results do not estimate an eventual ceiling or use the official 498 evaluation puzzles.

| Development measurement | Base | AdamW | IAM | IAM ×8 |
|---|---:|---:|---:|---:|
| Correct | 80 | 121 | 92 | 59 |
| Previously missed by base, out of 240 | 0 | 77 | 50 | 32 |
| Retained from base, out of 80 | 80 | 44 | 42 | 27 |
| Scorable role assignments | 238 | 305 | 264 | 313 |
| Median response tokens | 602 | 715.5 | 660.5 | 88 |
| Responses at most 128 tokens | 54 | 0 | 3 | 310 |

The scaled model gained 31 answers and lost 64 relative to IAM, a paired difference of **−10.31 percentage points** (95% interval −16.18 to −4.44). Of the 257 puzzles with scorable assignments from both policies, the scaled model gained 25 and lost 60 (−13.62 points, −20.46 to −6.77). This latter subset depends on the outputs. The intervals reflect puzzle variation only and are unadjusted for multiple comparisons. All policies scored zero under the separate strict format check.

## What happened to the learning signal?

Mean **training** reward rose from −0.752 to −0.463 while correct samples fell from 214 to 187 out of 2,048. The number of scorable assignments rose from 1,054 to 1,644. A complete wrong assignment earns −0.5, better than an incomplete or malformed one. On the development set even mean reward declined, from 0.256 to 0.109.

During updates 17–32, **67 of 128 prompt groups had identical rewards for all eight samples** with the larger step, versus 2 for IAM. The [bounds from the reward moments](../../../knights_knaves_groups.py) permit at most five groups with eight correct answers. That leaves at least 62 groups with uniformly unsuccessful outcomes and no within-group reward contrast for GRPO. The data identify a loss of learning signal. They do not establish whether brevity caused it.

The short answers still tracked the puzzles. In an exploratory check we shuffled predicted role assignments among scorable answers of the same puzzle size, keeping the order of inhabitants within each assignment. This preserves the distribution of role patterns and breaks the link to the individual puzzle. The scaled policy solved 59 puzzles versus an expectation of 17.55 under shuffling (central 95% range 10–25 over 20,000 permutations). The check does not distinguish reasoning from using surface cues.

## Did the larger update reach the measured inputs?

Yes, in the [fixed-input analysis](../development-32/README.md#where-did-the-weight-change-go) across 252 hidden matrices. Compared with IAM, the scaled model moved the weights 6.54 times as far and changed linear outputs 6.77 times as much in RMS. Relative to AdamW its weight displacement was 28.23 times as large and its response change was 0.209 times as large. Its response cosine with AdamW was 0.0021. These probes use the damped step-497 input moments of a separate IAM trajectory. They measure local map changes. They cannot identify the causal contribution of individual layers or predict end-to-end behavior.

Training took 3,325 seconds on two H100s for the scaled model versus 3,755 seconds for IAM. It generated 530,118 versus 1,254,880 tokens. The shorter wall time comes with a much smaller generated workload. It cannot establish an infrastructure speedup.

## Evidence

The [development](development.tsv), [paired](pairs.tsv), [base outcome](by-base-outcome.tsv), [role](roles.tsv) and [training](training.tsv) tables cover the arms available at this comparison. The [checkpoint receipts](native.tsv) record the validated step-32 histories and policies. The [geometry](geometry.tsv) and [per-matrix products](layers.tsv) are for the scaled policy versus AdamW. See the [original measurement](../development-32/) for unscaled values and the measurement procedure. To reproduce from the preserved data, choose fresh output directories.

```sh
python -m experiments.iam_extension.repair_readout "$SCREEN" "$READOUT"
python -m experiments.iam_extension.repair_geometry "$SCREEN" "$SEED_8B" iam-x8 "$GEOMETRY"
```
