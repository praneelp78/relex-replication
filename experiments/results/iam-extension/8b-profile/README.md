# Where 8B IAM spends its time after update 500

**The three covariance refreshes added an estimated 62 minutes over 48 updates, or 38.6% of wall time.** Almost all of the extra time (98.8%) fell outside the optimizer call. The first target for a speed test is collecting the activation statistics during the policy forward pass.

The unchanged Qwen3-8B-Base run uses four H100 PCIe GPUs. Every update draws eight completions for each of 32 Knights and Knaves prompts. Each GPU processes 64 microbatches of one completion. We measured three complete cycles from update 513 through 560, with refreshes at 513, 529 and 545.

| Window | Seconds per update | Optimizer seconds per update | Total tokens/s | Generated tokens/s | Useful MFU |
|---|---:|---:|---:|---:|---:|
| 45 ordinary updates | 120.1 | 52.8 | 2,593 | 2,012 | 5.19% |
| 3 refresh updates | 1,360.3 | 68.2 | 239 | 187 | 0.48% |
| All 48 including saves | 200.6 | 53.8 | 1,557 | 1,209 | 3.11% |

Five consecutive updates took a median **604 seconds** without a refresh and **1,835 seconds** with one. These are 33 and 11 overlapping windows on the synchronized clocks. The wall clock spans the end of step 512 to the end of 560 and includes saves at 525 and 550.

The [update clocks](timing.tsv) use the longest synchronized update time and longest optimizer time across ranks, collected separately. The excess compares each refresh with the mean of the other 15 updates in its cycle. On average that difference is 1,240.2 seconds, with only 15.4 extra optimizer seconds. The remaining time includes generation, the policy forward and backward passes, activation hooks and synchronization. Sequence lengths vary. This comparison cannot attribute every extra second to the hooks.

## A closer look at one refresh and the next five updates

| Update | Full update time | Total tokens/s | Useful MFU | GPU activity | CPU PSI some | I/O PSI some | Memory PSI some |
|---|---:|---:|---:|---:|---:|---:|---:|
| 545, refresh | 1,366.3 s | 235 | 0.47% | 13.6% | 0.124% | 0.065% | 0% |
| 546–550, ordinary mean | 121.5 s | 2,610 | 5.22% | 84.6% | 0.191% | <0.001% | 0% |

The [sampler](../gram-profile/sample.py) recorded 2,100 one-second observations starting December 15 at 14:56:16 UTC. [Device activity and Linux pressure stall information](pressure.tsv) cover only the **last 691 seconds of 545**, then 606 seconds of 546–550. We grouped samples by the last completed update and stopped before the checkpoint write following 550. Low cgroup pressure leaves synchronous copies, CPU work and rank synchronization as possible constraints. GPU activity measures time with work on the device.

Useful MFU estimates one rollout forward plus one policy forward and backward pass. We multiply prompt and generated tokens by eight times 7,568,405,504 non-embedding parameters, then divide by elapsed seconds and the aggregate dense BF16 peak of four GPUs at 756.5 TFLOP/s each. This proxy excludes padding, recomputation, extra attention costs and optimizer arithmetic.

## Why test fewer host copies?

The [production observer](https://github.com/praneelp78/relex-replication/blob/67855a1d0ca3122cde4224ef3a736ee1ab85e29c/relex_replication/input_aware_muon.py) shares inputs across Q/K/V and gate/up projections. The step-550 optimizer state contained 252 matrix references to 144 distinct square FP32 factors. Of those, 108 had width 4,096 and 36 had width 12,288. Together their input Gram matrices occupy 27 GiB per rank per microbatch.

With the current host accumulator, each refresh copies **6.75 TiB of Gram matrices from GPU to host** (27 GiB × 64 microbatches × 4 ranks, 36,864 copies). Moving the sums back for reduction adds 108 GiB. These are [tensor sizes calculated from the code](payload.tsv). PCIe samples include other traffic and cannot directly measure those totals.

The next isolated experiment should [buffer activation rows](../../../../relex_replication/staged_gram.py) in groups of four microbatches. This keeps the original order of FP32 products and additions. It would move 1,728 GiB of running sums in each direction. Assuming BF16 inputs, even sending every valid row both ways at step 545 would add at most 1,057 GiB for 320,448 tokens. The last microbatch of each group stays local. These counts exclude parameters, factors, gradients and other communication. Timing and numerical agreement still require a distributed test.

Memory limits the group size. With four ranks and a 4,096-token cap, the additional pending BF16 rows could occupy 81 GiB for groups of four, 189 GiB for eight or 405 GiB for sixteen. The existing 420 GiB allocation reached 326 GiB of sampled cgroup memory including file cache. GPU allocations peaked at 66.6 GiB with 76.1 GiB reserved. Verify actual input dtypes, host headroom, GPU workspace and the [fixed-gradient checks](../gram-profile/#distributed-follow-up) before trying the full batch on a separate allocation. Both long runs keep their existing settings.

## Does learning continue?

The [training samples](training.tsv) show 9,137–9,162 correct answers out of 15,360 (59.49–59.65%) in updates 441–500 and 10,046 of 15,360 (65.40%) in 501–560. Mean completion length changed from 945 to 950 tokens. The bounds reflect all answer counts compatible with the logged reward mean and sample standard deviation. These windows used different training prompts. Measuring the performance ceiling requires scoring the same held-out questions at successive checkpoints.

The [reward group analysis](../reward-groups/) checks how often GRPO could compare a correct assignment to an incorrect one through step 575.

## Reproduce

From the repository root, run `PYTHONPATH=. python experiments/results/iam-extension/8b-profile/report.py`. It validates the [clock records](steps.jsonl) against planned prompt totals and the [compressed samples](samples.jsonl.gz) against their uncompressed SHA-256. It also reads the [earlier training history](../../8b-kk/iam/training-updates.tsv) and regenerates the four tables.

The first 50 continuation records matched the step-550 native trainer history (SHA-256 `2794ab020335b68b879f82ddae186b148bff3955b7b5ddbe0254d7b16b2eda3c`). Matrix counts came from inspecting the corresponding optimizer state on CPU. This report includes the dimensions used for the transfer calculations and excludes the model and optimizer checkpoints.
