# Figure 4 batch-size calibration

This Engram run reproduces the four released 30M-active-parameter Adam hyperparameter sweeps in Figure 4 of Marek et al. The axes are peak learning rate, first-moment decay, second-moment decay and second-moment half-life in tokens. Each axis has 13 values, seven batch sizes and five seeds, totaling 1,820 full-horizon trials. The separate optimizer-comparison, robustness and larger-model experiments in the paper are outside this grid. [Paper](https://arxiv.org/abs/2507.07101) · [Pinned sweep definitions](https://github.com/martin-marek/batch-size/tree/3558304a0a3e97c616ec3dfedae155fb6b937ba7/pretraining/runs/lm30m/hparam_scaling)

Each trial uses the authors’ JAX trainer and Hydra configuration, including context length 512, a target of 598,310,400 FineWeb-Edu training tokens, 20 million validation tokens, and full-batch rounding. The loader shuffles at the microbatch level as in the release. The input consists of the first seven 100M-token shards with their headers stripped. The prepared file on Engram has SHA-256 `16fc2ebad58439a3f67fc2079ec59fcf622f0e7e1d5b830a04566a12b6a31c9d`. On H100 the authors’ trainer selects its GPU attention implementation. The wrapper replaces W&B logging with local training metrics and a final validation loss. [Pinned dataset](https://huggingface.co/datasets/kjj0/finewebedu10B-gpt2/tree/440d9d739f970c5d80492e12e81d63d60622ca30)

The persistent run directory is `/shared/sky/praneel/relex-paper-bench-20261207`. Its `upstream/` contains the pinned upstream pretraining sources and a `REVISION` file. Its `code/` contains the runner, data preparation scripts and `requirements-h100.txt` from this directory. The package versions came from the first H100 worker. Submit the staged run from the fork root.

```sh
sky launch -y --async --retry-until-up -i 5 --down -c relex-paper-bench experiments/paper_batch_size/engram.yaml
```

Additional single-H100 workers can share the same sweep directory on either node. Each training process holds a POSIX record lock on its trial and checks for an existing terminal result after acquiring it. We verified mutual exclusion from both Engram nodes, where the same files are accessed over local ext4 and NFS. Workers skip busy trials, and interrupted trials remain available for replay. A worker can visit a second seed first to collect matched seeds earlier. The starting seed affects scheduling only.

```sh
sky launch -y --async --retry-until-up -i 5 --down -c relex-paper-bench-s1 --env FIRST_SEED=1 experiments/paper_batch_size/engram.yaml
```

Run the reader from the persistent run directory to verify progress and write a per-configuration loss table.

```sh
python3 code/readout.py figure4 --csv figure4/loss-by-configuration.csv
```

The reader checks each terminal artifact against its expected optimizer-step count and source revision. It counts divergent final losses separately. Inspect the divergence counts when interpreting means across finite seeds. Comparing across batch sizes uses the matched token horizon. A terminal evaluation includes both the training trajectory and the final held-out loss in the trial directory. A restarted worker skips trials with terminal artifacts and restarts the interrupted trial. The shortened hardware check has its own directory and contributes zero trials to the result count.

## Interim second-moment calibration

At **one 512-token sequence per update**, changing AdamW’s second-moment half-life from 11,442 tokens to 3.16 million reduced final validation loss from **4.844 to 3.723 nats/token**. The gain fell to 0.612 at batch size 4 and 0.002 at batch size 256. At batch size 1,024 the ranking reversed. Fixed β₂ then spans 11.72 million tokens and gave a loss of 3.943, versus 4.001 at 3.16 million tokens. Of these two settings, the one that remembers more tokens had the lower validation loss at each of the six batch sizes. Both arms within each pair used the same initialization, token order, learning-rate schedule and training horizon. Their resolved configurations differed only in the second-moment fields. This is seed 0 at the central value of each of the two published grids. The full sweep and its cross-seed estimates are pending. [Measured settings and final losses](results/seed-0/second-moment-pairs.tsv)

| Sequences per update | Token half-life at fixed β₂ = 0.96946 | Validation loss at fixed β₂ | Validation loss at 3.16M-token half-life | Excess loss at fixed β₂ |
|---:|---:|---:|---:|---:|
| 1 | 11,442 | 4.844 | 3.723 | +1.121 |
| 4 | 45,769 | 4.346 | 3.733 | +0.612 |
| 16 | 183,075 | 4.016 | 3.758 | +0.258 |
| 64 | 732,300 | 3.821 | 3.758 | +0.063 |
| 256 | 2,929,199 | 3.770 | 3.769 | +0.002 |
| 1,024 | 11,716,795 | 3.943 | 4.001 | −0.059 |

At batch one, the fixed decay gives a squared-gradient observation half its original weight after about 22 updates. The 3.16M-token setting takes about 6,176 updates to halve that weight. The batch-one runs started at training losses of 8.38 and 8.34 over their first million tokens. At 166M tokens, the short-memory run reached **43.67** while the long-memory run was at **4.09** on the same tokens. By the last logged million-token window their losses were 4.84 and 3.73. Both completed all 1,168,575 updates. A finite final loss can conceal a prolonged period of instability. [All 598 matched training windows](results/seed-0/batch-one-training-loss.tsv)

![Training loss on matched text at one sequence per update under the two second-moment settings](results/seed-0/batch-one-training-loss.svg)

An early loss check can also miss the effect. At batch size 16 the fixed decay produced 0.015 nats/token *lower* mean training loss over the first roughly 25M tokens. By 100M tokens its trailing-window loss was 0.186 *higher*, and the final held-out gap was 0.258. All twelve runs finished with finite losses. For the planned GRPO calibration this motivates tracking how many rollouts each moving average covers when batch size changes. These pretraining runs measure AdamW. IAM’s hidden matrices use an activation metric, and its auxiliary parameters use AdamW. [Training windows](results/seed-0/second-moment-traces.tsv)

![Excess training loss at fixed second-moment decay for five batch sizes from 4 to 1,024 sequences](results/seed-0/second-moment-traces.svg)

The first 17 completed trials on one H100 took a median 31.6 minutes from resolved-config logging to final evaluation (range 30.7–38.9). Across those intervals the worker completed 1.82 trials per GPU-hour. At the six-pair readout, the first 24 trials used 15.36 H100-hours in those intervals (1.56 trials/H100-hour). Each of the four batch-one trials took about 66.6 minutes. All 24 of 1,820 trials had finite validation loss, and the worker had begun the batch-4,096 settings. [Per-trial durations](results/seed-0/runtime-first-24.tsv)

The curves pair each training log entry at the same token count within a batch size and take token-weighted means in approximately 25M-token windows. Each point is plotted at its last logged token. Regenerate the comparisons from the fork root with the persisted Figure 4 directory as the first argument.

```sh
python -m experiments.paper_batch_size.moment_diagnostics /path/to/figure4 experiments/paper_batch_size/results/seed-0 --seed 0
```
