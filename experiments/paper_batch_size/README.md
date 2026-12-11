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
python3 code/readout.py figure4 --csv figure4/loss-by-configuration.csv --trial-csv figure4/trials.csv
```

The reader checks each terminal artifact against the pinned revision, resolved hyperparameter, effective batch size, training horizon, logged token counts and final validation record. A restarted worker skips terminal trials and restarts interrupted trials. The shortened hardware check is excluded.

**A finite loss can still be worse than uniform prediction.** The per-trial table preserves each original validation loss and flags three events independently. They are a nonfinite logged training loss, a training window entirely after warmup with mean loss above log(50,257) ≈ 10.825 nats per token, and a finite validation loss above that threshold. A run can recover from an early spike, so these counts overlap. The configuration table counts affected seeds and includes every finite validation loss in its mean and standard deviation. The separate `diverged_seeds` column counts nonfinite validation losses.

## Learning-rate selection across five seeds

**A warmup screen picked the largest peak learning rate in all 30 comparisons. It won on final validation in only 18.** These 90 full-length AdamW pretraining runs cover three neighboring rates at six batch sizes and five seeds. At 1,024 sequences per update, increasing peak LR from 0.00245 to 0.00372 lowered final loss by 0.0536 nats/token on average and helped all five seeds. At 4,096 it produced the largest early training advantage of any batch, yet raised final loss by 0.0586 on average and hurt four seeds. That recipe has only 285 updates, of which the first window covers 11.

Mean final validation loss in nats per token, with the best of the three means in bold. Each row averages five matched seeds.

| Sequences per update | LR 0.00161 | LR 0.00245 | LR 0.00372 | Seeds won by 0.00372 |
|---:|---:|---:|---:|---:|
| 4 | 3.72753 | **3.72167** | 3.72970 | 0/5 |
| 16 | 3.75123 | 3.75093 | **3.74783** | 3/5 |
| 64 | 3.76560 | 3.76008 | **3.74972** | 4/5 |
| 256 | 3.83745 | 3.78630 | **3.76680** | 5/5 |
| 1,024 | 4.13442 | 4.02901 | **3.97540** | 5/5 |
| 4,096 | 5.13292 | **5.09448** | 5.15305 | 1/5 |

![Paired changes in final validation loss by batch size. Four of five dots at batch 4,096 are above zero.](results/five-seed-lr/validation.svg)

We ranked the three rates by mean training loss in each successive 25M-token window and checked that choice against validation after roughly 598M tokens. Agreement rose from 18/30 in the first window to 23/30 in the second, fell to 12/30 around 125M tokens and reached 30/30 in the final three windows. **Waiting a little longer did not reliably improve the ranking.** We kept each logged interval intact, assigned it by its final token and weighted its mean by token count. The first window therefore covers 23.1M–24.4M tokens, all within the 5% warmup. The chart uses nominal window ends.

![Agreement of each training window with the final validation winner, across 30 matched comparisons](results/five-seed-lr/agreement.svg)

Only peak LR changed within a matched triple. Across batches, the first-moment half-life also changes, while the second-moment half-life stays at 10M tokens. This subset cannot locate the optimum over the full 13-rate grid or establish how to tune GRPO. The five seeds recur across batches, so the counts describe these recipes. [Per-seed validation losses](results/five-seed-lr/paired-seeds.tsv) · [Training windows and selection costs](results/five-seed-lr/training-windows.tsv) · [Agreement by window](results/five-seed-lr/by-window.tsv)

Reproduce from the fork root with [the diagnostic script](lr_diagnostics.py) and Kuva.

```sh
python -m experiments.paper_batch_size.lr_diagnostics /shared/sky/praneel/relex-paper-bench-20261207/figure4 experiments/paper_batch_size/results/five-seed-lr
```

## Second-moment memory across all seven batches and five seeds

**The longer of two AdamW second-moment half-lives gave lower final validation loss in 34 of 35 matched pairs.** That covers all 70 full-length runs at the two central settings. Fixed β₂ = 0.96946 remembers about 22 updates, so its memory in tokens grows with the batch. The other recipe always remembers 3.16M tokens. The better recipe changed with batch size. The sole exception to the longer-memory pattern came at batch 256, where the half-lives were closest and seed 4 favored the shorter one by 0.00108 nats/token.

Mean validation loss in nats per token over five seeds. Only the second-moment fields changed within a pair.

| Sequences per update | Token half-life at fixed β₂ | Loss at fixed β₂ | Loss at 3.16M tokens | Longer memory wins |
|---:|---:|---:|---:|---:|
| 1 | 11,442 | 4.88275 | **3.70676** | 5/5 |
| 4 | 45,769 | 4.34910 | **3.73100** | 5/5 |
| 16 | 183,075 | 4.01907 | **3.75502** | 5/5 |
| 64 | 732,300 | 3.82370 | **3.75733** | 5/5 |
| 256 | 2,929,199 | 3.77093 | **3.76900** | 4/5 |
| 1,024 | 11,716,795 | **3.94674** | 4.01978 | 5/5 |
| 4,096 | 46,867,180 | **5.13251** | 5.28434 | 5/5 |

**The training curves can agree across all five seeds and still give the wrong answer.** At batch 64 all five favored shorter memory through the first 24M tokens. All five favored longer memory in the window ending near 100M and every window thereafter. At batch 4,096 all five favored longer memory near 23M, shorter memory near 124M, then longer memory again from 323M through final validation. Each training point averages matched, token-weighted windows of roughly 25M tokens. Positive values mean lower loss with longer memory.

![Training loss differences for batches 64 and 4,096. At batch 4,096 the mean difference changes sign twice.](results/five-seed-moment-memory/reversals.svg)

At batch one, all five fixed-β₂ runs exceeded the loss of a uniform vocabulary predictor after warmup. Their last above-uniform windows ended between 410M and 440M tokens. All five eventually recovered below that threshold, yet their final loss averaged 1.176 nats/token higher than the longer-memory runs. A check for finite losses alone would miss this failure.

The five seeds recur across batches. These counts describe two settings on one pretraining model. They do not establish an optimal half-life across the full sweep or an optimizer ranking in GRPO. The earlier four-seed and single-seed analyses below are subsets of these runs. [Matched validation losses](results/five-seed-moment-memory/paired-seeds.tsv) · [840 per-seed training windows](results/five-seed-moment-memory/training-windows.tsv) · [Means and win counts by window](results/five-seed-moment-memory/by-window.tsv)

```sh
python -m experiments.paper_batch_size.moment_diagnostics /shared/sky/praneel/relex-paper-bench-20261207/figure4 experiments/paper_batch_size/results/five-seed-moment-memory --all-seeds
```

## Second-moment memory across four seeds

At the 158-trial readout, we had both central second-moment configurations at four matched seeds and five batch sizes (40 full runs). Only AdamW’s second-moment decay differed within each pair. One configuration fixed β₂ at 0.96946. The other kept its half-life at 3.16M training tokens as batch size changed. At each of the five batch sizes, **all four seeds favored the longer of the two memories at terminal validation**. At batch 4 the 3.16M-token setting reduced loss by 0.615 nats/token on average. At batch 1,024 the fixed decay corresponded to an 11.72M-token half-life and reduced loss by 0.074 on average. At batch 256 the two memories were close (2.93M and 3.16M), and the mean loss difference was just 0.0027. These comparisons address the central pair of settings in this pretraining model. The full hyperparameter grid is still running. [Matched endpoints for 20 seed and batch combinations](results/four-seed-moment-memory/paired-seeds.tsv) · [Seed ranges](results/four-seed-moment-memory/by-batch.tsv)

Early training would have selected the opposite setting on **all four seeds at batch 64 and all four at batch 256**. This compares token-weighted average training loss in the first roughly 25M tokens with held-out validation loss after about 598M training tokens. At batch 64 the final advantage for the longer memory ranged from 0.060 to 0.075 nats/token. The early metric and the terminal metric are recorded separately for every pair. [Early and terminal differences](results/four-seed-moment-memory/paired-seeds.tsv)

![Mean difference in terminal validation loss for two AdamW memory settings, compared on the same four seeds at each batch size](results/four-seed-moment-memory/validation.svg)

## Interim second-moment calibration

The central second-moment comparison has finished at **all seven batch sizes for seed 0**. At one 512-token sequence per update, lengthening AdamW’s second-moment half-life from 11,442 tokens to 3.16 million lowered final validation loss by **1.121 nats/token**. At 4,096 sequences per update, the same fixed decay (β₂ = 0.96946) spans 46.87 million tokens. It scored **5.154**, ahead of **5.244** with the 3.16M-token setting. The longer of the two memories had the lower final loss in all seven pairs. Each pair shared the initialization, token order, LR schedule and training horizon. Only the second-moment fields differed in its resolved configurations. These comparisons cover two choices per batch size and one training seed. [Measured settings and final losses](results/seed-0/second-moment-pairs.tsv)

![Final validation loss difference between the two AdamW second-moment settings at seven batch sizes](results/seed-0/second-moment-endpoints.svg)

| Sequences per update | Token half-life at fixed β₂ = 0.96946 | Validation loss at fixed β₂ | Validation loss at 3.16M-token half-life | Excess loss at fixed β₂ |
|---:|---:|---:|---:|---:|
| 1 | 11,442 | 4.844 | 3.723 | +1.121 |
| 4 | 45,769 | 4.346 | 3.733 | +0.612 |
| 16 | 183,075 | 4.016 | 3.758 | +0.258 |
| 64 | 732,300 | 3.821 | 3.758 | +0.063 |
| 256 | 2,929,199 | 3.770 | 3.769 | +0.002 |
| 1,024 | 11,716,795 | 3.943 | 4.001 | −0.059 |
| 4,096 | 46,867,180 | 5.154 | 5.244 | −0.090 |

At batch one, the fixed decay gives a squared-gradient observation half its original weight after about 22 updates. The 3.16M-token setting takes about 6,176 updates to halve that weight. The batch-one runs started at training losses of 8.38 and 8.34 over their first million tokens. At 166M tokens, the short-memory run reached **43.67** while the long-memory run was at **4.09** on the same tokens. By the last logged million-token window their losses were 4.84 and 3.73. Both completed all 1,168,575 updates. A finite final loss can conceal a prolonged period of instability. [All 598 matched training windows](results/seed-0/batch-one-training-loss.tsv)

![Training loss on matched text at one sequence per update under the two second-moment settings](results/seed-0/batch-one-training-loss.svg)

At batch 4,096, one update consumes 2,097,152 tokens. An observation loses half its influence after **1.51 updates** under the 3.16M-token setting and after **22.35 updates** under fixed β₂. The shorter memory had lower training loss in the windows ending at 48M through 300M tokens, including a 0.118-nat advantage near 174M. The longer memory took the lead in the next window, ending at 323M, and kept it through the final validation. All 14 seed-0 runs in this comparison finished with finite losses. For the GRPO calibration, this motivates recording how many rollouts a moving average covers at each batch size and checking whether the early ranking persists. [Matched training windows](results/seed-0/second-moment-traces.tsv)

![Training-loss differences for batches of 4 through 4,096 sequences](results/seed-0/second-moment-traces.svg)

At the first 30-trial readout, **30 of 1,820 trials** had completed. They cover the 28 central grid cells at seed 0 and two repeats at seed 1. At batch 64, the central LR recipe scored 3.7684 and 3.7546 at seeds 0 and 1, and the central β₁ recipe scored 3.7613 and 3.7539. Only the seed changed within each repeated recipe. [First 30 full-horizon results summarized by configuration](results/first-30-loss-by-configuration.csv)

The first 30 took 18.42 H100-hours summed from configuration logging through final evaluation, or 1.63 trials/H100-hour. The two workers now run on separate H100s. Each batch-one trial took about 66.6 minutes, compared with about 31–39 minutes for the other batch sizes in the first 24 trials. [Durations, hyperparameters and final losses for all 30 trials](results/first-30-trials.tsv)

The multi-batch training-loss curves pair each training log entry at the same token count within a batch size and take token-weighted means in approximately 25M-token windows. Each point is plotted at its last logged token. Regenerate the comparisons from the fork root with the persisted Figure 4 directory as the first argument.

```sh
python -m experiments.paper_batch_size.moment_diagnostics /path/to/figure4 experiments/paper_batch_size/results/seed-0 --seed 0
```

## Batch 64 across seeds and learning rates

At 64 sequences per update, extending the second-moment half-life from 0.73M to 3.16M tokens lowered final validation loss by **0.0633 nats/token on seed 0** (3.8214 to 3.7581) and **0.0695 on seed 1** (3.8296 to 3.7601). The shorter half-life had lower training loss over the first 24.4M tokens on both seeds. The longer half-life took the lead in the window ending at 49.8M tokens on seed 0 and 74.2M on seed 1, and retained it through the final validation. Within each seed, the two runs saw the same text in the same order. Across seeds, only the seed field changed for each recipe. [Paired validation losses](results/batch-64/paired-validation.tsv) · [Token-weighted training windows](results/batch-64/paired-training.tsv)

![Training-loss differences for the two AdamW second-moment half-lives on two seeds](results/batch-64/half-life-by-seed.svg)

The first peak-LR comparison at batch 64 also finished. Raising peak LR from 0.00070 to 0.00245 lowered seed-0 final validation loss from **3.8356 to 3.7684**. The higher LR had lower mean training loss in all 24 windows. Peak LR was the only resolved field that differed. This LR sweep holds second-moment half-life at 10M tokens, while the half-life sweep holds peak LR at 0.003. The effects were measured in separate recipes. Two tested LRs on one seed provide a direction for this slice of the grid. [Matched LR settings and validation losses](results/batch-64/paired-validation.tsv)

The first-moment comparison at the same batch size gave a smaller difference. At peak LR 0.003 and a fixed 10M-token second-moment half-life, shortening the **first**-moment half-life from 732,300 to 113,544 tokens (β₁ from 0.96946 to 0.8187) lowered seed-0 final validation loss from 3.7613 to 3.7557, a difference of **0.0056 nats/token**. Only the first-moment fields changed. A second seed for the shorter setting is pending. Across the four axes, **34 of 1,820 trials** had completed, all with finite final validation loss. [Paired first-moment settings and results](results/batch-64/paired-validation.tsv)

At the 38-trial readout, four full-horizon seed-0 runs at batch 64 differed only in second-moment decay. Extending its half-life from **3.5 to 17.2 to 22.3 to 96.5 updates** lowered final validation loss from **3.990 to 3.844 to 3.821 to 3.758**. All three shorter settings had lower mean training loss than the longest over the first 24.4M tokens. The best setting so far is at the long end of these four choices. All 38 completed trials had finite final losses. [Measured decays, token half-lives and final losses](results/batch-64/second-moment-four-settings.tsv)

Both paper workers share the Engram allocation pool with the GRPO evaluation. During the handoff for the 300-update MATH evaluation, the primary paper worker exited partway through seed 0’s batch-16 trial at peak LR 0.0007. Its last training log was at 73,555,968 tokens. The partial history was preserved separately on Engram, and the worker restarted that trial from initialization after scoring. The restarted run completed all 73,035 updates. Its full-horizon evaluation is included once in the grid. The second worker continued training throughout the handoff.

## Batch 16 across seeds and learning rates

At 16 sequences per update, extending AdamW’s second-moment half-life from 0.183M to 3.16M tokens lowered final validation loss from **4.0161 to 3.7584** on seed 0 and **4.0195 to 3.7579** on seed 1. By the training window ending at 49M tokens, the longer half-life had pulled ahead on both seeds and kept the lead for the rest of the 598M-token run. On the first 24M tokens, the seeds disagreed about which setting led. The final improvements of 0.258 and 0.262 nats/token at batch 16 were larger than the 0.063 and 0.070 measured at batch 64. The paper’s peak LR and the token memory implied by fixed β₂ both vary across these batch sizes. [Paired validation losses](results/batch-16/paired-validation.tsv) · [Training windows](results/batch-16/paired-training.tsv)

![Difference in training loss across two seeds and two batch sizes](results/batch-16/half-life-by-batch-and-seed.svg)

In the separate seed-0 learning-rate sweep at batch 16, raising peak LR from 0.00070 to 0.00245 improved final validation loss from **3.7675 to 3.7448**. The higher LR led in all 24 training windows, with its largest advantage in the first window (0.386 nats/token). This pair fixes the second-moment half-life at 10M tokens. At this readout 41 of 1,820 AdamW trials had completed, all finite at final evaluation. [Matched LR runs](results/batch-16/paired-validation.tsv)

## First- and second-moment decay at batches 16 and 64

On seed 0, raising **β₁** from 0.8187 to 0.96946 lowered final loss by **0.0106 nats/token** in the batch-16 recipe and raised it by **0.0056** in the batch-64 recipe. The two settings ranked in the same order as their respective endpoints in **all 24 matched training windows** at each batch size. The batch-16 recipe uses peak LR 0.002 and the batch-64 recipe uses 0.003. These results establish a difference between the two tested recipes. Additional seeds and a common-LR comparison would be needed to isolate an effect of batch size. [Resolved settings and validation losses](results/decay-batch-16-and-64.tsv) · [Token-weighted training windows](results/decay-batch-16-and-64-training.tsv)

![Training loss difference between shorter and longer first-moment memory at batch 16 and batch 64](results/first-moment-16-and-64.svg)

The corresponding change in **β₂** favored the longer memory in all 24 windows at both batch sizes. The final validation improvements were **0.2653** at batch 16 and **0.1685** at batch 64. Each comparison changes only the relevant moment decay and its equivalent token half-life. At this readout 45 of the planned 1,820 terminal losses were available and all 45 were finite. [Matched comparisons](results/decay-batch-16-and-64.tsv)

## Peak learning rate across three batch sizes

Raising peak LR from 0.00070 to 0.00245 improved final validation loss by **0.0227, 0.0672 and 0.2405 nats/token** in the batch-16, 64 and 256 recipes respectively. The higher rate led in all 24 matched training windows at each batch size. At batch 256 the loss gap was still 0.3446 nats/token in the window ending near 150M tokens. At batch 16 it had fallen to 0.0111 by then. [Full-horizon validation losses and resolved settings](results/peak-lr-by-batch.tsv) · [Matched training curves](results/peak-lr-by-batch-training.tsv)

| Sequences per update | Updates completed | Validation loss at LR 0.00070 | Validation loss at LR 0.00245 |
|---:|---:|---:|---:|
| 16 | 73,035 | 3.7675 | 3.7448 |
| 64 | 18,258 | 3.8356 | 3.7684 |
| 256 | 4,564 | 4.0256 | 3.7852 |

These six seed-0 runs each consumed approximately 598M training tokens. Within each pair, only peak LR differed. Across batches, the paper’s first-moment half-life rose from 60,000 to 200,000 to 1,000,000 tokens. The second-moment half-life was fixed at 10M tokens. This comparison measures sensitivity to the two tested LRs within each recipe. The full sweep is still running.

![Training loss difference between two peak learning rates on matched batches](results/peak-lr-by-batch.svg)
