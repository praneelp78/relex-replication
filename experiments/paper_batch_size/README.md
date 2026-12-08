# Figure 4 batch-size calibration

This Engram run reproduces the four released 30M-active-parameter Adam hyperparameter sweeps in Figure 4 of Marek et al. The axes are peak learning rate, first-moment decay, second-moment decay and second-moment half-life in tokens. Each axis has 13 values, seven batch sizes and five seeds, totaling 1,820 full-horizon trials. The separate optimizer-comparison, robustness and larger-model experiments in the paper are outside this grid. [Paper](https://arxiv.org/abs/2507.07101) · [Pinned sweep definitions](https://github.com/martin-marek/batch-size/tree/3558304a0a3e97c616ec3dfedae155fb6b937ba7/pretraining/runs/lm30m/hparam_scaling)

Each trial uses the authors’ JAX trainer and Hydra configuration, including context length 512, a target of 598,310,400 FineWeb-Edu training tokens, 20 million validation tokens, and full-batch rounding. The loader shuffles at the microbatch level as in the release. The input consists of the first seven 100M-token shards with their headers stripped. The prepared file on Engram has SHA-256 `16fc2ebad58439a3f67fc2079ec59fcf622f0e7e1d5b830a04566a12b6a31c9d`. On H100 the authors’ trainer selects its GPU attention implementation. The wrapper replaces W&B logging with local training metrics and a final validation loss. [Pinned dataset](https://huggingface.co/datasets/kjj0/finewebedu10B-gpt2/tree/440d9d739f970c5d80492e12e81d63d60622ca30)

The persistent run directory is `/shared/sky/praneel/relex-paper-bench-20261207`. Its `upstream/` contains the pinned upstream pretraining sources and a `REVISION` file. Its `code/` contains the runner, data preparation scripts and `requirements-h100.txt` from this directory. The package versions came from the first H100 worker. Submit the staged run from the fork root.

```sh
sky launch -y --async --retry-until-up -i 5 --down -c relex-paper-bench experiments/paper_batch_size/engram.yaml
```

Additional single-H100 workers can share the same sweep directory on either node. Each training process holds a filesystem lock on its trial and checks for an existing terminal result after acquiring it. Workers skip busy trials, and interrupted trials remain available for replay. A worker can visit a second seed first to collect matched seeds earlier. The starting seed affects scheduling only.

```sh
sky launch -y --async --retry-until-up -i 5 --down -c relex-paper-bench-s1 --env FIRST_SEED=1 experiments/paper_batch_size/engram.yaml
```

Run the reader from the persistent run directory to verify progress and write a per-configuration loss table.

```sh
python3 code/readout.py figure4 --csv figure4/loss-by-configuration.csv
```

The reader checks each terminal artifact against its expected optimizer-step count and source revision. It counts divergent final losses separately. Inspect the divergence counts when interpreting means across finite seeds. Comparing across batch sizes uses the matched token horizon. A terminal evaluation includes both the training trajectory and the final held-out loss in the trial directory. A restarted worker skips trials with terminal artifacts and restarts the interrupted trial. The shortened hardware check has its own directory and contributes zero trials to the result count.
