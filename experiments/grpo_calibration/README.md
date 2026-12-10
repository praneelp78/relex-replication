# MATH GRPO optimizer calibration

Start the pilot after reporting Figure 4's pretraining calibration. These are candidate RL settings and can be revised from that readout before either optimizer is trained. The pilot and confirmation use separate prompt sets for tuning and final evaluation.

The preparation script normalizes whitespace and letter case in the pinned MATH questions, excludes training questions present in the official test set, and removes duplicate training questions. It orders the remaining questions by SHA-256 and reserves 512 for development. The pinned files yield 6,986 fitting prompts, 512 development prompts and 5,000 official test prompts. The split receipt retains the original training indices.

The seed-1 pilot uses eight generations per prompt, either 8 or 32 prompts per update, and peak learning rates of 0.3, 1, 3, and 10 times the baseline rate of one millionth. Both optimizers have a constant LR, the same rollout budget of 6,400 completions and the same other recipe settings. Each optimizer/batch-size pair independently selects the LR with the highest final greedy development accuracy. Ties favor the lower LR.

The selector checks the optimizer recorded by the trainer and the evaluated checkpoint for every cell. The two arms share an evaluation recipe at the same batch size and LR, so that recipe alone cannot distinguish them. If any winning LR is the smallest or largest tested, selection stops before writing confirmation recipes. Extend the grid in that direction for both optimizers and both batch sizes, retaining all previous rates and the original data split. Complete the additional development runs before selecting again.

Confirmation uses the selected rates, eight generations per prompt, seeds 2 and 3, and 25,600 completions per run. Each pair shares the same seed and number of prompts per update. The official test set is scored at three predetermined milestones with the original greedy evaluator. Curves include accuracy against update count, completion count, actual generated tokens and training GPU-hours. The timer runs from training start through completion of each saved checkpoint on both ranks. It includes generation, backward passes, the optimizer update and checkpoint writes. Environment setup, model initialization before training, evaluation and queue time fall outside that measure. On resume, timing continues from the retained checkpoint. Test checkpoints use the same held-out questions at each milestone.

The planned batch-size comparison also changes how much experience each optimizer remembers. At the recipe’s β₂ of 0.999, AdamW’s squared-gradient half-life is about 693 updates, or 5,542 prompt draws at batch 8 and 22,170 at batch 32. This applies to IAM’s auxiliary AdamW weights as well. IAM refreshes its hidden-layer input statistic every 16 updates, corresponding to 128 or 512 prompt draws between refreshes. The fixed-rollout pilot runs for 100 or 25 updates, respectively. These counts describe the trial design. The comparable unit in pretraining was tokens, and its measured batch-one result came from a different model and objective. [Figure 4 loss dynamics](../paper_batch_size/README.md#interim-second-moment-calibration)

Submit each phase from the fork root. Both arms use the host NCCL transport and the vLLM reduction settings used to finish the fixed-rate GRPO runs on node B. The worker resumes from complete native checkpoints on that node. Its per-cell records under `/shared/sky/praneel/relex-grpo-calibration-20261207/results` include generations, per-item scores and the training history.

```sh
sky launch -y --async -i 5 --down -c relex-grpo-pilot experiments/grpo_calibration/engram.yaml
sky launch -y --async -i 5 --down -c relex-grpo-confirm --env PHASE=confirm experiments/grpo_calibration/engram.yaml
```

Run the second command after the completed pilot has been read and the search range checked.
