# Ordinary GRPO training on MATH

These checkpoints come directly from training Qwen2.5-Math-1.5B. Both optimizers use a constant learning rate of 0.000001, a global gradient-norm clip of 1, and 32 prompts with eight sampled completions per prompt and update. Each training run uses two Engram H100s and seed 1. Greedy held-out evaluation uses the same 5,000 MATH questions as the extrapolation benchmark.

The [checkpoint summary](checkpoint-summary.tsv) counts nonfinite values across every serialized policy weight and optimizer tensor. It also records nonfinite training metrics, invalid Cholesky diagonals, and the global L2 weight displacement divided by the base model's L2 norm. The per-checkpoint JSON files contain the logged gradient norms, loss, training reward, completion lengths, token entropy, policy clipping, and KL estimate against the reference policy. Training reward is the fraction of sampled completions accepted by the training answer checker. The chart averages five successive updates and ends at the latest checkpoint audited in both arms.

![Five-update mean training reward for Input-Aware Muon and AdamW](training-reward.svg)

At update 20, all 1,543,714,304 serialized policy weights were finite in both arms. All 196 Input-Aware Muon FP32 master weight matrices and all 196 activation factors were finite. Every factor had a positive diagonal. Two layers needed FP64 factorization at update 17. Both succeeded with the original ridge. [Production recovery record](../numerical-validation.json).

The unextrapolated Input-Aware Muon checkpoint at step 25 scored 2,357/5,000 (47.14%), exactly the accuracy of the base policy. It corrected 157 of the base errors and introduced 157 new errors on previously correct answers.
