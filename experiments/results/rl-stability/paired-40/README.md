# Matched on-policy reward through update 40

Each optimizer generated 10,240 completions across 40 updates. Input-Aware Muon received a correct-answer reward on 3,931 completions (38.39%). AdamW received it on 3,965 (38.72%). These are on-policy samples from one seed per arm. The step-40 greedy held-out evaluation is a separate measurement.

The Input-Aware Muon checkpoint has zero nonfinite weights and optimizer entries. All 196 input-metric factors have finite, positive diagonals. The AdamW reward series was recovered from the training history retained in native checkpoint 90 and truncated at update 40. Its step-40 optimizer state was already rotated out of the native checkpoint directory. [Input-Aware Muon audit](../iam-40.json) · [AdamW training history](adamw-history.json)

![Five-update mean reward for both optimizers](training-reward.svg)
