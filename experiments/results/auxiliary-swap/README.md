# Which weights explain the archived IAM extrapolation failure?

Two policies constructed from one-step Input-Aware Muon extrapolations on Qwen2.5-Math-1.5B differed by 30.96 percentage points on MATH. The archived policy scaled differences between saved BF16 checkpoints and scored 34.86%. A reconstruction with the hidden unit step also rounded before extrapolation scored 65.82%. Both contained 196 hidden matrices updated by IAM and 142 other tensors updated by AdamW. These comprise the token embedding, normalization weights and attention projection biases. We exchanged that entire auxiliary group between the two saved policies and evaluated all four combinations on the same 5,000 questions using greedy decoding. [Construction and bitwise verification](../../auxiliary_swap.py) · [Parent and hybrid fingerprints and tensor names](checkpoints.json)

| Hidden matrices | Auxiliary tensors | Correct | MATH accuracy | Hit token cap | Heavy repetition |
|---|---|---:|---:|---:|---:|
| Archived | Archived | 1,743 | 34.86% | 43.84% | 43.32% |
| Archived | Reconstructed | 3,290 | 65.80% | 3.30% | 2.92% |
| Reconstructed | Archived | 1,672 | 33.44% | 46.18% | 45.68% |
| Reconstructed | Reconstructed | 3,291 | 65.82% | 3.72% | 3.16% |

![Each pair of bars shows how MATH accuracy changes when the auxiliary tensors are replaced with a different checkpoint’s tensors.](accuracy.svg)

**With the archived hidden matrices fixed, the reconstructed auxiliary weights recovered 30.94 points.** They repaired 1,798 answers and broke 251, with a paired 95% interval of +29.39 to +32.49 points. With the reconstructed hidden matrices fixed, the same auxiliary substitution recovered 32.38 points (+30.81 to +33.95). Both results exceeded the 15.48-point threshold recorded before scoring. The token-cap rate fell by 40.54 and 42.46 points on the respective hidden backgrounds. [Prespecified prediction](https://github.com/praneelp78/relex-replication/blob/37ddf0c6b5055c94dd378624e12b3df843a6a41e/experiments/results/README.md) · [Paired correctness, cap and repetition effects](paired-effects.tsv)

Switching only the hidden matrices from archived to reconstructed changed accuracy by −1.42 points with archived auxiliary weights (−2.15 to −0.69), and by +0.02 with reconstructed auxiliary weights (−0.68 to +0.72). The difference between these effects was +1.44 points (+0.43 to +2.45). The largest effect in both backgrounds came from which auxiliary weights the policy received. The 34.86% checkpoint therefore gives weak evidence against IAM’s hidden update direction. The swap identifies a group of saved weights at inference. Which individual tensors matter, and which training or construction choices produced their differences, remain open. The intervals describe variation across the 5,000 matched questions in this model comparison. [Per-question outcomes](item-outcomes.tsv) · [Scores and generation hashes](checkpoints.tsv) · [Ordinary 500-update RL comparison](../rl-stability/README.md#greedy-held-out-accuracy)
