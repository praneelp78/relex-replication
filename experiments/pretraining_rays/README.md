# Pretraining along the activation ellipsoid

Does a larger hidden-weight step lower next-token loss on text the optimizer has never seen? This pilot measures the response to one ordinary update at eight points during language-model pretraining. Its primary comparison is within each optimizer on the same fresh text. The three arms are AdamW, PyTorch Muon with momentum 0.95 and Nesterov updates, and the GRPO implementation of Input-Aware Muon with its 16-update metric refresh. Muon and IAM use AdamW for embeddings and norms. The initial pilot uses one learning rate of 0.0003 and zero weight decay throughout.

The model is a randomly initialized four-layer Llama with width 128, four attention heads and tied embeddings. Each arm gets the same seed, initial weights and 256 batches of eight 128-token sequences from the pinned Figure 4 FineWeb-Edu corpus. Records contain 129 tokens so every prediction target stays inside its own record. Training samples without replacement from the first 80% of the records. Each probe uses four previously unseen batches from the next 10% and evaluates every candidate on those same batches. The final 10% is reserved for confirmation. SHA-256 digests over the consumed training and development token streams verify the match across arms. This short pilot measures local behavior early in training.

## The measurement

For each hidden linear map, let ΔW be its ordinary update and let L be the Cholesky factor of its **current** input second moment with the training ridge. The layer radius is the largest singular value of ΔW L multiplied by √(input width / output width). The model radius is the maximum over hidden layers. A common scalar multiplies every hidden update to reach a requested radius. Embedding and normalization updates keep their ordinary values. The pilot also scores the unchanged model, the auxiliary-only update, and the exact ordinary update. It restores the ordinary weights after every probe and continues that trajectory.

Each probe records fresh-batch losses, realized radii from the materialized weights, the ordinary radius of every layer, and separate diagnostic and ordinary training times. For IAM it also measures the ordinary update on the optimizer’s stored ellipsoid. At a refresh these metrics should agree. Between refreshes their ratio measures how much the cached metric understates or overstates this particular update on current inputs. Both batch variation and changing model weights can affect the ratio. Each arm runs in FP32. The implementation records synchronized device times, and diagnostic time includes covariance measurement, factorization, spectral norms and all additional forward passes.

## Selection and confirmation

The pilot visits updates 1, 8, 16, 33, 72, 128, 241 and 256. For each optimizer, the reader chooses the absolute radius with the lowest mean paired development loss relative to the ordinary step at updates 1, 16, 72 and 241. It checks that radius at the four intervening or later held-out probe steps. A lower mean loss and improvement at three or more check steps advance the candidate. A qualifying edge winner calls for extending the radius grid before confirmation. These checks share a training trajectory and describe one seed.

Confirmation requires fresh training and held-out losses along ordinary and radius-controlled trajectories. A fixed hidden-learning-rate control gets the same development tuning opportunity and ordinary auxiliary learning rate. This control tests whether a gain is explained by using a larger constant step. Timing must include the per-update cost of enforcing the radius, plus any online probe batches the method uses. The analysis will compare tokens and elapsed time to matched held-out loss. A speedup claim requires an improvement in the independent trajectory comparison.

The staged pilot uses one Engram H100. Its run and result reader are reproducible from the fork. The source bundle and SHA-256 manifest live under `/shared/sky/praneel/relex-lm-rays-20261208/source`. Short CPU checks use the same entry point with `--smoke --device cpu` and have a separate output directory.

```sh
sky launch -y --async --retry-until-up -i 5 --down -c relex-lm-rays experiments/pretraining_rays/engram.yaml
python -m experiments.pretraining_rays.select /shared/sky/praneel/relex-lm-rays-20261208/results
```
