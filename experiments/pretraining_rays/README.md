# Pretraining along the activation ellipsoid

Does a larger hidden-weight step lower next-token loss on text the optimizer has never seen? This pilot measures the response to one ordinary update at eight points during language-model pretraining. Its primary comparison is within each optimizer on the same fresh text. The three arms are AdamW, PyTorch Muon with momentum 0.95 and Nesterov updates, and the GRPO implementation of Input-Aware Muon with its 16-update metric refresh. Muon and IAM use AdamW for embeddings and norms. The initial pilot uses one learning rate of 0.0003 and zero weight decay throughout.

The model is a randomly initialized four-layer Llama with width 128, four attention heads and tied embeddings. Each arm gets the same seed, initial weights and 256 batches of eight 128-token sequences from the pinned Figure 4 FineWeb-Edu corpus. Records contain 129 tokens so every prediction target stays inside its own record. Training samples without replacement from the first 80% of the records. Each probe uses four previously unseen batches from the next 10% and evaluates every candidate on those same batches. The final 10% is reserved for confirmation. SHA-256 digests over the consumed training and development token streams verify the match across arms. This short pilot measures local behavior early in training.

## H100 pilot results

**Plain Muon benefited from taking a larger step along its update direction at all four check updates. Input-Aware Muon’s development-selected radius increased average check loss.** Each check point used four fresh minibatches. The model had 7,286,016 parameters and trained on 262,144 prediction targets per arm. All three arms consumed identical training and development tokens. The model initialization, training seed and ordinary learning rate (0.0003) were shared. [Frozen pilot sources](https://github.com/praneelp78/relex-replication/tree/b83a149/experiments/pretraining_rays) · [Per-step ray measurements](results/fresh-batch-loss.tsv)

| Optimizer | Selected radius | Mean check loss change (nats/token) | Check steps improved | Ordinary training (s) | Diagnostics (s) |
|---|---:|---:|---:|---:|---:|
| AdamW | 0.03 | +0.00267 | 0/4 | 1.91 | 7.66 |
| Muon | 0.03 | −0.02423 | 4/4 | 3.87 | 7.44 |
| Input-Aware Muon | 0.0001 | +0.00350 | 3/4 | 6.16 | 9.28 |

The ordinary IAM trajectory learned over these 256 updates. All three models started at 10.859 nats/token on the initial fresh text. On the four shared development minibatches at update 256, ordinary AdamW scored **7.499**, IAM **7.705**, and plain Muon **7.739**. AdamW had lower loss than IAM on each of those four minibatches. These endpoints use one shared learning rate and 4,096 development targets. [Endpoint losses in the recorded curves](results/fresh-batch-loss.tsv)

Each loss change is relative to that optimizer’s own ordinary update on the same fresh text. Muon’s selected radius enlarged its hidden-weight update by 8.7–15.9× at the four check points. The improvements ranged from 0.00478 to 0.05122 nats/token. Its best selection radius was the largest tested, triggering a wider search. All six candidate radii shrank AdamW’s ordinary step at every probe, so the AdamW result only addresses smaller steps. IAM’s selected radius shrank its ordinary step at all four checks. Three small gains were outweighed by a 0.01460-nat/token loss increase at update 8. Every tested absolute IAM radius had a positive mean loss change on the four check points. [Paired loss changes at the selected radii](results/selected-checks.tsv) · [Selection and timing](results/pilot/selection.json)

![Change in fresh-batch loss versus each ordinary optimizer step](results/selected-checks.svg)

**IAM’s cached ellipsoid substantially understated the update radius on current inputs between refreshes.** At the three sampled refresh steps, the two measurements agreed. At the five other sampled steps, the current-batch model radius was 36–179× the stored-metric radius. The model radius takes the maximum over 28 hidden matrices. Median layer-wise ratios were 7.5–14.6×, and an attention output projection had the largest current-batch radius in all five cases. This compares the same materialized weight change on two input distributions. Both changing weights and the choice of training batch can contribute. [Layer summaries and refresh ages](results/iam-radius.tsv) · [All measured layer radii](results/pilot/input-aware-muon.json)

![Ratio of current-batch to cached IAM update radius across eight sampled steps](results/iam-radius.svg)

These are local perturbations during a single short training run per optimizer. Every trajectory continued with its ordinary update after measurement. Establishing faster pretraining requires training with the intervention and measuring time to the same held-out loss.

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


## Muon follow-up

**Extending the search selected a radius of 0.3. It improved fresh-text loss at updates 8 and 33, then raised it at 128 and 256.** The original winner, 0.03, reproduced its smaller gains at all four updates. The extended run replayed the same token streams and reproduced every original loss measurement exactly. [Raw H100 measurements](results/muon-extension/muon-extended.json) · [Selection and replay check](results/muon-extension/extended-selection.json)

| Radius | Update 8 | Update 33 | Update 128 | Update 256 | Mean loss change |
|---:|---:|---:|---:|---:|---:|
| 0.03 | −0.02955 | −0.05122 | −0.01137 | −0.00478 | −0.02423 |
| 0.3 | −0.11660 | −0.17007 | +0.01016 | +0.06654 | −0.05249 |

Entries are nats per token relative to the ordinary Muon update. Negative values favor extrapolation. Radius 0.3 reduced loss on every minibatch at the first two checks and raised it on every minibatch at update 256. The four selection updates favored 0.3 by an average of 0.07194 nats/token over ordinary Muon. Its two successful check updates fell short of the three required to start trajectory confirmation. The experiment stopped without using the reserved test text or measuring wall-clock time to a target loss. [Paired loss changes](results/muon-extended-checks.tsv) · [Source checksums](results/muon-extension/source.SHA256SUMS)

![Fresh-text loss change after plain Muon updates at two radii](results/muon-extended-checks.svg)

The widened Muon probe retains the original grid and adds radii of 0.1, 0.3, 1, 3 and 10. It checks the replay against the original token digests and fresh-batch losses. An interior radius that passes the original check criterion advances to full trajectories. An edge winner is reported for further bracketing.

For trajectory tuning, the radius grid also includes the median ordinary Muon radius at the four original selection steps. The constant-hidden-LR grid uses the same candidate values divided by that reference, including a multiplier of exactly 1. Each setting trains for 256 updates on the same development-phase training stream. Selection minimizes final development loss over 16 fixed minibatches (16,384 targets), independently for each policy. Both use a constant auxiliary AdamW learning rate of 0.0003. The runner records any numerical divergences. A boundary winner defers the held-out comparison.

Confirmation restarts ordinary Muon, the selected constant hidden LR and the selected current-batch radius from the same initialization using a new shared training sequence. It scores the reserved final 10% of the corpus at update 0 and every 16 updates on the same 16 minibatches. Predetermined loss targets are 9, 8 and 7.75 nats/token. The first observed crossing reports updates, targets processed, and training seconds including per-update geometry, with end-to-end loop and metric times recorded separately. All three policies use warmed kernels on the same H100. This comparison covers single-seed, early-training behavior at this model and batch size. [Trajectory implementation](followup.py)

Reproduce the figures from the recorded runs with the following command.

```sh
python -m experiments.pretraining_rays.report experiments/pretraining_rays/results/pilot experiments/pretraining_rays/results --extension experiments/pretraining_rays/results/muon-extension
```
