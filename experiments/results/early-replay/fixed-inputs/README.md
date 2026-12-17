# Why do early query updates respond more to later answers?

**The later policy uses different tokens.** In the first attention layer the input to the query projection is just a token embedding followed by RMS normalization. We could therefore change the text and the weights that encode it independently. For the low-variance half of IAM's first 100 updates, the later text increased the response by **126.5%** with the embeddings and normalization frozen. Changing those weights while holding the text fixed increased it by **1.1%**.

![The lowest-variance half responds much more to later token frequencies than to later embeddings in three comparisons.](mix.svg)

**[How the first 55 updates add up](first-55.md).** IAM made the larger change on 21 of the last 23 updates. Its steps partly cancelled earlier movement, while AdamW’s tended to reinforce it.

**[Both optimizers through 100 updates](first-100.md).** Changing only the text increased the first query’s low-variance response by 2.265× for IAM and 2.274× for AdamW. Across the whole network, AdamW’s lead in cumulative response magnitude narrowed from 37.05× to 19.26×.

## Change one thing at a time

We froze the first query's BF16 weight difference from the base to each endpoint. We kept the lowest-variance half of input directions from IAM's step-33 training batch, using the [recovered projectors](../README.md#recovering-the-same-input-directions-for-the-adamw-control). Both optimizers used the **same IAM inputs**. This measures their changes on a common distribution. AdamW's own generations will differ.

Start with the IAM step-100 embeddings, normalization and greedy answers to the same 498 held-out puzzles. Each column gives RMS response relative to that starting point. The last two columns change the text only and check sensitivity to answer length and the largest contributing token type.

| Frozen change | Step-500 weights only | Step-500 text only | Both | Equal weight per puzzle | Omit top token |
|---|---:|---:|---:|---:|---:|
| IAM 1–32 | 1.073× | 2.227× | 2.261× | 2.161× | 2.142× |
| AdamW 1–32 | 1.017× | 2.271× | 2.279× | 2.209× | 2.180× |
| IAM 1–100 | 1.011× | 2.265× | 2.271× | 2.209× | 2.177× |

The response increased on 461, 459 and 462 of the 498 puzzle pairs respectively when we changed only the text. The largest contributor to the change in squared response in each case was token 14822, `" Step"`, which occurred 27 times in the early answers and 1,878 times in the late answers. It accounted for about 11% of the net energy increase. We identified this token after measuring the responses.

The result also holds with the changes made in the opposite order. At the step-500 embeddings and normalization, swapping only the text gave 2.108×, 2.240× and 2.246×. The prompt-only control is different. On the identical puzzle prompts, moving from step 100 to 500 increased the bottom-half response of the first 32 IAM updates by 43.4%, versus 13.3% for AdamW. Representation drift matters for some inputs.

**Scope.** We retokenized the visible greedy answers with the pinned tokenizer, giving 404,848 and 476,138 tokens. We did not retain exact generation IDs or stop tokens. We verified prompt lengths on every item and used all 135,934 prompt tokens separately. The ratios use mean squared output per token before taking the square root. Length alone cannot cause a proportional increase. The equal-puzzle calculation averages the within-puzzle means instead. Removing a token type drops it from both samples and renormalizes the two counts. These are offline measurements on held-out text. The [earlier results](../README.md#exact-eigenspaces-of-the-largest-early-movements) used sampled training batches, which gave different ratios. Neither replay establishes the effect of these directions on accuracy.

[Token frequencies and paired checks](mix-32.tsv) · [Exact responses to text, prompts and the late training metric](fixed-33.tsv) · [Chart data](mix-plot.tsv)

## How far did each optimizer move?

The two optimizers moved differently even where the relative growth looked similar. The first 32 updates put **87.3%** of IAM's squared query displacement in the bottom half of the step-33 input spectrum, compared with **46.4%** for AdamW. On IAM's step-497 training inputs the squared response of that component was 14.57% of the full query response for IAM and 0.102% for AdamW. The components can interact, so these percentages do not partition the full response.

**The first query was atypical.** Across all 252 hidden matrices, AdamW's base-to-32 displacement produced **37.05×** IAM's pooled RMS response on the same late input probes. AdamW was larger on 240 matrices, with a median ratio of 13.42×. The last MLP down projection accounted for 40.9% of AdamW's squared response. Excluding that projection still gave 28.48×. The first query alone contributed 0.097% of IAM's squared response.

| Frozen change | IAM RMS | AdamW RMS | AdamW / IAM | Response cosine |
|---|---:|---:|---:|---:|
| [Base to 32](cross-32.json) | 0.00008671 | 0.003212 | 37.05× | 0.00177 |
| [Update 33 alone](cross-33.json) | 0.00005309 | 0.00005223 | 0.984× | −0.00029 |

The cumulative gap measures a net displacement over the first 32 updates. At update 33, when IAM refreshed its factors, the two optimizers took similarly sized steps on these probes. The cosine of that step with the preceding net displacement was −0.262 for IAM and +0.238 for AdamW. This is one comparison at a refresh boundary. It cannot establish persistent cancellation or explain how the gap accumulated.

The network calculation applies both arms' actual BF16 displacements to identical Gaussian probes, 128 per matrix, transformed by IAM's **damped** step-497 input factors. It pools 1,400,832 output coordinates per probe. Cosine measures alignment of the two sets of responses. The exact first-query calculation above subtracts the ridge. These are local linear responses on late IAM inputs. They measure neither end-to-end logit changes nor the size of the early on-policy gradients. The two policies sampled their own rollouts.

## What happened in training?

Across the first 32 accepted updates each arm sampled 8,192 answers. The logged prompt token counts matched at every step. AdamW generated 6,043,853 answer tokens and IAM generated 5,192,211. The samples differ because each policy generates its own answers.

| Optimizer | Fully correct | Correct rate | Assignment scorable | Mean reward |
|---|---:|---:|---:|---:|
| IAM | 799–929 | 9.75–11.34% | 23.35–52.23% | −0.767 |
| AdamW | 2,013–2,033 | 24.57–24.82% | 82.67–87.11% | +0.201 |

The ranges include every integer histogram compatible with the logged reward mean and sample standard deviation at each update. They reflect ambiguity in the logs. They do not quantify sampling uncertainty. We checked each native AdamW record against the progress log. The scorer accepts a missing closing think tag if inserting it makes the response valid. This relaxation matters because the strict check accepted zero responses in the prior IAM held-out interventions.

Even the smallest compatible AdamW lead was **13.23 percentage points**. IAM also produced far fewer scorable assignments, which makes it difficult to attribute the gap to reasoning alone. The large difference in net movement is a candidate explanation for the slow start. Testing it requires a controlled change to the update scale. This is a single-seed, fixed-rate training comparison. The [AdamW held-out scores](../../8b-kk/README.md) are available. The [paired removal experiment](../README.md#testing-whether-the-directions-helped-solve-puzzles) found no clear evidence of growing dependence on the early low-variance component for either optimizer.

[Training counts](early-counts.tsv) · [AdamW per update](early-adamw.tsv) · [IAM per update](../../8b-kk/iam/training-updates.tsv) · [Reward constraints](../../../knights_knaves_training_accuracy.py)

## Reproduce

Use Qwen3-8B-Base, seed 1, the same four-H100 GRPO recipe and a constant learning rate of 0.00001. The AdamW control uses CPU storage for moments and runs stock AdamW tensor by tensor on CUDA. We checked CUDA parity through restart, all five base shards, and the IAM step-32 and step-33 archive hashes. The early optimizer archive is unavailable. The regenerated first-query projectors reproduced the prior IAM step-497 energies for both endpoints within 1e-8 relative error. The two independent ways of applying the projections agreed on text energies within 1e-12.

Use ordinary BF16 snapshots for `I32`, `I33` and `I100`, the directory of ordinary IAM grid results for `EVALS` and the recovered projectors for `BASES`. The all-matrix replay expects step 32 under each run's trajectory. Run from the repository root.

```bash
python -m experiments.query_ablation.fixed_inputs "$IAM" "$ADAMW" "$I32" "$I33" "$I100" "$BASES" "$EVALS" fixed-33.tsv --ends 32 33
python -m experiments.query_ablation.text_mix "$IAM/base_model" "$EVALS" "$BASES" mix-32.tsv \
    --policy iam32 "$I32" --policy adamw32 "$ADAMW/trajectory/global_step_32" --policy iam100 "$I100" \
    --representations "$I100" "$IAM/trajectory/global_step_500"
for end in 32 33; do
    start=0
    if [ "$end" = 33 ]; then start=32; fi
    python -m experiments.first_step_metric --iam "$IAM" --adamw "$ADAMW" --probes 128 \
        --iam-weights "$IAM/trajectory/global_step_$end" --adamw-weights "$ADAMW/trajectory/global_step_$end" \
        --start-step "$start" --metric-checkpoint "$IAM/resume/checkpoint-500" --output "cross-$end.json"
done
```

For each bottom-half pair in `mix-32.tsv`, the blue bars use the square root of the step-500 to step-100 ratio of `early_sq`. The orange bars use `pooled_ratio` at step 100. Subtract one and multiply by 100 for percent change. Render from this directory with Kuva.

```bash
kuva bar mix-plot.tsv --header --label-col 'Frozen change' --y 'Embedding and norm only,Token mix only' --width 820 --height 390 --palette wong --bar-width 0.67 --y-min 0 --y-max 140 --title 'What increased the response of early query updates?' --subtitle 'Lowest-variance half on 498 puzzles. Each comparison changes one input from step 100 to 500.' --y-label 'Change in RMS response (%)' --na-strategy error -o mix.svg
```
