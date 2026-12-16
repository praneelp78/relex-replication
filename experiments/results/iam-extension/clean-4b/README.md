# Does the 4B policy still degenerate with a clean reward?

This is a matched rerun of Knights and Knaves. Both arms start from the same three verified Qwen3-4B-Base shards. Neither loads a trained checkpoint from the previous experiment. The historical 8B runs keep their original protocol.

## Intervention

The system prompt asks for a checked solution followed by a final list of names and roles. There is no worked example, role assignment to copy, forced thinking prefix, or sample reasoning. The puzzle itself is unchanged.

The opt-in `exact-v1` grader awards 1 for an exact, complete assignment and 0 otherwise. It accepts a terminal list or a single terminal answer block. It checks every name once, regardless of order, and ignores preceding prose and assistant headers. There are no points for format or length. The same code grades rollouts and greedy responses. This comparison tests the prompt and reward jointly. It cannot separate their effects.

## Training-only format check

The untrained base model sampled eight completions per puzzle on the same first 64 training puzzles for each format. These are separate vLLM probes. No gradients were applied. A mixed group has at least one correct and one incorrect answer, so group normalization gives a learning signal.

| Protocol | Scorable / 512 | Solved / 512 | Mixed groups / 64 | Hit token cap / 512 |
| --- | ---: | ---: | ---: | ---: |
| Single tagged answer block | 30 | 3 | 3 | 113 |
| Plain final list | 59 | 9 | 9 | 81 |

I selected the plain list for both arms. The positive signal is still sparse. Two batches do not establish a training effect. See [batch counts](probe-summary.tsv).

## Fixed comparison

Use one seed (1), 32 puzzles per update, group size 8, temperature 1, 2,048 completion tokens and constant learning rate 0.000001. Each arm gets 500 updates, or 128,000 samples. The prompt order matches all 500 historical batches. The training clock checks the actual prompt token total at every update. Both arms use four H100s, two examples per device, and 32 gradient accumulation steps.

Greedy evaluations use the same 498 held-out puzzles at base and steps 25, 75, 150, 250, 375 and 500. The primary comparison tracks retained, lost and newly solved puzzles between steps 75 and 500 for each optimizer. Independently check each final assignment against all speakers' statements. Also track scorable counts, repeated openings, copied placeholders, length, truncation and incorrect all-knight assignments. Shorter answers alone are insufficient evidence of degeneration.

## Historical baseline under the common grader

| Previous run | Solved at 75 | Solved at 500 | Retained | Lost | New |
| --- | ---: | ---: | ---: | ---: | ---: |
| IAM | 114 | 74 | 35 | 79 | 39 |
| AdamW | 65 | 101 | 29 | 36 | 72 |

This is a regrade of the original saved generations. The original scorer counted 23 → 74 IAM solves and 58 → 101 AdamW solves. At step 75 all 91 additional IAM solves survive independent truth-table checks. The original IAM median output fell from 665.5 to 54 tokens, while its scorable count rose from 429 to 497. See the [historical counts](historical.tsv) and [paired comparisons](historical-paired.tsv).

## First clean evaluations

**At step 75, AdamW solved 100 puzzles and IAM solved 43.** The gap was concentrated on puzzles where the untrained model gave a generic reply. Each row uses greedy decoding on the same 498 held-out puzzles. The old placeholder and `Assistant:` header both occurred zero times throughout these five evaluations.

| Policy | Correct | Scorable | Repeated reply | Other invalid | Median tokens | Hit cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 34 | 180 | 249 | 69 | 19 | 24 |
| IAM 25 | 47 | 201 | 221 | 76 | 21 | 30 |
| AdamW 25 | 73 | 316 | 66 | 116 | 738.5 | 41 |
| IAM 75 | 43 | 205 | 203 | 90 | 28.5 | 28 |
| AdamW 75 | 100 | 369 | 1 | 128 | 793.5 | 27 |

Before any training, half the puzzles received the same complete reply.

> You are a helpful assistant, who always provide explanation. You should use markdown for formatting.

This exact string never occurs in the input. All matching replies stopped normally after 19 tokens. At IAM step 75, 198 of those 249 puzzles still got that reply and five additional puzzles started getting it. Of the 51 that stopped, eight became correct, 30 gave an incorrect assignment and 13 remained unscorable. This behavior is already present in the base model under this prompt.

## Where the 57 extra solves came from

The two groups below are fixed by the base model's answer before training. We identified this split after reading the base and IAM outputs. It is an exploratory diagnostic.

| Base reply | Puzzles | IAM 25 | AdamW 25 | IAM 75 | AdamW 75 | AdamW lead at 75 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeated reply | 249 | 5 | 32 | 8 | 57 | +49 |
| All others | 249 | 42 | 41 | 35 | 43 | +8 |

The first group accounts for 49 of the 57 additional solves. AdamW produced a scorable assignment on 188 of these puzzles and IAM on 38. Across all 498, both solved 24, AdamW alone solved 76 and IAM alone solved 19. The gap was 11.45 percentage points (approximate paired 95% interval 7.74 to 15.15 points across puzzles). This single seed cannot establish how much the result varies across training runs.

On the 169 puzzles where both produced a scorable assignment at 75, IAM solved 38 and AdamW solved 36. Both models influence which puzzles enter this subset, so the comparison cannot establish equal reasoning ability. The large length difference also shrinks when restricted to each model's scorable answers, with medians of 653 tokens for IAM and 723 for AdamW. Some unscorable outputs abbreviated the roles as K and N. We kept the original exact-v1 rules throughout.

From 25 to 75, IAM retained 24 solves, lost 23 and gained 19. AdamW retained 36, lost 37 and gained 64. The four-solve IAM decline is too small to establish a repeat of the historical decline between 75 and 500. The clean IAM run starts that comparison with fewer scorable answers than the historical one (205 vs 429). The later checkpoints will test whether it catches up or loses more solves.

## Training through 75 updates

| Policy | Rewarded / 19,200 | Mixed groups / 2,400 | Generated tokens | Tokens/s | H100-hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| IAM | 299 | 270 | 13,886,563 | 2,172 | 7.10 |
| AdamW | 338 | 304 | 15,794,089 | 3,844 | 4.56 |

The training solve rates at temperature 1 were close (1.56% and 1.76%). The larger gap appeared during greedy evaluation on held-out puzzles. Both the decoding procedure and data split change between those measurements. Throughput counts generated tokens over the entire training launch on four H100s, including checkpointing and excluding evaluation. IAM had five covariance refreshes. The median step took 301 seconds with a refresh and 65 seconds otherwise. The AdamW median was 53 seconds.

See [scores](scores.tsv), [paired solves](paired.tsv), [subgroups](cohorts.tsv), [response transitions](transitions.tsv) and [training counts](training.tsv). The `base_repeat` category requires exact equality to the complete reply above. Prefix counts cover scorable answers only. All additional diagnostics leave the training reward and held-out grading unchanged.

## Reproduction

The four-rank driver is [clean_kk.py](../../../iam_extension/clean_kk.py). Generate `prompts.tsv` with `prompt_plan(base)` using the pinned tokenizer. Set up the verified model and cached puzzles with [clean_env.sh](../../../iam_extension/clean_env.sh). Run the driver first with `--start 0 --ends 75 250` and then with `--start 250 --ends 500`. The constant scheduler horizon is 500 throughout. The [readout](../../../iam_extension/clean_readout.py) takes a clean results directory, an output directory and an optional `--historical` directory. It regrades raw generations, checks the evaluated policy hashes against training receipts and counts speaker violations.
