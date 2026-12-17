# Does the 4B policy still degenerate with a clean reward?

**Through step 250 IAM has recovered from its early dip.** It solved 80 of 498 puzzles, up from 43 at step 75. Of 58 newly solved puzzles, 48 previously lacked a scorable answer. AdamW still leads by 41 solves and had already solved 100 at step 75. The planned comparison ends at step 500.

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

## Clean evaluations through step 250

Each row uses greedy decoding on the same 498 held-out puzzles. The old placeholder and `Assistant:` header both occurred zero times throughout these nine evaluations. Scorable means the grader can read a complete assignment, which may be wrong.

| Policy | Correct | Scorable | Repeated reply | Other invalid | Median tokens | Hit cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 34 | 180 | 249 | 69 | 19 | 24 |
| IAM 25 | 47 | 201 | 221 | 76 | 21 | 30 |
| AdamW 25 | 73 | 316 | 66 | 116 | 738.5 | 41 |
| IAM 75 | 43 | 205 | 203 | 90 | 28.5 | 28 |
| AdamW 75 | 100 | 369 | 1 | 128 | 793.5 | 27 |
| IAM 150 | 58 | 284 | 98 | 116 | 650.5 | 25 |
| AdamW 150 | 118 | 379 | 0 | 119 | 813 | 26 |
| IAM 250 | 80 | 343 | 30 | 125 | 757.5 | 26 |
| AdamW 250 | 121 | 395 | 0 | 103 | 773 | 30 |

Before any training, half the puzzles received the same complete reply.

> You are a helpful assistant, who always provide explanation. You should use markdown for formatting.

This exact string never occurs in the input. All matching replies stopped normally after 19 tokens. At IAM step 75, 198 of those 249 puzzles still got that reply and five additional puzzles started getting it. Of the 51 that stopped, eight became correct, 30 gave an incorrect assignment and 13 remained unscorable. This behavior is already present in the base model under this prompt.

## What changed from 75 to 250?

IAM gained 58 new solves and lost 21. On the 168 puzzles with a scorable answer at both checkpoints, it fixed 10 and broke 12. The remaining changes contributed **+39 solves**, enough to account for the entire net gain of 37. AdamW also gained most of its net solves on puzzles that changed scoring status.

| Policy | Retained | Lost | New | Invalid → correct | Correct → invalid | Wrong → correct | Correct → wrong | Net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IAM | 22 | 21 | 58 | 48 | 9 | 10 | 12 | +37 |
| AdamW | 47 | 53 | 74 | 29 | 9 | 45 | 44 | +21 |

Of 203 IAM generic replies at 75, 33 turned into correct assignments, 104 into incorrect assignments and 36 into other invalid responses. The remaining 30 stayed generic. Giving a real answer is progress. This breakdown alone cannot show whether the model learned better reasoning because its outputs determine which puzzles are scorable at both steps.

At 250 the models shared 39 solves. AdamW alone solved 82 and IAM alone solved 41. The gap was 8.23 percentage points (approximate paired 95% interval 3.92 to 12.54). Even among the 284 puzzles with scorable answers from both, AdamW led 86 to 68. This subset changes with the policies.

### What the grader misses

On `4ppl/test/13`, IAM gave the same correct list at 75 and 250. At 250 it added a sentence after the list and lost credit. On `3ppl/test/49`, AdamW moved the correct roles out of a code fence and gained credit. There are genuine regressions too. On `3ppl/test/13`, IAM changed two correct roles at 250 and produced a valid but wrong list. AdamW did the same on `3ppl/test/0`.

At 250, 60 rejected IAM responses and 39 rejected AdamW responses ended in complete lists using uppercase K and N. Reading K as knight and N as knave would recover 10 IAM solves and five AdamW solves, leaving a 36-puzzle gap. This exploratory check covers one kind of abbreviation. All reported scores use the unchanged exact-v1 grader.

## How the early lead changed

The two groups below are fixed by the base model's answer before training. We identified this split after reading the base and IAM outputs. It is an exploratory diagnostic.

| Base reply | Puzzles | IAM 25 | AdamW 25 | IAM 75 | AdamW 75 | IAM 250 | AdamW 250 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeated reply | 249 | 5 | 32 | 8 | 57 | 40 | 52 |
| All others | 249 | 42 | 41 | 35 | 43 | 40 | 69 |

At 75 the first group accounts for 49 of the 57 extra AdamW solves. AdamW produced a scorable assignment on 188 of these puzzles and IAM on 38. Across all 498, both solved 24, AdamW alone solved 76 and IAM alone solved 19. The gap was 11.45 percentage points (approximate paired 95% interval 7.74 to 15.15 points across puzzles). By 250 AdamW's lead in the first group shrank to 12, while its lead in the other group grew from 8 to 29. This single seed cannot establish how much the result varies across training runs.

On the 169 puzzles where both produced a scorable assignment at 75, IAM solved 38 and AdamW solved 36. Both models influence which puzzles enter this subset, so the comparison cannot establish equal reasoning ability. The large length difference also shrinks when restricted to each model's scorable answers, with medians of 653 tokens for IAM and 723 for AdamW. Some unscorable outputs abbreviated the roles as K and N. We kept the original exact-v1 rules throughout.

From 25 to 75, IAM retained 24 solves, lost 23 and gained 19. AdamW retained 36, lost 37 and gained 64. The clean IAM run starts the 75 to 500 comparison with fewer scorable answers than the historical one (205 vs 429). The net gain through 250 leaves substantial churn in individual solves. Steps 375 and 500 remain outstanding.

## Training through 250 updates

| Policy | Rewarded / 64,000 | Mixed groups / 8,000 | Generated tokens | Tokens/s | Logged H100-hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| IAM | 1,078 | 970 | 47,842,698 | 2,294 | 23.17 |
| AdamW | 2,274 | 1,785 | 58,966,904 | 4,186 | 15.65 |

In the last 100 updates, IAM earned reward on 453 of 25,600 samples (1.77%) and AdamW on 1,326 (5.18%). Both ran on four H100s. IAM refreshed its input metric 16 times through 250. These rates describe sampled training completions. Held-out accuracy uses greedy decoding.

The [interval counts](by-interval-250.tsv) include every accepted step exactly once. [Progress clocks](clock-segments.tsv) stop at the last logged update of each segment. They exclude setup, terminal saves and evaluation, so the hours are lower bounds. The IAM run resumed at 100 after an interruption. We retained [steps 76–100](partial-2127.tsv) and separately recorded 1.42 H100-hours for discarded steps 101–117. The full launch measurements below overlap these clocks and cannot be added to them. Both step-250 archives were read back and verified against the training states.

## Training through 75 updates

| Policy | Rewarded / 19,200 | Mixed groups / 2,400 | Generated tokens | Tokens/s | H100-hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| IAM | 299 | 270 | 13,886,563 | 2,172 | 7.10 |
| AdamW | 338 | 304 | 15,794,089 | 3,844 | 4.56 |

The training solve rates at temperature 1 were close (1.56% and 1.76%). The larger gap appeared during greedy evaluation on held-out puzzles. Both the decoding procedure and data split change between those measurements. Throughput counts generated tokens over the entire training launch on four H100s, including checkpointing and excluding evaluation. IAM had five covariance refreshes. The median step took 301 seconds with a refresh and 65 seconds otherwise. The AdamW median was 53 seconds.

See [scores](scores.tsv), [paired solves](paired.tsv), [subgroups](cohorts.tsv), [response transitions](transitions.tsv) and [training counts](training.tsv). The `base_repeat` category requires exact equality to the complete reply above. Prefix counts cover scorable answers only. All additional diagnostics leave the training reward and held-out grading unchanged.

## Reproduction

The four-rank driver is [clean_kk.py](../../../iam_extension/clean_kk.py). Generate `prompts.tsv` with `prompt_plan(base)` using the pinned tokenizer. Set up the verified model and cached puzzles with [clean_env.sh](../../../iam_extension/clean_env.sh). Run the driver first with `--start 0 --ends 75 250` and then with `--start 250 --ends 500`. The constant scheduler horizon is 500 throughout. The [readout](../../../iam_extension/clean_readout.py) takes a clean results directory, an output directory and an optional `--historical` directory. It regrades raw generations, checks the evaluated policy hashes against training receipts and counts speaker violations.
