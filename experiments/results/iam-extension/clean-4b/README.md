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

This is a regrade of the original saved generations. At step 75 the original scorer counted only 23 IAM solves. All 91 additional solves survive independent truth-table checks. The original IAM median output fell from 665.5 to 54 tokens, while its scorable count rose from 429 to 497. See the [historical counts](historical.tsv) and [paired comparisons](historical-paired.tsv).

## First clean evaluations

Each row uses greedy decoding on the same 498 held-out puzzles. The old placeholder and `Assistant:` header both occurred zero times throughout these three evaluations.

| Policy | Correct | Scorable | Repeated reply | Other invalid | Median tokens | Hit cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 34 | 180 | 249 | 69 | 19 | 24 |
| IAM 25 | 47 | 201 | 221 | 76 | 21 | 30 |
| IAM 75 | 43 | 205 | 203 | 90 | 28.5 | 28 |

Before any training, half the puzzles received the same complete reply.

> You are a helpful assistant, who always provide explanation. You should use markdown for formatting.

This exact string never occurs in the input. All matching replies stopped normally after 19 tokens. At IAM step 75, 198 of those 249 puzzles still got that reply and five additional puzzles started getting it. Of the 51 that stopped, eight became correct, 30 gave an incorrect assignment and 13 remained unscorable. This behavior is already present in the base model under this prompt.

From 25 to 75, IAM retained 24 solves, lost 23 and gained 19. The four-solve decline is too small to establish a repeat of the historical decline between 75 and 500. The new step-75 model also starts that comparison with fewer scorable answers than the historical one (205 vs 429). The paired AdamW and later evaluations are pending.

Across the first 75 IAM updates, 299 of 19,200 training completions earned reward. Only 270 of 2,400 groups had nonzero reward variance. Training took 6,393 seconds on four H100s (7.10 H100-hours excluding evaluation), including five covariance refreshes. The median step took 301 seconds with a refresh and 65 seconds otherwise.

See [scores](scores.tsv), [paired solves](paired.tsv) and [response transitions](transitions.tsv). The `base_repeat` category requires exact equality to the complete reply above. The prefix counts only cover scorable answers. The additional diagnostic leaves the training reward and held-out grading unchanged.

## Reproduction

The four-rank driver is [clean_kk.py](../../../iam_extension/clean_kk.py). Generate `prompts.tsv` with `prompt_plan(base)` using the pinned tokenizer. Set up the verified model and cached puzzles with [clean_env.sh](../../../iam_extension/clean_env.sh). Run the driver first with `--start 0 --ends 75 250` and then with `--start 250 --ends 500`. The constant scheduler horizon is 500 throughout. The [readout](../../../iam_extension/clean_readout.py) takes a clean results directory, an output directory and an optional `--historical` directory. It regrades raw generations, checks the evaluated policy hashes against training receipts and counts speaker violations.
