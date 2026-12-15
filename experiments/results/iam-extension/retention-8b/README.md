# Did the late 8B gains persist?

The 8B IAM run improved from 263 to 310 correct out of 498 between steps 400 and 500. Its net gain was **9.44 percentage points** (paired 95% interval 4.45 to 14.43). This is one seed on Knights and Knaves. It leaves the eventual ceiling open.

| Step | Correct | Kept from previous | First observed | Regained | Lost | Kept from preceding interval's gains |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 157 | | | | | |
| 200 | 185 | 103 | 82 | 0 | 54 | |
| 300 | 200 | 125 | 51 | 24 | 60 | 41/82 |
| 400 | 263 | 153 | 62 | 48 | 47 | 46/75 |
| 500 | 310 | 204 | 50 | 56 | 59 | 73/110 |

At 500, **41 of the 50** first observed solves were puzzles with five to seven people. Of the 453 puzzles with a complete assignment in both outputs at 400 and 500, the policy gained 42 first observed and 48 previously solved puzzles and lost 53. Better answer formatting alone cannot explain that subset's gains.

There is also substantial variation between checkpoints. Only 131 puzzles were correct at all three of 300, 400 and 500, while 96 were incorrect at every checkpoint on the grid. These counts describe one decoded answer per puzzle at each step. First observed means first on the selected grid. An answer could have been correct between observations. Regaining an answer does not establish why it was lost.

## How to read later checkpoints

Use the original 100–500 series and append the 600, 700 and subsequent raw checkpoints in order. Keep the final accuracy and number retained separate from the peak, and report uncertainty for changes on the same questions. Compare the same grid against AdamW once available. A longer IAM run can answer whether its own performance improves. Comparing against a shorter control measures a different budget.

The columns in [transitions.tsv](transitions.tsv) use the replicated relaxed reward grader. The [audit table](checkpoints.tsv) includes hashes, strict formatting and truncations. The strict structure check passed **zero** responses in all five checkpoints. Confidence intervals use the sample standard error of paired correctness changes over questions, without any adjustment for a search over checkpoints or variation across training seeds.

From the repository root with the original evaluation outputs, run

```bash
python -m experiments.iam_extension.retention 8b /path/to/iam/raw-{100,200,300,400,500} --output /path/to/report
```
