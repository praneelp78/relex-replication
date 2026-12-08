# Input-Aware Muon on Engram

On 5,000 MATH questions, multiplying the first saved update by 1,000 produced
66.60% accuracy with AdamW and 46.70% with Input-Aware Muon. The base scored
47.14%. Two-step RELEX gave 65.82% and 46.72%, respectively. Matching the
hidden update's activation-space RMS gave 34.86% with Input-Aware Muon.
At 1,000×, 83 AdamW answers and 1,266 Input-Aware Muon answers showed heavy
repetition. RMS matching raised the latter count to 2,166.

After 200 ordinary GRPO updates, Input-Aware Muon scored 50.28% on MATH and AdamW scored 60.08%, from a shared 47.14% base. IAM gained 2.86 points during updates 101–200 after gaining 0.28 through update 100. AdamW led by 9.80 points at step 200 (paired 95% interval over questions 8.74–10.86). Of its 490 additional correct answers, 486 came from questions where the base repeated heavily or hit its output cap. The two policies used one training seed and a shared learning rate of 0.000001. [Ordinary GRPO comparison](rl-stability/README.md#greedy-held-out-accuracy)

During updates 100–200, IAM’s net hidden-weight displacement was 1.67× that of AdamW. On probes drawn from three retained IAM activation ellipsoids, AdamW produced 4.53–4.62× the layer-output displacement. [Activation and raw-weight comparison](rl-stability/README.md#does-the-choice-of-activation-ellipsoid-explain-the-reversal)

These measurements cover GRPO post-training on Qwen2.5-Math-1.5B. Two H100 PCIe GPUs produced each prefix with 256 completions per update. One H100 evaluated each checkpoint on the full 5,000-question MATH test set. The first update of both optimizer runs had a reported gradient norm of 5.906 and a mean reward of 0.457. The two-update AdamW control kept the 500-update training and learning-rate horizon.

![MATH greedy accuracy](math-headline.svg)

![Repetition and output-cap rates on the same questions](math-failure-rates.svg)

The article illustrates looping with the 100th term of the arithmetic sequence starting at 6 with common difference 4. On that same question (ID 5), the base and Input-Aware Muon both repeated a greeting until the 4,032-token cap. AdamW stopped after 333 tokens with the correct answer, 402. A compound-interest question (ID 295) went the other way. The base looped, AdamW gave 74,088, and Input-Aware Muon gave the correct 74,726. These are the lowest question IDs in each direction among base errors with heavy repetition where exactly one extrapolated model was correct. [Paired rollout records](paired-rollout-examples.tsv).

The [standalone HTML report](report.html) includes the article's eight tables and measured entries as they finish. [Measured scores and repair counts](measurements.json) retain the number of questions behind each rate. [Paired optimizer comparisons](paired-prefix.tsv) include wins, losses and repetition by base-output cohort. Their intervals describe variation over questions at these checkpoints. A separate training seed would be needed to measure run-to-run variation.

The input metric is the regularized, uncentered second moment of the hidden-layer inputs on the first GRPO update. On the saved BF16 hidden updates, 32 shared Gaussian probes per layer estimated that AdamW changed outputs 7.44 times as far in RMS. A second estimate with 128 probes gave 7.14. The 32-probe estimate set the diagnostic multiplier of 7,442.26 for all 196 hidden matrices, keeping 1,000 for the auxiliary AdamW weights. After BF16 materialization the 128-probe check measured output RMS of 0.00687 for this Input-Aware checkpoint and 0.00659 for AdamW. Both RMS measurements include the ridge and use the original training input metric.

Only 0.078% of hidden matrix entries changed in the first saved Input-Aware Muon checkpoint, compared with 1.004% for AdamW. The extrapolator scales those BF16 checkpoint differences. Matching their activation-space RMS can amplify the surviving entries, but cannot recover increments that rounded away. This limits what the experiment establishes about extrapolating a full-precision update. [Weight-delta measurements](matched-first-step-weight-changes.json).

The regression experiment compares the PyTorch update with a separate Modula implementation using an exact SVD. In the full 1.5B model, two layers required FP64 factorization at update 17. Both succeeded with the originally requested ridge and zero extra diagonal shift. The original benchmark and the Engram comparison use different world sizes and software versions. This experiment measures GRPO post-training. [Modula regression](modula-validation.json) · [Numerical validation](numerical-validation.json).

The [grid progress table](grid-progress.tsv) counts completed article settings for each size, task and optimizer. The shared base and released checkpoint count in both arms. The 1.5B AdamW counts include the independently trained two-update control wherever its score is available. Function-calling training requires approved access to the [Salesforce xLAM training data](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k).

In the small language-model pretraining pilot, AdamW had the lowest fresh-text loss at update 256. A wider search for a plain Muon extrapolation radius selected 0.3. It helped at the two early checks and raised loss at the two later ones, ending the experiment before the full training-speed comparison. [Small-LM pilot](../pretraining_rays/README.md#h100-pilot-results) · [Extended Muon results](../pretraining_rays/README.md#muon-follow-up)
