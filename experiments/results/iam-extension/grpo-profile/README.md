# Where did five ordinary 4B GRPO updates spend their time?

On **one H100 PCIe**, five updates between covariance refreshes took **267.90 seconds**. The policy forward and backward passes were the largest component at 104.05 seconds. Neither the optimizer nor sampling accounted for a majority. The initial refresh alone took 269.66 seconds.

| Phase | Initial refresh | Five ordinary updates | Ordinary share | CPU pressure | I/O pressure |
|---|---:|---:|---:|---:|---:|
| Rollout and preparation | 16.50 s | 83.50 s | 31.17% | 0.313% | 0% |
| Policy and backward | 220.57 s | 104.05 s | 38.84% | 0.085% | 0.0026% |
| Optimizer and scheduler | 32.60 s | 80.35 s | 29.99% | 0.074% | 0.0010% |

The ordinary updates processed 341,920 tokens at **1,276 tokens/s** including prompts, or **948 generated tokens/s**. Estimated useful MFU was **4.90%**, using 8 × non-embedding parameters × tokens and 756.5 dense BF16 TFLOPs/s. Across the five updates the time-weighted cgroup PSI “some” fractions were 0.153% CPU, 0.0013% I/O and 0% memory. These counters measure host pressure. They leave GPU transfers, synchronization and kernel efficiency unresolved.

The trial used 64 completions per update, microbatch two, with the selected 4B caching settings. The [four-rank run](../gram-profile/) used 256 completions and includes distributed synchronization. Its rates cannot be inferred by multiplying these measurements by four.

The first boundary follows a CUDA synchronization just before the first policy loss, after weight synchronization, sampling, grading and first-batch trimming. The next boundary is immediately before the optimizer. Policy time includes activation hooks and clipping. The initial step also includes cold-start costs. Reward logging, final weight hashing and process startup are outside the clocks.

## How much padding is left?

After trimming, the five ordinary updates still used 504,064 token slots. Masks excluded 32.17% of those slots. Pairing samples by completion length within each update would have required 377,088 slots under the same prompt padding and completion trimming rules. This **25.19% reduction in slots** is a projection. If only the policy phase scaled linearly with slots, it would save about 26 seconds over five steps. This calculation gives no measured speedup. Pairing also changes floating-point accumulation order, so a test needs to preserve the samples, rewards and advantages and compare gradients. It offers no benefit at microbatch one.

## Why did the staged trajectory diverge?

We ran two unchanged trials and one trial staging 16 activation batches. All three started from identical model parameters. All prompt hashes matched on all three updates. On the first update the completion and advantage hashes also matched for **all 32 microbatches**, and the resulting input metric factors matched bit for bit.

The first recorded discrepancy in every pair was the **first gradient hash**, including between the two unchanged trials. Master weights and visible policy hashes differed after the first update. On update two, 31 of 32 microbatches differed in completion hashes between the unchanged runs, compared with 30 of 32 for each comparison with staging. All three final policy hashes differed.

This establishes that drift can start before the optimizer applies its update. The hashes cannot identify which operation introduced it or measure its size. The unchanged repeat rules out blaming the trajectory difference on staging alone. The factor result supports a distributed check with fixed inputs and gradients before any use on the main runs. Hashing changes timing, so the three traced runs contribute no throughput measurements. The tracing task finished all arms and wrote its comparison before the enclosing allocation timed out. Both allocations were released.

## Reproduce

The [phase measurements](measurements.json) use the opt-in profiler at commit ef0244c85271. The [original](original.json), [unchanged repeat](control.json) and [staged](staged.json) traces and [final hashes](trials.json) come from f2497c1459cf. The comparisons were checked against the on-cluster report. The following command regenerates [phase times and PSI](phases.tsv), [throughput and padding](totals.tsv) and [hash comparisons](comparisons.tsv) from the included data.

```sh
PYTHONPATH=. python experiments/results/iam-extension/grpo-profile/check.py
```

For new runs use separate empty directories on a single GPU with the pinned 4B base and training data.

```sh
python -m torch.distributed.run --standalone --nproc_per_node=1 \
    -m experiments.iam_extension.gram_trial "$TIMING" "$BASE" 1 --steps 6 --profile
for arm in original control staged
do
    chunk=1
    if test "$arm" = staged; then chunk=16; fi
    mkdir "$TRACE/$arm"
    python -m torch.distributed.run --standalone --nproc_per_node=1 \
        -m experiments.iam_extension.gram_trial "$TRACE/$arm" "$BASE" "$chunk" --trace
done
python -m experiments.iam_extension.gram_trace \
    "$TRACE/original/chunk-1" "$TRACE/control/chunk-1" "$TRACE/staged/chunk-16"
```
