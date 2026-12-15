from collections import defaultdict
from itertools import combinations_with_replacement

import pytest

from experiments.knights_knaves_groups import estimate, summarize
from experiments.knights_knaves_training_accuracy import unanimous_bounds


@pytest.mark.parametrize(("size", "groups"), [(2, 4), (3, 3), (8, 2)])
def test_unanimous_bounds_match_exhaustive_groupings(size, groups):
    possible = defaultdict(set)
    patterns = list(combinations_with_replacement(range(4), size))
    for batch in combinations_with_replacement(patterns, groups):
        counts = tuple(sum(group.count(i) for group in batch) for i in range(4))
        uniform = sum(group[0] == group[-1] for group in batch)
        possible[counts, uniform].add(batch.count((0,) * size))
    for counts in {key[0] for key in possible}:
        for uniform in range(groups + 1):
            values = possible[counts, uniform]
            bounds = unanimous_bounds(counts, size, uniform)
            if values:
                assert bounds == (min(values), max(values))
            else:
                assert bounds is None


def test_consistency_checks():
    row = dict(
        step=1,
        reward=3,
        reward_std=0,
        frac_reward_zero_std=1,
        clipped_ratio=0,
        generated_tokens=1024,
        prompt_tokens=128,
    )
    assert estimate(row)["all_correct_min"] == 32
    with pytest.raises(ValueError, match="No grouping"):
        estimate(dict(row, frac_reward_zero_std=0))
    with pytest.raises(ValueError, match="fraction"):
        estimate(dict(row, frac_reward_zero_std=0.23))
    with pytest.raises(ValueError, match="Unmatched"):
        summarize([dict(row, optimizer="IAM"), dict(row, optimizer="AdamW", prompt_tokens=127)])
    with pytest.raises(ValueError, match="repeated"):
        summarize([dict(row, optimizer="IAM")] * 2)
