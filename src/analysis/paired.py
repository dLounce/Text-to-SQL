"""Paired comparison of two runs scored on the same questions."""
import math
from collections import defaultdict


def mcnemar_exact_p(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def paired_block(a, b):
    """a, b: parallel lists of booleans (correct or not)."""
    n = len(a)
    both = sum(x and y for x, y in zip(a, b))
    a_only = sum(x and not y for x, y in zip(a, b))
    b_only = sum(y and not x for x, y in zip(a, b))
    neither = n - both - a_only - b_only
    diff = (b_only - a_only) / n
    # Normal approximation for a paired difference in proportions.
    se = math.sqrt(max(a_only + b_only - (b_only - a_only) ** 2 / n, 0)) / n
    return {
        "n": n,
        "acc_a": round((both + a_only) / n, 4),
        "acc_b": round((both + b_only) / n, 4),
        "delta_b_minus_a": round(diff, 4),
        "delta_95ci": [round(diff - 1.96 * se, 4), round(diff + 1.96 * se, 4)],
        "both_correct": both,
        "a_only": a_only,
        "b_only": b_only,
        "neither": neither,
        "mcnemar_p": round(mcnemar_exact_p(a_only, b_only), 4),
    }


def paired_compare(a, b, groups):
    """a, b: dict idx -> bool. groups: dict idx -> group name (e.g. source).
    Only indices present in both runs are compared."""
    idx = sorted(set(a) & set(b))
    by_group = defaultdict(list)
    for i in idx:
        by_group[groups.get(i, "all")].append(i)
    return {
        "overall": paired_block([a[i] for i in idx], [b[i] for i in idx]),
        "per_group": {g: paired_block([a[i] for i in ids], [b[i] for i in ids])
                      for g, ids in sorted(by_group.items())},
    }
