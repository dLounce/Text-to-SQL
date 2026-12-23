"""How many GRPO attempts each training question gets.

A group of attempts teaches GRPO something only when it is mixed: some
attempts right, some wrong. A question the model solves with chance p gives
a mixed group of n attempts with chance 1 - p**n - (1 - p)**n. That is high
already at n = 4 when p is near 0.5, and needs n = 16 or 32 when p is small.

p is not known in advance. prior_success guesses it from the gold query's
complexity score (src/analysis/complexity.py). estimate_success then updates
the guess with the attempts seen so far, e.g. from the picking run or from
earlier training steps. The prior counts as `strength` (2) attempts, so
after a few real attempts the observed results dominate.

attempts_for turns p into an attempt count:
  - p >= solved: 0, the model already solves it and there is little to learn;
  - p <= hopeless: 0, it has failed so often that more attempts are wasted;
  - p >= easy: at most easy_cap, because its rare mistakes teach little per attempt;
  - otherwise the smallest count whose chance of a mixed group reaches target.
"""
import bisect

ATTEMPT_CHOICES = (4, 8, 16, 32)

# Upper score edges and success rates per bin, measured for this repo's SFT
# model on the BIRD questions of its test split (scripts/budget_report.py).
# Refit on the picking run with fit_prior.
PRIOR_EDGES = (0.5, 1.5, 2.5, 4.0, 6.0)
PRIOR_RATES = (0.74, 0.64, 0.53, 0.36, 0.34, 0.32)


def prior_success(score, edges=PRIOR_EDGES, rates=PRIOR_RATES):
    """Expected success rate of a question whose gold query has this complexity."""
    if score is None:
        return rates[len(rates) // 2]
    return rates[bisect.bisect_right(edges, score)]


def fit_prior(scores, successes, edges=PRIOR_EDGES, min_count=20):
    """Success rate per complexity bin from observed (score, right fraction) pairs.

    Bins with fewer than min_count questions fall back to the previous bin.
    Rates are made non-increasing, so a more complex query never gets a
    higher prior than a simpler one."""
    sums = [0.0] * (len(edges) + 1)
    counts = [0] * (len(edges) + 1)
    for s, ok in zip(scores, successes):
        if s is None:
            continue
        i = bisect.bisect_right(edges, s)
        sums[i] += ok
        counts[i] += 1
    rates, last = [], None
    for total, n in zip(sums, counts):
        r = total / n if n >= min_count else last
        if r is None:
            r = 0.5
        if last is not None:
            r = min(r, last)
        rates.append(r)
        last = r
    return tuple(rates)


def estimate_success(prior_p, right=0, tries=0, strength=2):
    """Prior guess updated with `right` correct out of `tries` observed attempts."""
    return (prior_p * strength + right) / (strength + tries)


def p_mixed(p, n):
    """Chance that n attempts are neither all right nor all wrong."""
    return 1.0 - p ** n - (1.0 - p) ** n


def attempts_for(p, choices=ATTEMPT_CHOICES, target=0.85, solved=0.85, hopeless=0.03,
                 easy=0.75, easy_cap=8):
    """Attempts to give a question the model solves with chance p (0 = skip it)."""
    if p >= solved or p <= hopeless:
        return 0
    allowed = [n for n in choices if p < easy or n <= easy_cap]
    for n in allowed:
        if p_mixed(p, n) >= target:
            return n
    return allowed[-1]


def plan_buckets(questions, **kw):
    """Group questions by attempt count, since one GRPO run uses one count.

    questions: dicts with "score" and optionally "right" and "tries".
    Returns {attempts: [question index, ...]}, without the skipped ones."""
    buckets = {}
    for i, q in enumerate(questions):
        p = estimate_success(prior_success(q.get("score")), q.get("right", 0), q.get("tries", 0))
        n = attempts_for(p, **kw)
        if n:
            buckets.setdefault(n, []).append(i)
    return dict(sorted(buckets.items()))
