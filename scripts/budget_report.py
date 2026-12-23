"""How well query complexity predicts success, and the attempt plan it gives.

Reads a test or predictions file (gold_sql per question) and an evaluate.py
results file. Prints the success rate per complexity bin, the fitted prior
for src/training/budget.py and how many questions would get each attempt
count, counting each result as one attempt (a greedy run). The picking run
will give 8 attempts per question, which makes the plan much sharper.
"""
import argparse
import json

from src.analysis.complexity import complexity_score
from src.training.budget import PRIOR_EDGES, fit_prior, plan_buckets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, help="file with idx, source and gold_sql per row")
    ap.add_argument("--results", required=True, help="evaluate.py output")
    ap.add_argument("--source", help="only rows of this source, e.g. bird")
    args = ap.parse_args()

    preds = json.load(open(args.preds))
    results = json.load(open(args.results))["results"]
    rows = [(complexity_score(p["gold_sql"]), results[str(p["idx"])] == "correct")
            for p in preds if not args.source or p["source"] == args.source]
    scores, ok = [s for s, _ in rows], [c for _, c in rows]

    lo = 0.0
    for i, hi in enumerate(list(PRIOR_EDGES) + [float("inf")]):
        b = [c for s, c in rows if s is not None and lo <= s < hi]
        if b:
            print(f"score {lo:>4}-{hi:<4} n={len(b):5d}  right {100 * sum(b) / len(b):5.1f}%")
        lo = hi
    rates = fit_prior(scores, ok)
    print("fitted PRIOR_RATES:", tuple(round(r, 2) for r in rates))
    plan = plan_buckets([{"score": s, "right": int(c), "tries": 1} for s, c in rows])
    print("attempt plan:", {n: len(ix) for n, ix in plan.items()},
          f"skipped {len(rows) - sum(len(ix) for ix in plan.values())}")


if __name__ == "__main__":
    main()
