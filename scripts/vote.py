"""Self-consistency voting over sampled predictions.

Input: a predictions file from run_baseline.py with --n > 1. Writes a
predictions file holding the voted query for each question, in the usual
format, so evaluate.py and compare_runs.py score it like any other run. It
prints majority-vote, any-correct (pass) and first-sample accuracy for k = 1,
2, 4, ... up to n. These are measured with the official BIRD rule (results
compared as sets).
"""
import argparse
import json

from src.evaluation.vote import choose, run_votes, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", required=True, help="run_baseline.py output with candidates")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True, help="predictions file with the voted queries")
    parser.add_argument("--summary", help="optional JSON file for the k table")
    parser.add_argument("--timeout", type=int, default=30, help="seconds per candidate query")
    args = parser.parse_args()

    preds = json.load(open(args.preds))
    n = min(len(p["candidates"]) for p in preds)
    votes = run_votes(preds, args.data_root, timeout=args.timeout)

    voted = []
    for p in preds:
        groups, _ = votes[p["idx"]]
        i = choose(groups[:n])
        voted.append({k: v for k, v in p.items() if k != "candidates"}
                     | {"pred_raw": p["candidates"][i], "chosen": i})
    json.dump(voted, open(args.out, "w"))

    ks = sorted({k for k in (1, 2, 4, 8, 16, 32, n) if k <= n})
    table = summarize(votes, ks)
    failed = sum(g < 0 for groups, _ in votes.values() for g in groups[:n])
    print(f"{len(preds)} questions, {n} candidates each, {failed} candidate queries failed")
    print(f"{'k':>4s}{'majority':>10s}{'any right':>11s}{'1st sample':>12s}")
    for k in ks:
        r = table[k]
        print(f"{k:4d}{r['maj']*100:9.1f}%{r['pass']*100:10.1f}%{r['first']*100:11.1f}%")
    if args.summary:
        json.dump({"n": n, "failed": failed, "by_k": table}, open(args.summary, "w"), indent=2)


if __name__ == "__main__":
    main()
