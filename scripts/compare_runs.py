"""Compare two evaluated runs on the same questions, question by question.

Use it for normal vs oracle schema, SFT vs GRPO, or full vs quantized.
Reports both accuracies, how many questions only one run got right, an
exact McNemar p-value and a 95% interval for the difference, overall and per
source. The interval treats questions as independent; questions from the
same database are correlated, so read it as a lower bound on uncertainty.
"""
import argparse
import json

from src.analysis.paired import paired_compare


def load(path):
    return {int(k): v == "correct" for k, v in json.load(open(path))["results"].items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", required=True, help="for each question's source")
    parser.add_argument("--a", required=True, help="evaluate.py output, baseline run")
    parser.add_argument("--b", required=True, help="evaluate.py output, compared run")
    parser.add_argument("--out")
    args = parser.parse_args()

    rows = json.load(open(args.test_file))
    groups = {i: r.get("source", "all") for i, r in enumerate(rows)}
    report = paired_compare(load(args.a), load(args.b), groups)
    report["a"], report["b"] = args.a, args.b
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
