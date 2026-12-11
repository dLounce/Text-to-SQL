"""Write an oracle-schema copy of a test file.

Each prompt's schema is cut down to the tables (or columns) its gold SQL
uses. Run generation and evaluation on the output exactly as on the normal
test file, then compare the two runs with scripts/compare_runs.py.
"""
import argparse
import json
import os

from src.analysis.oracle import LEVELS, make_oracle_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--level", choices=LEVELS, default="columns")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = json.load(open(args.test_file))
    oracle_rows, stats = make_oracle_rows(rows, args.level)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(oracle_rows, f)
    print(json.dumps(stats, indent=2))
    if stats["failed"]:
        print(f"warning: {stats['failed']} rows kept their full schema (oracle_ok=false)")


if __name__ == "__main__":
    main()
