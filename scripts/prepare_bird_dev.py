"""Build the official BIRD dev evaluation file in this repo's format.

Joins OmniSQL's dev_bird.json (input_seq/output_seq, index-aligned with BIRD
dev) to BIRD's dev.json for db_id and gold SQL, the same way load.py does for
the training data. Rows get source "bird_dev", whose databases live under
<data-root>/bird/dev/dev_databases/<db_id>/<db_id>.sqlite.

No execution filter is applied: the official dev set is scored as is.
"""
import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--omnisql-dev", required=True, help="OmniSQL dev_bird.json")
    parser.add_argument("--bird-dev", required=True, help="BIRD dev.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    omni = json.load(open(args.omnisql_dev))
    src = json.load(open(args.bird_dev))
    assert len(omni) == len(src), f"length mismatch {len(omni)} vs {len(src)}"
    rows = []
    for r, s in zip(omni, src):
        assert s["question"].strip() in r["input_seq"], "index misalignment"
        rows.append({"input_seq": r["input_seq"], "output_seq": r["output_seq"],
                     "source": "bird_dev", "db_id": s["db_id"], "gold_sql": s["SQL"],
                     "difficulty": s.get("difficulty")})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rows, f)
    print(f"saved {len(rows)} rows from {len({r['db_id'] for r in rows})} databases to {args.out}")


if __name__ == "__main__":
    main()
