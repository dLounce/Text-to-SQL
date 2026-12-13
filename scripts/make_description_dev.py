"""BIRD dev with BIRD's column descriptions added to the schema.

Writes two test files next to each other:

  bird_dev_desc.json         descriptions added, evidence kept
  bird_dev_noevid_desc.json  descriptions added, evidence removed

The databases are unchanged (source "bird_dev"), so these score with the
normal BIRD dev data root. Compare bird_dev_noevid_desc against the
no-evidence run to see how much of the evidence the documentation replaces.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analysis.descriptions import describe_prompt, load_descriptions  # noqa: E402
from src.analysis.scramble import drop_evidence  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-file", required=True, help="bird_dev.json from prepare_bird_dev.py")
    ap.add_argument("--bird-dev", required=True, help="BIRD dev.json (for the evidence text)")
    ap.add_argument("--data-root", required=True, help="has bird/dev/dev_databases/<db>/database_description")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    rows = json.load(open(args.dev_file))
    src = json.load(open(args.bird_dev))
    assert len(rows) == len(src)
    desc = {db: load_descriptions(f"{args.data_root}/bird/dev/dev_databases/{db}")
            for db in sorted({r["db_id"] for r in rows})}
    with_ev, no_ev, described = [], [], 0
    for r, s in zip(rows, src):
        p, n = describe_prompt(r["input_seq"], desc[r["db_id"]])
        described += n
        with_ev.append({**r, "input_seq": p})
        no_ev.append({**r, "input_seq": drop_evidence(p, s.get("evidence", ""))})
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(with_ev, open(f"{args.out_dir}/bird_dev_desc.json", "w"))
    json.dump(no_ev, open(f"{args.out_dir}/bird_dev_noevid_desc.json", "w"))
    print(f"wrote {len(rows)} rows x 2 files to {args.out_dir}; "
          f"{described / len(rows):.0f} columns described per prompt on average")


if __name__ == "__main__":
    main()
