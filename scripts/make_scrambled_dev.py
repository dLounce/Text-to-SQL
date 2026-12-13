"""Build the scrambled BIRD dev set: same questions, columns renamed.

Writes renamed copies of the dev databases under
<out-root>/bird/dev_scrambled/dev_databases/ and three test files:

  bird_dev_noevid.json            original schema, evidence removed
  bird_dev_scrambled.json         renamed schema, evidence renamed to match
  bird_dev_scrambled_noevid.json  renamed schema, evidence removed

Scrambled rows keep the original gold SQL and set gold_source "bird_dev",
so the gold query runs on the original database and the prediction on the
renamed copy. Run evaluation with --data-root pointing at a folder that has
both bird/dev and bird/dev_scrambled.
"""
import argparse
import json
import os
import shutil
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analysis.scramble import (db_columns, drop_evidence, make_rename_map,  # noqa: E402
                                   rename_database, scramble_prompt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-file", required=True, help="bird_dev.json from prepare_bird_dev.py")
    ap.add_argument("--bird-dev", required=True, help="BIRD dev.json (for the evidence text)")
    ap.add_argument("--data-root", required=True, help="has bird/dev/dev_databases")
    ap.add_argument("--out-root", required=True, help="bird/dev_scrambled is written here")
    ap.add_argument("--out-dir", required=True, help="for the three json files and the rename map")
    args = ap.parse_args()

    rows = json.load(open(args.dev_file))
    src = json.load(open(args.bird_dev))
    assert len(rows) == len(src)
    os.makedirs(args.out_dir, exist_ok=True)

    maps = {}
    for db in sorted({r["db_id"] for r in rows}):
        orig = f"{args.data_root}/bird/dev/dev_databases/{db}/{db}.sqlite"
        dest = f"{args.out_root}/bird/dev_scrambled/dev_databases/{db}/{db}.sqlite"
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(orig, dest)
        con = sqlite3.connect(f"file:{orig}?mode=ro&immutable=1", uri=True)
        before = db_columns(con)
        counts = {t: con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in before}
        con.close()
        m = make_rename_map(before)
        rename_database(dest, m)
        con = sqlite3.connect(dest)
        after = db_columns(con)
        for t, cols in before.items():
            assert after[t] == [m[t][c] for c in cols], f"{db}.{t}: columns not renamed as planned"
            n = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            assert n == counts[t], f"{db}.{t}: row count changed"
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok", db
        con.close()
        maps[db] = m
        print(f"{db}: {sum(len(v) for v in m.values())} columns, "
              f"{sum(o != n for v in m.values() for o, n in v.items())} renamed")

    out = {"noevid": [], "scrambled": [], "scrambled_noevid": []}
    evidence_renames = 0
    for r, s in zip(rows, src):
        ev = s.get("evidence", "")
        out["noevid"].append({**r, "input_seq": drop_evidence(r["input_seq"], ev)})
        p, n = scramble_prompt(r["input_seq"], ev, maps[r["db_id"]], keep_evidence=True)
        evidence_renames += n
        scr = {**r, "source": "bird_dev_scrambled", "gold_source": "bird_dev"}
        out["scrambled"].append({**scr, "input_seq": p})
        p, _ = scramble_prompt(r["input_seq"], ev, maps[r["db_id"]], keep_evidence=False)
        out["scrambled_noevid"].append({**scr, "input_seq": p})

    names = {"noevid": "bird_dev_noevid.json", "scrambled": "bird_dev_scrambled.json",
             "scrambled_noevid": "bird_dev_scrambled_noevid.json"}
    for k, v in out.items():
        json.dump(v, open(f"{args.out_dir}/{names[k]}", "w"))
    json.dump(maps, open(f"{args.out_dir}/rename_map.json", "w"), indent=1)
    print(f"wrote {len(rows)} rows x 3 files to {args.out_dir}; "
          f"{evidence_renames} column mentions renamed in evidence")


if __name__ == "__main__":
    main()
