"""Training questions for GRPO: BIRD train plus complex SynSQL questions.

Every row gets the OmniSQL prompt, the gold SQL, its source and database, and
the gold query's complexity score (src/analysis/complexity.py), which sets
the first guess of how many attempts the question needs. A question is kept
only if its gold query runs within --timeout seconds and returns at least
one row, and does not depend on the clock or on chance ('now',
CURRENT_DATE, RANDOM()): a failing, empty or changing gold gives a noisy
reward.

BIRD train comes from OmniSQL's train_bird.json (prompts) joined by index to
BIRD's train.json (db_id, SQL). Databases listed in --drop-dbs are left out
(the largest ones, too big for Kaggle's output limit and slow to query).
SynSQL rows come from the picked questions and their OmniSQL prompts.
"""
import argparse
import json
import os
import random
import re
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analysis.complexity import complexity_score  # noqa: E402
from src.execution.runner import connect_readonly, db_path, run_query  # noqa: E402


UNSTABLE = re.compile(r"'now'|\"now\"|current_date|current_time|current_timestamp|random\s*\(", re.I)


def _check(args):
    i, data_root, row, timeout = args
    if UNSTABLE.search(row["gold_sql"]):
        return i, "unstable"
    try:
        con = connect_readonly(db_path(data_root, row["source"], row["db_id"]))
    except Exception:
        return i, "no_db"
    try:
        status, rows = run_query(con, row["gold_sql"], timeout, max_rows=100_000)
    finally:
        con.close()
    if status != "ok":
        return i, status
    return i, "ok" if rows else "empty"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--omnisql-bird-train", required=True, help="OmniSQL train_bird.json")
    ap.add_argument("--bird-train", required=True, help="BIRD train.json")
    ap.add_argument("--drop-dbs", default="bike_share_1,donor,codebase_comments,movie_platform,"
                                          "world_development_indicators")
    ap.add_argument("--synsql-picks", help="picked SynSQL questions (idx, db_id, sql, ...)")
    ap.add_argument("--synsql-prompts", help="OmniSQL prompts of the picks, by idx")
    ap.add_argument("--data-root", required=True, help="holds bird/train/... and synsql/databases")
    ap.add_argument("--bird-dev", help="bird_dev.json from prepare_bird_dev.py, for the dev file")
    ap.add_argument("--dev-size", type=int, default=300)
    ap.add_argument("--timeout", type=int, default=10)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    drop = set(filter(None, args.drop_dbs.split(",")))
    prompts, bird = json.load(open(args.omnisql_bird_train)), json.load(open(args.bird_train))
    assert len(prompts) == len(bird)
    rows = []
    for p, b in zip(prompts, bird):
        assert b["question"].strip() in p["input_seq"], "OmniSQL and BIRD train out of order"
        if b["db_id"] not in drop:
            rows.append({"input_seq": p["input_seq"], "gold_sql": b["SQL"], "source": "bird",
                         "db_id": b["db_id"]})
    n_bird = len(rows)
    if args.synsql_picks:
        text = json.load(open(args.synsql_prompts))
        for r in json.load(open(args.synsql_picks)):
            if str(r["idx"]) in text:
                rows.append({"input_seq": text[str(r["idx"])], "gold_sql": r["sql"],
                             "source": "synsql", "db_id": r["db_id"],
                             "synsql_complexity": r["complexity"], "style": r["style"]})
    print(f"{n_bird} BIRD train questions (dropped DBs: {len(drop)}), "
          f"{len(rows) - n_bird} SynSQL questions", flush=True)

    tasks = [(i, args.data_root, r, args.timeout) for i, r in enumerate(rows)]
    with Pool(os.cpu_count()) as pool:
        status = dict(pool.imap_unordered(_check, tasks, chunksize=8))
    counts = {}
    for i, s in status.items():
        counts.setdefault((rows[i]["source"], s), 0)
        counts[(rows[i]["source"], s)] += 1
    print("gold check:", {f"{a}/{b}": n for (a, b), n in sorted(counts.items())}, flush=True)
    kept = []
    for i, r in enumerate(rows):
        if status[i] == "ok":
            r["score"] = complexity_score(r["gold_sql"])
            kept.append(r)

    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(kept, open(os.path.join(args.out_dir, "grpo_pool.json"), "w"))
    print(f"kept {len(kept)}: " + ", ".join(
        f"{s} {sum(r['source'] == s for r in kept)}" for s in ("bird", "synsql")))
    if args.bird_dev:
        dev = json.load(open(args.bird_dev))
        random.Random(0).shuffle(dev)
        json.dump(dev[:args.dev_size], open(os.path.join(args.out_dir, "grpo_dev300.json"), "w"))
        print(f"dev file: {args.dev_size} BIRD dev questions")


if __name__ == "__main__":
    main()
