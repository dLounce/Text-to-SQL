"""Sort a run's wrong answers into schema-linking errors and other errors.

Needs the test file (for prompts and gold SQL), the predictions from
run_baseline.py and the results from evaluate.py. With --data-root, failed
queries are run again to read SQLite's error message, which separates
unknown table/column errors from syntax errors.
"""
import argparse
import json
import time

from src.analysis.errors import categorize, summarize
from src.execution.runner import connect_readonly, db_path
from src.execution.scoring import extract_sql


def error_message(data_root, source, db_id, sql, timeout=15):
    try:
        con = connect_readonly(db_path(data_root, source, db_id))
    except Exception as e:
        return f"could not open database: {e}"
    start = time.time()
    con.set_progress_handler(lambda: int(time.time() - start > timeout), 100_000)
    try:
        con.execute(sql).fetchmany(1)
        return None
    except Exception as e:
        return str(e)
    finally:
        con.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", required=True)
    parser.add_argument("--preds", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--data-root")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = json.load(open(args.test_file))
    preds = json.load(open(args.preds))
    results = json.load(open(args.results))["results"]

    details, cats, sources = [], [], []
    for p in preds:
        row = rows[p["idx"]]
        status = results[str(p["idx"])]
        msg = None
        if status == "error" and args.data_root:
            msg = error_message(args.data_root, p["source"], p["db_id"],
                                extract_sql(p["pred_raw"]))
        try:
            cat, info = categorize(row["input_seq"], p["gold_sql"], p["pred_raw"],
                                   status, msg)
        except Exception as e:
            cat, info = "wrong_unparsed", {"analysis_error": str(e)}
        cats.append(cat)
        sources.append(p["source"])
        details.append({"idx": p["idx"], "source": p["source"], "db_id": p["db_id"],
                        "category": cat, **info})

    report = summarize(cats, sources)
    with open(args.out, "w") as f:
        json.dump({"report": report, "details": details}, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
