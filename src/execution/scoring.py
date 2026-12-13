import re
from collections import Counter

from src.execution.runner import connect_readonly, db_path, run_query


def extract_sql(text):
    blocks = re.findall(r"```sql\s*(.*?)```", text, re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    m = re.search(r"```sql\s*(.*)", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    return text.strip()


def results_match(pred_rows, gold_rows, ordered):
    if ordered:
        return [tuple(r) for r in pred_rows] == [tuple(r) for r in gold_rows]
    return Counter(map(tuple, pred_rows)) == Counter(map(tuple, gold_rows))


METRICS = ("strict", "bird")


def score_prediction(data_root, source, db_id, gold_sql, pred_text, timeout=15,
                     metric="strict", gold_source=None):
    """Execution-match a raw model output against gold. Returns a status string.

    metric="strict": rows compared as a multiset, in order when the gold
    query has ORDER BY. metric="bird": the official BIRD rule,
    set(pred) == set(gold), so duplicates and row order are ignored.

    gold_source: run the gold query on another copy of the database, e.g. the
    original when the prediction runs on a copy with renamed columns. Renaming
    changes no data, so the results stay comparable.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    con = connect_readonly(db_path(data_root, source, db_id))
    try:
        if gold_source and gold_source != source:
            gcon = connect_readonly(db_path(data_root, gold_source, db_id))
            try:
                gold = gcon.execute(gold_sql).fetchall()
            finally:
                gcon.close()
        else:
            gold = con.execute(gold_sql).fetchall()
        # Under the set rule, a prediction may repeat rows, so allow more of them.
        cap = len(gold) if metric == "strict" else max(100_000, 10 * len(gold))
        status, pred = run_query(con, extract_sql(pred_text), timeout, max_rows=cap)
        if status == "toobig":
            return "wrong"
        if status != "ok":
            return status
        if metric == "bird":
            return "correct" if set(map(tuple, pred)) == set(map(tuple, gold)) else "wrong"
        ordered = bool(re.search(r"\border\s+by\b", gold_sql, re.I))
        return "correct" if results_match(pred, gold, ordered) else "wrong"
    finally:
        con.close()