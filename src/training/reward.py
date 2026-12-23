"""Execution reward for GRPO, matching the official BIRD scoring.

1.0  the query runs and returns the gold result, compared as sets of rows
     like the official BIRD metric;
0.1  it runs and returns something else (or too many rows);
0.0  it fails: no SQL, a syntax or schema error, or a timeout.

A timeout gets 0, not 0.1: the query never finished, so it should not count
as valid SQL. Gold results are cached per worker process.
"""
import os
from multiprocessing import get_context

from src.execution.runner import connect_readonly, db_path, run_query
from src.execution.scoring import extract_sql

REWARD_CORRECT = 1.0
REWARD_RUNS = 0.1
REWARD_FAIL = 0.0
MAX_ROWS = 100_000

_gold_cache = {}


def _gold(data_root, source, db_id, gold_sql):
    key = (source, db_id, gold_sql)
    if key not in _gold_cache:
        con = connect_readonly(db_path(data_root, source, db_id))
        try:
            rows = frozenset(map(tuple, con.execute(gold_sql).fetchall()))
        finally:
            con.close()
        if len(_gold_cache) > 20_000:
            _gold_cache.clear()
        _gold_cache[key] = rows
    return _gold_cache[key]


def score_completion(data_root, source, db_id, gold_sql, text, timeout=15):
    """Reward for one model output (reasoning text with a ```sql block)."""
    sql = extract_sql(text)
    if not sql:
        return REWARD_FAIL
    try:
        gold = _gold(data_root, source, db_id, gold_sql)
    except Exception:
        return None                      # broken gold: the caller drops the question
    con = connect_readonly(db_path(data_root, source, db_id))
    try:
        status, rows = run_query(con, sql, timeout, max_rows=MAX_ROWS)
    finally:
        con.close()
    if status == "ok":
        return REWARD_CORRECT if frozenset(map(tuple, rows)) == gold else REWARD_RUNS
    if status == "toobig":
        return REWARD_RUNS
    return REWARD_FAIL                   # error or timeout


def _score(args):
    return score_completion(*args)


class RewardPool:
    """Scores many outputs in parallel worker processes."""

    def __init__(self, data_root, timeout=15, workers=None):
        self.data_root, self.timeout = data_root, timeout
        self.pool = get_context("spawn").Pool(workers or os.cpu_count())

    def score(self, items):
        """items: (row, text) pairs, row with source, db_id and gold_sql."""
        tasks = [(self.data_root, r["source"], r["db_id"], r["gold_sql"], t, self.timeout)
                 for r, t in items]
        return self.pool.map(_score, tasks, chunksize=4)

    def close(self):
        self.pool.close()
        self.pool.join()
