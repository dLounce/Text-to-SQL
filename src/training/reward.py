"""Execution reward for GRPO, matching the official BIRD scoring.

1.0  the query runs and returns the gold result, compared as sets of rows
     like the official BIRD metric;
0.1  it runs and returns something else (or too many rows);
0.0  it fails: no SQL, a syntax or schema error, or a timeout.

A timeout gets 0, not 0.1: the query never finished, so it should not count
as valid SQL.

Results are compared by a digest of their set of rows, so each question's
gold query runs once per training run (in RewardPool) rather than once per
worker, and only the digest crosses between processes. Every query, gold
included, has a time limit, and RewardPool also gives each batch a deadline:
SQLite checks its own time limit only between steps, and a step can stall
on a slow disk.
"""
import hashlib
import multiprocessing
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from src.execution.runner import connect_readonly, db_path, run_query
from src.execution.scoring import extract_sql

REWARD_CORRECT = 1.0
REWARD_RUNS = 0.1
REWARD_FAIL = 0.0
MAX_ROWS = 100_000


def result_digest(rows):
    """Order-free, duplicate-free fingerprint of a result, stable across processes."""
    h = hashlib.sha1()
    for r in sorted({repr(tuple(row)) for row in rows}):
        h.update(r.encode())
        h.update(b"\0")
    return h.hexdigest()


def run_digest(data_root, source, db_id, sql, timeout):
    """(status, digest) for one query; status as in run_query."""
    con = connect_readonly(db_path(data_root, source, db_id))
    try:
        status, rows = run_query(con, sql, timeout, max_rows=MAX_ROWS)
    finally:
        con.close()
    return status, (result_digest(rows) if status == "ok" else None)


def gold_digest(data_root, source, db_id, gold_sql, timeout):
    """Digest of the gold result, or None if the gold query fails, times out
    or returns too many rows (the question is then dropped)."""
    try:
        status, digest = run_digest(data_root, source, db_id, gold_sql, timeout)
    except Exception:
        return None
    return digest if status == "ok" else None


def score_against(data_root, source, db_id, gold, text, timeout):
    """Reward for one model output, given the gold digest."""
    sql = extract_sql(text)
    if not sql:
        return REWARD_FAIL
    try:
        status, digest = run_digest(data_root, source, db_id, sql, timeout)
    except Exception:
        return REWARD_FAIL
    if status == "ok":
        return REWARD_CORRECT if digest == gold else REWARD_RUNS
    if status == "toobig":
        return REWARD_RUNS
    return REWARD_FAIL                   # error or timeout


def score_completion(data_root, source, db_id, gold_sql, text, timeout=15):
    """Reward for one output; None if the gold query itself does not work."""
    gold = gold_digest(data_root, source, db_id, gold_sql, max(timeout, 30))
    if gold is None:
        return None
    return score_against(data_root, source, db_id, gold, text, timeout)


def _gold_task(args):
    return gold_digest(*args)


def _score_task(args):
    return score_against(*args)


class RewardPool:
    """Scores many outputs in parallel worker processes.

    Gold digests are kept for the whole run. A batch that is not done by its
    deadline (a query stuck on disk) gets 0 for the unfinished answers, or
    None for unfinished gold queries, and the worker processes are replaced.
    """

    def __init__(self, data_root, timeout=15, workers=None, gold_timeout=60):
        self.data_root, self.timeout, self.gold_timeout = data_root, timeout, gold_timeout
        self.workers = workers or os.cpu_count()
        self.gold = {}
        self.killed = 0                  # batches cut off at the deadline
        self._start()

    def _start(self):
        self.pool = multiprocessing.get_context("spawn").Pool(self.workers)

    def _run(self, fn, tasks, wait, default):
        jobs = [self.pool.apply_async(fn, (t,)) for t in tasks]
        deadline, out, late = time.time() + wait, [], False
        for j in jobs:
            try:
                out.append(j.get(timeout=max(0.01, deadline - time.time())))
            except multiprocessing.TimeoutError:
                out.append(default)
                late = True
        if late:
            self.killed += 1
            self.pool.terminate()
            self.pool.join()
            self._start()
        return out

    def score(self, items):
        """items: (row, text) pairs, row with source, db_id and gold_sql.
        Returns one reward per item; None where the gold query does not work."""
        keys = [(r["source"], r["db_id"], r["gold_sql"]) for r, _ in items]
        new = list(dict.fromkeys(k for k in keys if k not in self.gold))
        if new:
            digests = self._run(_gold_task, [(self.data_root, *k, self.gold_timeout) for k in new],
                                self.gold_timeout * 2 + 30, None)
            self.gold.update(zip(new, digests))

        out = [None] * len(items)
        todo = []
        for i, (k, (_, text)) in enumerate(zip(keys, items)):
            if self.gold[k] is None:
                continue
            if not extract_sql(text):
                out[i] = REWARD_FAIL
            else:
                todo.append(i)
        tasks = [(self.data_root, keys[i][0], keys[i][1], self.gold[keys[i]], items[i][1],
                  self.timeout) for i in todo]
        for i, s in zip(todo, self._run(_score_task, tasks, self.timeout * 4 + 30, REWARD_FAIL)):
            out[i] = s
        return out

    def close(self):
        self.pool.close()
        self.pool.join()


def warm_cache(folders, threads=16):
    """Read every database file once so later queries come from memory.
    On Kaggle, /kaggle/input is slow to read the first time."""
    files = []
    for folder in folders:
        for root, _, names in os.walk(folder, followlinks=True):
            files += [os.path.join(root, n) for n in names if n.endswith(".sqlite")]
    total, lock = [0], threading.Lock()

    def read(path):
        n = 0
        with open(path, "rb") as f:
            while True:
                b = f.read(1 << 24)
                if not b:
                    break
                n += len(b)
        with lock:
            total[0] += n

    t = time.time()
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(read, files))
    return len(files), total[0], time.time() - t
