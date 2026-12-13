"""Self-consistency: run every sampled query and keep the most common result.

For each question, execute_candidates runs all sampled queries once. It
groups them by result, compared as sets of rows like the official BIRD
metric. It also marks which groups match the gold result. Queries that fail
or time out get no vote. choose() then picks the largest group, breaking a
tie by the earliest candidate. If every candidate fails, choose() falls back
to the first one. Because the groups are known for every candidate, accuracy
for any k <= n comes from the same single run.
"""
import os
from multiprocessing import Pool

from src.execution.runner import connect_readonly, db_path, run_query
from src.execution.scoring import extract_sql

MAX_ROWS = 100_000


def _rows(con, sql, timeout):
    status, rows = run_query(con, sql, timeout, max_rows=MAX_ROWS)
    return frozenset(map(tuple, rows)) if status == "ok" else None


def execute_candidates(data_root, source, db_id, gold_sql, candidates, timeout=30,
                       gold_source=None):
    """Returns (groups, correct): groups[i] is the result group of candidate i
    (-1 if it failed), correct[g] says whether group g matches the gold result."""
    con = connect_readonly(db_path(data_root, source, db_id))
    try:
        if gold_source and gold_source != source:
            gcon = connect_readonly(db_path(data_root, gold_source, db_id))
            try:
                gold = frozenset(map(tuple, gcon.execute(gold_sql).fetchall()))
            finally:
                gcon.close()
        else:
            gold = frozenset(map(tuple, con.execute(gold_sql).fetchall()))
        keys, groups, seen = {}, [], {}
        for text in candidates:
            sql = extract_sql(text)
            if sql not in seen:                 # samples often repeat: run each text once
                res = _rows(con, sql, timeout)
                seen[sql] = -1 if res is None else keys.setdefault(res, len(keys))
            groups.append(seen[sql])
        correct = [False] * len(keys)
        for res, g in keys.items():
            correct[g] = res == gold
        return groups, correct
    finally:
        con.close()


def choose(groups):
    """Index of the candidate to answer with: the first member of the largest
    group, ties broken by the earliest candidate; 0 if every candidate failed."""
    sizes = {}
    for g in groups:
        if g >= 0:
            sizes[g] = sizes.get(g, 0) + 1
    if not sizes:
        return 0
    best = max(sizes.values())
    return next(i for i, g in enumerate(groups) if g >= 0 and sizes[g] == best)


def _task(args):
    idx, data_root, p, timeout = args
    groups, correct = execute_candidates(data_root, p["source"], p["db_id"], p["gold_sql"],
                                         p["candidates"], timeout, p.get("gold_source"))
    return idx, groups, correct


def run_votes(preds, data_root, timeout=30, workers=None):
    """{idx: (groups, correct)} for every question in preds."""
    tasks = [(p["idx"], data_root, p, timeout) for p in preds]
    with Pool(workers or os.cpu_count()) as pool:
        return {i: (g, c) for i, g, c in pool.imap_unordered(_task, tasks, chunksize=4)}


def summarize(votes, ks):
    """Accuracy per k, using the first k candidates of each question:
    maj = majority vote, pass = any candidate right (the ceiling for any picker),
    first = the first sample alone."""
    out = {}
    for k in ks:
        maj = pas = first = 0
        for groups, correct in votes.values():
            g = groups[:k]
            pick = g[choose(g)]
            maj += pick >= 0 and correct[pick]
            pas += any(x >= 0 and correct[x] for x in g)
            first += g[0] >= 0 and correct[g[0]]
        n = len(votes)
        out[k] = {"maj": maj / n, "pass": pas / n, "first": first / n}
    return out
