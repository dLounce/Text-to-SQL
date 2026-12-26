"""Answer picking: let the model choose among its own sampled queries.

Voting answers with the largest group of samples that return the same
result. With 8 samples, a right sample exists far more often than the
majority is right, so this module asks the same model to judge instead:

1. group_candidates runs every sample and groups them by result (as sets of
   rows, like the official BIRD metric), keeping a short preview of each
   group's result;
2. for questions where the samples disagree, selection_prompt shows the
   original prompt plus the most common different queries and what they
   return, and asks the model for the correct query (one of them, or a
   corrected one);
3. judge runs the model's query and finds which shown group it matches;
4. apply_rules scores several ways of combining the pick with the vote, so
   one run shows which rule works.

The model judges with its usual SQL-writing prompt, so no new skill or second
model is needed: it stays one trained model.
"""
from src.execution.runner import connect_readonly, db_path, run_query
from src.execution.scoring import extract_sql
from src.evaluation.vote import choose

MAX_ROWS = 100_000
PREVIEW_ROWS = 5
THRESHOLDS = (3, 4, 5, 6, 7)


def preview(rows, n=PREVIEW_ROWS, width=60):
    """One line describing a result: row count and the first few rows."""
    if not rows:
        return "Returns no rows."

    def cell(v):
        s = repr(v)
        return s if len(s) <= width else s[:width - 3] + "..."

    shown = "; ".join("(" + ", ".join(cell(v) for v in r) + ")" for r in rows[:n])
    more = f", first {n} shown" if len(rows) > n else ""
    return f"Returns {len(rows)} row{'s' if len(rows) != 1 else ''}{more}: {shown}"


def _gold(con, gold_sql, timeout):
    status, rows = run_query(con, gold_sql, timeout, max_rows=MAX_ROWS)
    return frozenset(map(tuple, rows)) if status == "ok" else None


def group_candidates(data_root, p, timeout=30):
    """(groups, correct, previews): groups[i] is candidate i's result group
    (-1 if it failed), correct[g] whether group g equals the gold result, and
    previews[g] a short description of group g's result."""
    con = connect_readonly(db_path(data_root, p["source"], p["db_id"]))
    try:
        gold = _gold(con, p["gold_sql"], max(timeout, 120))
        keys, groups, seen, previews = {}, [], {}, []
        for text in p["candidates"]:
            sql = extract_sql(text)
            if sql not in seen:
                status, rows = run_query(con, sql, timeout, max_rows=MAX_ROWS)
                if status != "ok":
                    seen[sql] = -1
                else:
                    key = frozenset(map(tuple, rows))
                    if key not in keys:
                        keys[key] = len(keys)
                        previews.append(preview(rows))
                    seen[sql] = keys[key]
            groups.append(seen[sql])
        return groups, [gold is not None and k == gold for k in keys], previews
    finally:
        con.close()


def ranked(groups, max_groups=4):
    """The most common result groups, largest first (ties: earliest sample),
    as (group, size, first candidate index)."""
    first, size = {}, {}
    for i, g in enumerate(groups):
        if g >= 0:
            first.setdefault(g, i)
            size[g] = size.get(g, 0) + 1
    order = sorted(size, key=lambda g: (-size[g], first[g]))
    return [(g, size[g], first[g]) for g in order[:max_groups]]


NOTE = ("- Some of the candidate queries above may be wrong. Check each one against the "
        "question, the evidence and the schema, then write the correct SQL query: repeat the "
        "right candidate, or write a corrected query if none of them is right.\n")


def selection_prompt(input_seq, sqls, previews):
    """The original prompt with the candidates and their results added after
    the question, and one more instruction."""
    block = "\nCandidate queries written for this question, and what each one returns:\n"
    for i, (sql, prev) in enumerate(zip(sqls, previews), 1):
        block += f"\nCandidate {i}:\n```sql\n{sql}\n```\n{prev}\n"
    head, sep, tail = input_seq.partition("\nInstructions:\n")
    if not sep:
        return input_seq.rstrip("\n") + "\n" + block + "\n" + NOTE
    return head + "\n" + block + sep + NOTE + tail


def judge(data_root, p, shown_sqls, text, timeout=30):
    """Run the model's chosen query. Returns (match, runs, correct): match is
    the position among shown_sqls whose result it equals (-1 if none), runs
    whether it ran, correct whether its result equals the gold result."""
    sql = extract_sql(text or "")
    con = connect_readonly(db_path(data_root, p["source"], p["db_id"]))
    try:
        status, rows = run_query(con, sql, timeout, max_rows=MAX_ROWS) if sql else ("error", None)
        if status != "ok":
            return -1, False, False
        mine = frozenset(map(tuple, rows))
        gold = _gold(con, p["gold_sql"], max(timeout, 120))
        for pos, s in enumerate(shown_sqls):
            st, r = run_query(con, s, timeout, max_rows=MAX_ROWS)
            if st == "ok" and frozenset(map(tuple, r)) == mine:
                return pos, True, gold is not None and mine == gold
        return -1, True, gold is not None and mine == gold
    finally:
        con.close()


def rule_names():
    names = ["majority", "pick", "pick_or_new"]
    for t in THRESHOLDS:
        names += [f"pick_if_top<={t}", f"pick_or_new_if_top<={t}"]
    return names


def apply_rules(groups, correct, shown, verdict):
    """For one question, {rule: (right, source)} where source says which answer
    the rule uses: ("cand", i) for sample i or ("new",) for the model's own query.

    shown: ranked() output for the groups shown to the model (empty if the
    samples did not disagree); verdict: judge() output, or None."""
    maj_i = choose(groups)
    maj = (groups[maj_i] >= 0 and correct[groups[maj_i]], ("cand", maj_i))
    out = {name: maj for name in rule_names()}
    if not shown or verdict is None:
        return out
    match, runs, new_right = verdict
    if match >= 0:
        g, _, i = shown[match]
        pick = (correct[g], ("cand", i))
        pick_new = pick
    else:
        pick = maj
        pick_new = (new_right, ("new",)) if runs else maj
    top = shown[0][1]
    out["pick"], out["pick_or_new"] = pick, pick_new
    for t in THRESHOLDS:
        if top <= t:
            out[f"pick_if_top<={t}"], out[f"pick_or_new_if_top<={t}"] = pick, pick_new
    return out
