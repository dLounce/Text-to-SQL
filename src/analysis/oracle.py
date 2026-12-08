"""Build oracle-schema versions of test rows.

The oracle prompt is the original prompt with its schema cut down to what
the gold SQL uses, so the model no longer has to find the right tables and
columns. The accuracy gap between the normal and the oracle run measures how
much schema linking costs.

level="tables": keep every column of the tables the gold SQL uses.
level="columns": keep only the columns the gold SQL uses (plus the primary
and foreign keys among them).
"""
from collections import defaultdict

from src.analysis.schema import (filter_tables, parse_prompt_schema, replace_schema,
                                 schema_dict, split_prompt)
from src.analysis.sql_items import sql_items

LEVELS = ("tables", "columns")


def oracle_prompt(prompt, gold_sql, level):
    if level not in LEVELS:
        raise ValueError(f"level must be one of {LEVELS}")
    tables = parse_prompt_schema(prompt)
    items = sql_items(gold_sql, schema_dict(tables))
    if not items.tables:
        raise ValueError("gold SQL uses no table of the schema")
    keep = ({t: None for t in items.tables} if level == "tables" else items.keep_map())
    return replace_schema(prompt, filter_tables(tables, keep))


def make_oracle_rows(rows, level):
    """Return (new_rows, stats). Order and length match rows, so predictions
    on the two files can be compared question by question. A row whose
    prompt or gold SQL cannot be processed keeps its original prompt and
    gets oracle_ok=False."""
    out, failures = [], defaultdict(int)
    kept = defaultdict(list)
    for r in rows:
        new = dict(r)
        try:
            new["input_seq"] = oracle_prompt(r["input_seq"], r["gold_sql"], level)
            new["oracle_ok"] = True
            before = len(split_prompt(r["input_seq"])[1])
            after = len(split_prompt(new["input_seq"])[1])
            kept[r.get("source", "all")].append(after / before if before else 1.0)
        except Exception as e:
            new["oracle_ok"] = False
            failures[type(e).__name__] += 1
        out.append(new)
    stats = {
        "level": level,
        "rows": len(rows),
        "failed": sum(failures.values()),
        "failures_by_type": dict(failures),
        "mean_schema_chars_kept": {s: round(sum(v) / len(v), 3) for s, v in kept.items()},
    }
    return out, stats
