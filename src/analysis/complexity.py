"""How complex a SQL query is, from its structure.

sql_features counts the parts of a query that make it harder to write: tables
joined, nested queries, aggregates, grouping, sorting with a limit,
arithmetic, CASE, set operations and window functions. complexity_score
weighs them into one number: 0 for `SELECT x FROM t`, about 2-4 for a
typical BIRD question, 10 or more for multi-join nested queries.
"""
import sqlglot
from sqlglot import exp

WEIGHTS = {
    "tables": 1.0,        # each table beyond the first (every one is a join to get right)
    "subqueries": 2.0,    # each nested SELECT
    "aggregates": 0.5,    # COUNT, SUM, AVG, MAX, MIN ...
    "group_by": 1.0,
    "having": 1.0,
    "order_limit": 0.5,   # ORDER BY ... LIMIT: "the top / highest ..."
    "distinct": 0.5,
    "arithmetic": 0.5,    # each + - * / (ratios, percentages, differences)
    "case": 1.0,          # each CASE / IIF
    "set_ops": 2.0,       # UNION, INTERSECT, EXCEPT
    "windows": 2.0,       # OVER (...)
    "conditions": 0.25,   # each AND/OR-joined condition beyond the first
}


def sql_features(sql):
    """Counts of the structures listed in WEIGHTS. Raises sqlglot ParseError."""
    tree = sqlglot.parse_one(sql, read="sqlite")
    selects = list(tree.find_all(exp.Select))
    tables = {t.name.lower() for t in tree.find_all(exp.Table)}
    return {
        "tables": max(len(tables) - 1, 0),
        "subqueries": max(len(selects) - 1, 0),
        "aggregates": sum(1 for _ in tree.find_all(exp.AggFunc)),
        "group_by": sum(1 for _ in tree.find_all(exp.Group)),
        "having": sum(1 for _ in tree.find_all(exp.Having)),
        "order_limit": sum(1 for s in selects if s.args.get("order") and s.args.get("limit")),
        "distinct": sum(1 for _ in tree.find_all(exp.Distinct)),
        "arithmetic": sum(1 for _ in tree.find_all(exp.Add, exp.Sub, exp.Mul, exp.Div)),
        "case": sum(1 for _ in tree.find_all(exp.Case, exp.If)),
        "set_ops": sum(1 for _ in tree.find_all(exp.Union, exp.Intersect, exp.Except)),
        "windows": sum(1 for _ in tree.find_all(exp.Window)),
        "conditions": sum(1 for _ in tree.find_all(exp.And, exp.Or)),
    }


def complexity_score(sql, weights=WEIGHTS):
    """Weighted sum of sql_features; None if the query does not parse."""
    try:
        f = sql_features(sql)
    except (sqlglot.errors.ParseError, sqlglot.errors.TokenError):
        return None
    return sum(weights[k] * v for k, v in f.items())
