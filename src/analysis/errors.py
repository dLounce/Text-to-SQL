"""Sort wrong predictions into schema-linking errors and other errors.

The categories are a heuristic, read from the tables and columns each query
uses, not a proof of why a query is wrong. A prediction can use different
columns from the gold SQL and still be logically right, but it was scored
wrong, so a column difference is a strong hint.
"""
from collections import Counter, defaultdict

from src.analysis.schema import parse_prompt_schema, schema_dict
from src.analysis.sql_items import sql_items
from src.execution.scoring import extract_sql

LINKING = ("wrong_tables", "wrong_columns", "error_unknown_identifier")
CATEGORIES = ("correct", "wrong_tables", "wrong_columns", "right_schema_wrong_logic",
              "wrong_unparsed", "error_unknown_identifier", "error_syntax",
              "error_other", "timeout")


def classify_error_message(message):
    m = (message or "").lower()
    if "no such column" in m or "no such table" in m or "ambiguous column" in m:
        return "error_unknown_identifier"
    if "syntax error" in m or "incomplete input" in m or "unrecognized token" in m:
        return "error_syntax"
    return "error_other"


def categorize(prompt, gold_sql, pred_raw, status, error_message=None):
    """Return (category, details) for one prediction.

    status is the evaluator's: correct, wrong, error or timeout.
    """
    if status == "correct":
        return "correct", {}
    if status == "timeout":
        return "timeout", {}
    if status == "error":
        return classify_error_message(error_message), {"error": error_message}

    schema = schema_dict(parse_prompt_schema(prompt))
    gold = sql_items(gold_sql, schema)
    try:
        pred = sql_items(extract_sql(pred_raw), schema)
    except Exception:
        return "wrong_unparsed", {}

    details = {
        "missing_tables": sorted(gold.tables - pred.tables),
        "extra_tables": sorted(pred.tables - gold.tables),
    }
    if details["missing_tables"] or details["extra_tables"]:
        return "wrong_tables", details

    # Column sets are only comparable where neither query selects *.
    star = gold.star_tables | pred.star_tables
    g = {p for p in gold.column_pairs() if p[0] not in star}
    p = {q for q in pred.column_pairs() if q[0] not in star}
    details["missing_columns"] = sorted(".".join(x) for x in g - p)
    details["extra_columns"] = sorted(".".join(x) for x in p - g)
    if details["missing_columns"] or details["extra_columns"]:
        return "wrong_columns", details
    return "right_schema_wrong_logic", details


def summarize(categories, sources):
    """categories, sources: parallel lists. Returns a report dict."""
    def block(cats):
        counts = Counter(cats)
        failures = sum(v for k, v in counts.items() if k != "correct")
        linking = sum(counts[k] for k in LINKING)
        return {
            "n": len(cats),
            "counts": {k: counts[k] for k in CATEGORIES if counts[k]},
            "failures": failures,
            "linking_failures": linking,
            "linking_share_of_failures": round(linking / failures, 3) if failures else 0.0,
        }

    by_source = defaultdict(list)
    for c, s in zip(categories, sources):
        by_source[s].append(c)
    return {"overall": block(categories),
            "per_source": {s: block(c) for s, c in sorted(by_source.items())}}
