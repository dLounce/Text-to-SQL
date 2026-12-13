"""Add BIRD's column descriptions to an OmniSQL schema block.

BIRD ships database_description/<table>.csv for every database, with a
plain-English meaning for each column and often a value description
("F: female; M: male", "eligible free rate = Free Meal Count / Enrollment").
This module appends them to the column comments in the prompt:

    SEX text, -- example: ['F', 'M'] | meaning: Sex | values: F: female; M: male

The files are inconsistent (UTF-8 with or without BOM, Windows-1252, CRLF,
stray spaces in names), so loading is lenient and reports what it skipped.
"""
import csv
import io
import os
import re

from src.analysis.schema import norm, parse_schema_text, split_prompt, TABLE_SEP

MAX_MEANING = 150
MAX_VALUES = 250


def _read_text(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _clean(text, limit):
    text = re.sub(r"commonsense evidence:\s*", "", text or "", flags=re.I)
    text = re.sub(r"[;,.]?\s*\n\s*", "; ", text.strip())
    text = re.sub(r"\s+", " ", text).strip(" ;")
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


def _key(text):
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def load_descriptions(db_dir):
    """{table_key: {column_key: (meaning, values)}} from database_description/*.csv."""
    out = {}
    ddir = os.path.join(db_dir, "database_description")
    if not os.path.isdir(ddir):
        return out
    for fn in sorted(os.listdir(ddir)):
        if not fn.lower().endswith(".csv"):
            continue
        reader = csv.DictReader(io.StringIO(_read_text(os.path.join(ddir, fn))))
        cols = {}
        for row in reader:
            row = {(k or "").strip().lower(): (v or "") for k, v in row.items()}
            name = row.get("original_column_name", "").strip()
            if not name:
                continue
            meaning = row.get("column_description", "").strip() or row.get("column_name", "").strip()
            meaning = "" if _key(meaning) == _key(name) else _clean(meaning, MAX_MEANING)
            values = _clean(row.get("value_description", ""), MAX_VALUES)
            if _key(values) and _key(values) in (_key(meaning), _key(name)):
                values = ""                     # only repeats the meaning or the name
            if meaning or values:
                cols[norm(name)] = (meaning, values)
        out[norm(fn[:-4].strip())] = cols
    return out


def add_descriptions(schema_text, descriptions):
    """Append meanings and value descriptions to the column comments.
    Returns (new_text, columns_described)."""
    tables = parse_schema_text(schema_text)
    n = 0
    for t in tables:
        cols = descriptions.get(t.key, {})
        for it in t.items:
            if it.kind != "column" or it.name not in cols:
                continue
            meaning, values = cols[it.name]
            have = _key(it.comment)
            if meaning and _key(meaning) in have:
                meaning = ""                    # OmniSQL's comment already says it
            if values and _key(values) in have:
                values = ""
            if not (meaning or values):
                continue
            extra = (f"meaning: {meaning}" if meaning else "") + \
                    (" | " if meaning and values else "") + (f"values: {values}" if values else "")
            it.comment = f"{it.comment} | {extra}" if it.comment else f" -- {extra}"
            n += 1
    return TABLE_SEP.join(t.render() for t in tables), n


def describe_prompt(prompt, descriptions):
    before, schema, after = split_prompt(prompt)
    schema, n = add_descriptions(schema, descriptions)
    return before + schema + after, n
