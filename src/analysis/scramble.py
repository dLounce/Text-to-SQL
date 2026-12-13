"""Rename database columns into messy, abbreviated forms.

Used to measure (and later train) schema understanding: the question keeps
its natural wording while the schema uses names like `free_ml_cnt_k_12`.

The renaming depends only on the column name, so a name that appears in
several tables gets the same new name everywhere (unless that would clash
inside one table). Only columns are renamed; table names are kept.
"""
import re
import sqlite3

from src.analysis.schema import (_FK, _first_ident, norm, split_idents,
                                 split_prompt, parse_schema_text, TABLE_SEP)

ABBREV = {
    "number": "num", "amount": "amt", "quantity": "qty", "count": "cnt", "date": "dt",
    "name": "nm", "code": "cd", "description": "dscr", "address": "addr", "average": "avg",
    "total": "tot", "percent": "pct", "percentage": "pct", "identifier": "id", "type": "typ",
    "status": "stat", "year": "yr", "month": "mon", "first": "fst", "last": "lst",
    "minimum": "min", "maximum": "max", "phone": "ph", "category": "cat", "value": "val",
    "price": "prc", "height": "hgt", "weight": "wgt", "birthday": "bday", "gender": "gndr",
    "employee": "emp", "customer": "cust", "product": "prod", "account": "acct",
    "transaction": "txn", "district": "dist", "county": "cnty", "grade": "grd",
    "enrollment": "enrl", "level": "lvl", "school": "schl", "student": "stu",
    "number_of": "num", "position": "pos", "rating": "rtg", "result": "res",
    "season": "ssn", "player": "plyr", "team": "tm", "points": "pts", "time": "tm",
}

# SQLite keywords a new name must not equal.
KEYWORDS = set("""abort action add after all alter always analyze and as asc attach autoincrement
before begin between by cascade case cast check collate column commit conflict constraint create
cross current current_date current_time current_timestamp database default deferrable deferred
delete desc detach distinct do drop each else end escape except exclude exclusive exists explain
fail filter first following for foreign from full generated glob group groups having if ignore
immediate in index indexed initially inner insert instead intersect into is isnull join key last
left like limit match materialized natural no not nothing notnull null nulls of offset on or order
others outer over partition plan pragma preceding primary query raise range recursive references
regexp reindex release rename replace restrict returning right rollback row rows savepoint select
set table temp temporary then ties to transaction trigger unbounded union unique update using
vacuum values view virtual when where window with without""".split())

_VOWELS = set("aeiou")


def _words(name):
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)        # camelCase
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", name)     # CDSCode -> CDS Code
    return [w for w in re.split(r"[^A-Za-z0-9]+", name) if w]


def _abbrev_word(word):
    low = word.lower()
    if low in ABBREV:
        return ABBREV[low]
    if low.isdigit() or len(low) <= 3 or (word.isupper() and len(word) <= 5):
        return low
    skeleton = low[0] + "".join(c for c in low[1:] if c not in _VOWELS)
    return skeleton[:4] if len(skeleton) >= 2 else low[:4]


def abbreviate(name):
    """'Free Meal Count (K-12)' -> 'free_ml_cnt_k_12'."""
    new = "_".join(_abbrev_word(w) for w in _words(name)) or "col"
    if new[0].isdigit():
        new = "c" + new
    if new in KEYWORDS:
        new += "_c"
    return new


def db_columns(con):
    """{table: [column, ...]} in schema order, real names from the database."""
    tables = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    return {t: [r[1] for r in con.execute(f'PRAGMA table_info("{t}")')] for t in tables}


def make_rename_map(columns):
    """{table: {old_column: new_column}}, unique within each table (case-insensitive)."""
    out = {}
    for table, cols in columns.items():
        used, m = set(), {}
        for c in cols:
            new = abbreviate(c)
            base, k = new, 2
            while new.lower() in used:
                new, k = f"{base}_{k}", k + 1
            used.add(new.lower())
            m[c] = new
        out[table] = m
    return out


def rename_database(path, rename_map):
    """Apply the map to a writable copy of a database (ALTER TABLE ... RENAME COLUMN)."""
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=DELETE")       # no WAL side files on read-only disks
    for table, m in rename_map.items():
        # rename via temporary names first, so swaps and case-only changes never clash
        for i, old in enumerate(m):
            if m[old] != old:
                con.execute(f'ALTER TABLE "{table}" RENAME COLUMN "{old}" TO "__tmp_{i}"')
        for i, old in enumerate(m):
            if m[old] != old:
                con.execute(f'ALTER TABLE "{table}" RENAME COLUMN "__tmp_{i}" TO "{m[old]}"')
    con.commit()
    con.close()


def _lower_map(rename_map):
    return {norm(t): {norm(o): n for o, n in m.items()} for t, m in rename_map.items()}


def rename_schema_text(schema_text, rename_map):
    """Rename columns in an OmniSQL schema block (column lines, primary and foreign keys)."""
    lm = _lower_map(rename_map)
    tables = parse_schema_text(schema_text)
    for t in tables:
        cols = lm.get(t.key, {})
        for it in t.items:
            if it.kind == "column":
                raw, rest = _first_ident(it.code)
                if norm(raw) in cols:
                    it.code = cols[norm(raw)] + (" " + rest if rest else "")
            elif it.kind == "pk":
                new = ", ".join(cols.get(norm(c), c) for c in it.cols)
                it.code = re.sub(r"\(.*\)", lambda _: f"({new})", it.code, count=1)
            elif it.kind == "fk":
                ref = lm.get(it.ref_table, {})
                m = _FK.search(it.code)
                local = ", ".join(cols.get(norm(c), c) for c in split_idents(m.group("cols")))
                remote = ", ".join(ref.get(norm(c), c) for c in split_idents(m.group("refcols")))
                it.code = (it.code[:m.start()] +
                           f"FOREIGN KEY ({local}) REFERENCES {m.group('table')} ({remote})" +
                           it.code[m.end():])
    return TABLE_SEP.join(t.render() for t in tables)


_OPS = r"\s*(=|!=|<>|<=|>=|<|>|\bIN\b|\bLIKE\b|\bIS\b|\bBETWEEN\b|\bNOT\b)"


def _distinctive(name):
    """True for names that read as identifiers rather than English words:
    underscores, digits, spaces or symbols, or a capital after the first letter
    (CDSCode, driverId, IRC)."""
    return bool(re.search(r"[_\d\s()%/-]", name) or re.search(r".[A-Z]", name))


def rename_in_text(text, rename_map):
    """Rename column mentions in BIRD evidence text.

    Backticked or table-qualified names are always renamed. Bare names are
    renamed when they look like identifiers (underscores, digits, camelCase,
    all-caps) or are used like code (followed by an operator, or inside a
    function call). Plain English words such as 'name' are otherwise left alone.
    Returns (new_text, number_of_replacements).
    """
    flat = {}
    for m in rename_map.values():
        for old, new in m.items():
            flat.setdefault(old, new)
    count = 0
    for old in sorted(flat, key=len, reverse=True):
        new = flat[old]
        if new == old:
            continue
        esc = re.escape(old)
        patterns = [rf"`{esc}`", rf'"{esc}"', rf"(?<=\.){esc}\b"]
        if _distinctive(old):
            patterns.append(rf"(?<![\w`]){esc}(?![\w`])")
        else:
            patterns += [rf"(?<![\w`.]){esc}(?={_OPS})", rf"(?<=\()\s*{esc}(?=\s*\))"]
        for p in patterns:
            text, n = re.subn(p, new, text)
            count += n
    return text, count


def split_question(prompt, evidence):
    """Return (before, evidence, after) for a BIRD prompt whose question block
    starts with the evidence line. Raises if the evidence is not found there."""
    key = "Question:\n"
    i = prompt.index(key) + len(key)
    if evidence and prompt[i:i + len(evidence)] == evidence:
        return prompt[:i], evidence, prompt[i + len(evidence):]
    raise ValueError("evidence not found at the start of the question block")


def scramble_prompt(prompt, evidence, rename_map, keep_evidence=True):
    """Rename columns in the schema and evidence; optionally drop the evidence.
    Returns (new_prompt, evidence_replacements)."""
    before, schema, after = split_prompt(prompt)
    prompt = before + rename_schema_text(schema, rename_map) + after
    n = 0
    if evidence:
        pre, ev, post = split_question(prompt, evidence)
        if keep_evidence:
            ev, n = rename_in_text(ev, rename_map)
            prompt = pre + ev + post
        else:
            prompt = pre + post.lstrip("\n")
    return prompt, n


def drop_evidence(prompt, evidence):
    if not evidence:
        return prompt
    pre, _, post = split_question(prompt, evidence)
    return pre + post.lstrip("\n")
