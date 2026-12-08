"""Parse, filter and re-render the schema block of an OmniSQL prompt.

An OmniSQL prompt holds its schema between "Database Schema:\\n" and
"\\nThis schema describes the database's structure", as CREATE TABLE blocks:

    CREATE TABLE singer (
        Singer_ID number, -- example: [1, 2]
        `Song Name` text, -- example: ['You', 'Dangerous']
        PRIMARY KEY (Singer_ID),
        CONSTRAINT fk_x FOREIGN KEY (Song_ID) REFERENCES song (Song_ID)
    );

Rendering a parsed schema with nothing removed reproduces the original text
exactly, so a filtered prompt differs from the original only in what was
removed.
"""
import re
from dataclasses import dataclass, field

SCHEMA_START = "Database Schema:\n"
SCHEMA_END = "\nThis schema describes the database's structure"
TABLE_SEP = "\n\n"

_HEADER = re.compile(r"^CREATE TABLE (`[^`]+`|\"[^\"]+\"|\[[^\]]+\]|\S+) \($")
_FK = re.compile(
    r"FOREIGN KEY \((?P<cols>[^)]*)\) REFERENCES "
    r"(?P<table>`[^`]+`|\"[^\"]+\"|\[[^\]]+\]|[^\s(]+) ?\((?P<refcols>[^)]*)\)",
    re.I)


class SchemaParseError(ValueError):
    pass


def norm(name):
    """Identifier key: quotes stripped, lowercased."""
    name = name.strip()
    if len(name) >= 2 and (name[0], name[-1]) in (("`", "`"), ('"', '"'), ("[", "]")):
        name = name[1:-1]
    return name.lower()


def split_idents(text):
    """Split 'a, `b c`, "d"' into raw identifiers, respecting quotes."""
    out, cur, quote = [], "", None
    closing = {"`": "`", '"': '"', "[": "]"}
    for ch in text:
        if quote:
            cur += ch
            if ch == closing[quote]:
                quote = None
        elif ch in closing:
            quote = ch
            cur += ch
        elif ch == ",":
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _first_ident(code):
    code = code.lstrip()
    for open_, close in (("`", "`"), ('"', '"'), ("[", "]")):
        if code.startswith(open_):
            end = code.find(close, 1)
            if end < 0:
                raise SchemaParseError(f"unclosed identifier: {code!r}")
            return code[:end + 1], code[end + 1:].strip()
    parts = code.split(None, 1)
    return parts[0], (parts[1] if len(parts) > 1 else "")


@dataclass
class Item:
    kind: str              # column | pk | fk | other
    indent: str
    code: str              # without indent, trailing comma or comment
    comment: str           # " -- ..." including its leading space, or ""
    name: str = ""         # column key (kind == column)
    col_type: str = ""     # column type (kind == column)
    cols: list = field(default_factory=list)      # raw idents (pk / fk local)
    ref_table: str = ""    # key of referenced table (fk)
    ref_cols: list = field(default_factory=list)  # raw idents (fk)

    def render(self, comma):
        return f"{self.indent}{self.code}{',' if comma else ''}{self.comment}"


@dataclass
class Table:
    raw_name: str
    header: str
    items: list
    footer: str
    last_comma: bool       # the original last item ended with a comma

    @property
    def key(self):
        return norm(self.raw_name)

    def column_keys(self):
        return [i.name for i in self.items if i.kind == "column"]

    def render(self):
        n = len(self.items)
        lines = [self.header]
        lines += [it.render(i < n - 1 or self.last_comma) for i, it in enumerate(self.items)]
        lines.append(self.footer)
        return "\n".join(lines)


def _parse_item(line):
    stripped = line.lstrip(" ")
    indent = line[:len(line) - len(stripped)]
    cut = stripped.find(" -- ")
    code, comment = (stripped, "") if cut < 0 else (stripped[:cut], stripped[cut:])
    code = code.rstrip()
    had_comma = code.endswith(",")
    if had_comma:
        code = code[:-1].rstrip()
    upper = code.upper()
    if upper.startswith("PRIMARY KEY"):
        m = re.search(r"\((.*)\)", code)
        item = Item("pk", indent, code, comment, cols=split_idents(m.group(1)) if m else [])
    elif "FOREIGN KEY" in upper:
        m = _FK.search(code)
        if not m:
            item = Item("other", indent, code, comment)
        else:
            item = Item("fk", indent, code, comment, cols=split_idents(m.group("cols")),
                        ref_table=norm(m.group("table")),
                        ref_cols=split_idents(m.group("refcols")))
    else:
        raw, rest = _first_ident(code)
        item = Item("column", indent, code, comment, name=norm(raw),
                    col_type=rest.split()[0] if rest else "")
    return item, had_comma


def parse_schema_text(text):
    """Parse the text between SCHEMA_START and SCHEMA_END into Tables."""
    blocks = text.split(TABLE_SEP)
    tables = []
    for blk in blocks:
        lines = blk.split("\n")
        m = _HEADER.match(lines[0])
        if not m or len(lines) < 2 or lines[-1] != ");":
            raise SchemaParseError(f"unexpected table block: {lines[0][:80]!r}")
        items, last_comma = [], False
        for line in lines[1:-1]:
            item, last_comma = _parse_item(line)
            items.append(item)
        tables.append(Table(m.group(1), lines[0], items, lines[-1], last_comma))
    if TABLE_SEP.join(t.render() for t in tables) != text:
        raise SchemaParseError("schema does not round-trip")
    return tables


def split_prompt(prompt):
    """Return (before, schema_text, after) around the schema block."""
    if prompt.count(SCHEMA_START) != 1 or prompt.count(SCHEMA_END) != 1:
        raise SchemaParseError("prompt has no unique schema block")
    start = prompt.index(SCHEMA_START) + len(SCHEMA_START)
    end = prompt.index(SCHEMA_END)
    return prompt[:start], prompt[start:end], prompt[end:]


def parse_prompt_schema(prompt):
    return parse_schema_text(split_prompt(prompt)[1])


def schema_dict(tables):
    """{table_key: {column_key: type}}"""
    return {t.key: {i.name: i.col_type for i in t.items if i.kind == "column"}
            for t in tables}


def filter_tables(tables, keep):
    """Keep only some tables and columns.

    keep maps table_key -> set of column keys, or None for every column.
    A kept table whose column set is empty keeps its primary-key columns,
    or its first column if it has no primary key, so it never renders empty.
    Primary keys are cut down to kept columns. A foreign key is kept only
    when its local columns and its referenced table and columns are all kept.
    """
    def col_kept(tkey, ckey):
        cols = keep.get(tkey, set())
        return cols is None or ckey in cols

    keep = dict(keep)
    by_key = {t.key: t for t in tables}
    for tkey, cols in list(keep.items()):
        if cols is not None and not cols and tkey in by_key:
            t = by_key[tkey]
            pk = [norm(c) for i in t.items if i.kind == "pk" for c in i.cols]
            keep[tkey] = set(pk) or set(t.column_keys()[:1])

    out = []
    for t in tables:
        if t.key not in keep:
            continue
        items = []
        for it in t.items:
            if it.kind == "column":
                if col_kept(t.key, it.name):
                    items.append(it)
            elif it.kind == "pk":
                cols = [c for c in it.cols if col_kept(t.key, norm(c))]
                if cols == it.cols:
                    items.append(it)
                elif cols:
                    items.append(Item("pk", it.indent, f"PRIMARY KEY ({', '.join(cols)})",
                                      it.comment, cols=cols))
            elif it.kind == "fk":
                if (it.ref_table in keep
                        and all(col_kept(t.key, norm(c)) for c in it.cols)
                        and all(col_kept(it.ref_table, norm(c)) for c in it.ref_cols)):
                    items.append(it)
            elif keep[t.key] is None:
                items.append(it)
        out.append(Table(t.raw_name, t.header, items, t.footer, t.last_comma))
    return out


def replace_schema(prompt, tables):
    before, _, after = split_prompt(prompt)
    return before + TABLE_SEP.join(t.render() for t in tables) + after
