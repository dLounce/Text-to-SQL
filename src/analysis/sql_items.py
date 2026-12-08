"""Find the schema tables and columns a SQL query uses, with sqlglot."""
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope

from src.analysis.schema import norm


@dataclass
class SqlItems:
    tables: set = field(default_factory=set)       # table keys
    columns: dict = field(default_factory=dict)    # table key -> set of column keys
    star_tables: set = field(default_factory=set)  # tables selected with * or t.*

    def column_pairs(self):
        return {(t, c) for t, cols in self.columns.items() for c in cols}

    def keep_map(self):
        """Argument for schema.filter_tables at column level."""
        return {t: (None if t in self.star_tables else set(self.columns.get(t, ())))
                for t in self.tables}


def _ident(node):
    return norm(node.name) if node is not None else ""


def sql_items(sql, schema):
    """Tables and columns of `schema` ({table: {column: type}}) used by sql.

    Raises sqlglot.errors.ParseError if sql does not parse. Column resolution:
    a qualified column goes to the table its qualifier names in its scope (or,
    for correlated references, anywhere in the query). An unqualified column
    goes to every table in its scope that has a column of that name, so an
    ambiguous name can be counted under more than one table. Names that match
    no schema column (select aliases, double-quoted strings) are ignored.
    """
    tree = sqlglot.parse_one(sql, read="sqlite")
    if tree is None:
        raise sqlglot.errors.ParseError("empty statement")

    items = SqlItems()
    global_alias = {}
    for t in tree.find_all(exp.Table):
        key = _ident(t)
        if key in schema:
            items.tables.add(key)
            global_alias[norm(t.alias_or_name)] = key
            global_alias.setdefault(key, key)

    def add(tkey, ckey):
        if ckey in schema.get(tkey, {}):
            items.columns.setdefault(tkey, set()).add(ckey)
            return True
        return False

    def resolve(col, local_alias):
        name = norm(col.name)
        qual = norm(col.table) if col.table else ""
        if qual:
            tkey = local_alias.get(qual) or global_alias.get(qual)
            if tkey:
                add(tkey, name)
            return
        hits = [t for t in set(local_alias.values()) if add(t, name)]
        if not hits:
            for t in items.tables:
                add(t, name)

    def mark_stars(select, local_alias):
        if not isinstance(select, exp.Select):
            return
        for proj in select.expressions:
            if isinstance(proj, exp.Star):
                items.star_tables.update(local_alias.values())
            elif isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
                tkey = local_alias.get(norm(proj.table)) or global_alias.get(norm(proj.table))
                if tkey:
                    items.star_tables.add(tkey)

    try:
        scopes = traverse_scope(tree)
    except Exception:
        scopes = None

    if scopes:
        for scope in scopes:
            local_alias = {norm(alias): _ident(src) for alias, src in scope.sources.items()
                           if isinstance(src, exp.Table) and _ident(src) in schema}
            for col in scope.columns:
                if not isinstance(col.this, exp.Star):
                    resolve(col, local_alias)
            mark_stars(scope.expression, local_alias)
    else:
        for col in tree.find_all(exp.Column):
            if not isinstance(col.this, exp.Star):
                resolve(col, global_alias)
        for select in tree.find_all(exp.Select):
            mark_stars(select, global_alias)

    items.star_tables &= items.tables
    return items
