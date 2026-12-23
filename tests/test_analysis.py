import pytest

from src.analysis.errors import categorize, classify_error_message, summarize
from src.analysis.oracle import make_oracle_rows, oracle_prompt
from src.analysis.paired import mcnemar_exact_p, paired_block, paired_compare
from src.analysis.schema import (parse_prompt_schema, parse_schema_text, schema_dict,
                                 split_prompt)
from src.analysis.sql_items import sql_items

SCHEMA = """CREATE TABLE school (
    school_id integer, -- example: [1, 2]
    `School Name` text, -- example: ['North High', 'South High']
    city text, -- example: ['Leeds', 'York']
    PRIMARY KEY (school_id)
);

CREATE TABLE student (
    student_id integer, -- example: [10, 11]
    school_id integer, -- example: [1, 2]
    prg_cd text, -- program code, example: ['MSC-CS', 'BSC-EE']
    age integer, -- example: [19, 23]
    PRIMARY KEY (student_id),
    CONSTRAINT fk_student_school_id FOREIGN KEY (school_id) REFERENCES school (school_id)
);

CREATE TABLE sqlite_sequence (
    name text, -- example: ['student']
    seq text, -- example: [11]
);"""

PROMPT = f"""Task Overview:
You are a data science expert.

Database Engine:
SQLite

Database Schema:
{SCHEMA}
This schema describes the database's structure, including tables, columns, primary keys, foreign keys, and any relevant relationships or constraints.

Question:
Which schools have computer science master's students?
"""

JOIN_SQL = ("SELECT T1.`School Name` FROM school AS T1 JOIN student AS T2 "
            "ON T1.school_id = T2.school_id WHERE T2.prg_cd = 'MSC-CS'")


def schema_of(prompt):
    return split_prompt(prompt)[1]


def test_schema_round_trips_exactly():
    tables = parse_schema_text(SCHEMA)
    assert [t.key for t in tables] == ["school", "student", "sqlite_sequence"]
    assert "\n\n".join(t.render() for t in tables) == SCHEMA
    assert tables[2].last_comma  # the sqlite_sequence quirk is kept


def test_oracle_columns_keeps_only_gold_columns():
    out = oracle_prompt(PROMPT, JOIN_SQL, "columns")
    s = schema_of(out)
    assert "`School Name` text" in s and "prg_cd text" in s
    assert "city" not in s and "age" not in s and "sqlite_sequence" not in s
    assert "student_id" not in s                 # PK column not used by gold
    assert "PRIMARY KEY (school_id)" in s
    assert "FOREIGN KEY (school_id) REFERENCES school" in s
    # Everything outside the schema block is unchanged.
    assert out.split("Database Schema:\n")[0] == PROMPT.split("Database Schema:\n")[0]
    assert out.endswith(PROMPT[PROMPT.index("\nThis schema describes"):])
    # The result still parses, with valid commas.
    tables = parse_prompt_schema(out)
    assert tables[1].render().splitlines()[-2].endswith("REFERENCES school (school_id)")


def test_oracle_tables_keeps_whole_tables_and_drops_dangling_fk():
    s = schema_of(oracle_prompt(PROMPT, "SELECT count(*) FROM student", "tables"))
    assert "CREATE TABLE student" in s and "age integer" in s
    assert "CREATE TABLE school" not in s
    assert "FOREIGN KEY" not in s


def test_table_with_no_gold_columns_keeps_primary_key():
    s = schema_of(oracle_prompt(PROMPT, "SELECT count(*) FROM student", "columns"))
    assert "student_id integer" in s and "age" not in s


def test_reused_alias_resolves_per_scope():
    sql = ("SELECT T1.city FROM school AS T1 WHERE T1.school_id IN "
           "(SELECT T1.school_id FROM student AS T1 WHERE T1.age > 20)")
    items = sql_items(sql, schema_dict(parse_schema_text(SCHEMA)))
    assert items.columns == {"school": {"city", "school_id"},
                             "student": {"school_id", "age"}}


def test_double_quoted_string_is_not_a_column():
    items = sql_items('SELECT age FROM student WHERE prg_cd = "MSC-CS"',
                      schema_dict(parse_schema_text(SCHEMA)))
    assert items.columns == {"student": {"age", "prg_cd"}}


def test_select_star_keeps_all_columns():
    items = sql_items("SELECT * FROM school", schema_dict(parse_schema_text(SCHEMA)))
    assert items.keep_map() == {"school": None}


def test_failed_row_keeps_full_prompt():
    rows = [{"input_seq": PROMPT, "gold_sql": JOIN_SQL, "source": "bird"},
            {"input_seq": PROMPT, "gold_sql": "SELEC broken", "source": "bird"}]
    out, stats = make_oracle_rows(rows, "columns")
    assert out[0]["oracle_ok"] and not out[1]["oracle_ok"]
    assert out[1]["input_seq"] == PROMPT
    assert stats["failed"] == 1


@pytest.mark.parametrize("pred,expected", [
    (f"```sql\n{JOIN_SQL}\n```", "right_schema_wrong_logic"),
    ("```sql\nSELECT T1.city FROM school AS T1 JOIN student AS T2 "
     "ON T1.school_id = T2.school_id WHERE T2.prg_cd = 'MSC-CS'\n```", "wrong_columns"),
    ("```sql\nSELECT `School Name` FROM school\n```", "wrong_tables"),
])
def test_categorize_wrong_predictions(pred, expected):
    cat, _ = categorize(PROMPT, JOIN_SQL, pred, "wrong")
    assert cat == expected


def test_error_messages():
    assert classify_error_message("no such column: prog") == "error_unknown_identifier"
    assert classify_error_message('near "FORM": syntax error') == "error_syntax"
    assert classify_error_message("misuse of aggregate") == "error_other"
    assert categorize(PROMPT, JOIN_SQL, "x", "error", "no such table: s")[0] == \
        "error_unknown_identifier"


def test_summarize_linking_share():
    rep = summarize(["correct", "wrong_tables", "wrong_columns", "error_syntax"],
                    ["bird", "bird", "spider", "spider"])
    assert rep["overall"]["failures"] == 3
    assert rep["overall"]["linking_failures"] == 2
    assert rep["per_source"]["bird"]["linking_share_of_failures"] == 1.0


def test_mcnemar_and_paired():
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(0, 10) == pytest.approx(2 / 1024)
    assert mcnemar_exact_p(5, 5) == 1.0
    blk = paired_block([True, True, False, False], [True, False, True, True])
    assert (blk["both_correct"], blk["a_only"], blk["b_only"], blk["neither"]) == (1, 1, 2, 0)
    assert blk["delta_b_minus_a"] == 0.25
    rep = paired_compare({0: True, 1: False}, {0: True, 1: True}, {0: "bird", 1: "spider"})
    assert rep["per_group"]["spider"]["b_only"] == 1


# --- scoring metrics -------------------------------------------------------
import sqlite3 as _sqlite3

from src.execution.runner import db_path as _db_path
from src.execution.scoring import score_prediction as _score


def _make_db(root, source="bird", db_id="t"):
    path = _db_path(str(root), source, db_id)
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = _sqlite3.connect(path)
    con.execute("CREATE TABLE p (name TEXT, age INT)")
    con.executemany("INSERT INTO p VALUES (?, ?)", [("a", 1), ("a", 1), ("b", 2)])
    con.commit(); con.close()
    return str(root)


def test_strict_counts_duplicates_bird_ignores_them(tmp_path):
    root = _make_db(tmp_path)
    gold = "SELECT DISTINCT name FROM p"
    pred = "```sql\nSELECT name FROM p\n```"
    assert _score(root, "bird", "t", gold, pred) == "wrong"
    assert _score(root, "bird", "t", gold, pred, metric="bird") == "correct"


def test_bird_metric_ignores_order_but_not_values(tmp_path):
    root = _make_db(tmp_path)
    gold = "SELECT name FROM p ORDER BY age DESC"
    assert _score(root, "bird", "t", gold, "SELECT name FROM p ORDER BY age", metric="bird") == "correct"
    assert _score(root, "bird", "t", gold, "SELECT age FROM p", metric="bird") == "wrong"
    assert _score(root, "bird", "t", gold, "SELECT nope FROM p", metric="bird") == "error"


def test_bird_dev_source_path(tmp_path):
    root = _make_db(tmp_path, source="bird_dev", db_id="toxicology")
    assert _db_path(root, "bird_dev", "toxicology").endswith(
        "bird/dev/dev_databases/toxicology/toxicology.sqlite")
    assert _score(root, "bird_dev", "toxicology", "SELECT 1", "SELECT 1", metric="bird") == "correct"


# --- scrambled schemas -------------------------------------------------------
from src.analysis.scramble import (abbreviate, make_rename_map, rename_database,
                                   rename_in_text, rename_schema_text, db_columns,
                                   scramble_prompt, drop_evidence)


def test_abbreviate_examples():
    assert abbreviate("Free Meal Count (K-12)") == "fr_ml_cnt_k_12"
    assert abbreviate("CDSCode") == "cds_cd"
    assert abbreviate("LastEditorUserId") == "lst_edtr_usr_id"
    assert abbreviate("id") == "id"
    assert abbreviate("Order") == "ordr"


def test_rename_map_unique_and_not_keywords():
    m = make_rename_map({"t": ["Name", "name_", "Desc", "Description", "count"]})["t"]
    news = [v.lower() for v in m.values()]
    assert len(set(news)) == len(news)
    assert "desc" not in news


def test_rename_database_and_schema_text(tmp_path):
    path = tmp_path / "d.sqlite"
    con = _sqlite3.connect(path)
    con.execute('CREATE TABLE school (school_id INT PRIMARY KEY, "School Name" TEXT)')
    con.execute("CREATE TABLE student (stu_id INT, school_id INT, "
                "FOREIGN KEY (school_id) REFERENCES school (school_id))")
    con.execute("INSERT INTO school VALUES (1, 'A')")
    con.commit(); con.close()
    m = make_rename_map({"school": ["school_id", "School Name"], "student": ["stu_id", "school_id"]})
    rename_database(str(path), m)
    con = _sqlite3.connect(path)
    assert db_columns(con)["school"] == ["schl_id", "schl_nm"]
    assert con.execute("SELECT schl_nm FROM school").fetchall() == [("A",)]
    con.close()
    text = ("CREATE TABLE school (\n    school_id integer, -- example: [1]\n"
            "    `School Name` text,\n    PRIMARY KEY (school_id)\n);\n\n"
            "CREATE TABLE student (\n    stu_id integer,\n    school_id integer,\n"
            "    CONSTRAINT fk_s FOREIGN KEY (school_id) REFERENCES school (school_id)\n);")
    out = rename_schema_text(text, m)
    assert "schl_id integer, -- example: [1]" in out and "schl_nm text" in out
    assert "PRIMARY KEY (schl_id)" in out
    assert "FOREIGN KEY (schl_id) REFERENCES school (schl_id)" in out


def test_rename_in_evidence_leaves_plain_words():
    m = {"t": {"School Name": "schl_nm", "name": "nm", "CDSCode": "cds_cd"}}
    text, n = rename_in_text("the name of the school; `School Name` = 'X'; CDSCode; name = 'Y'", m)
    assert text == "the name of the school; schl_nm = 'X'; cds_cd; nm = 'Y'"
    assert n == 3


def test_drop_evidence():
    p = "Database Schema:\nCREATE TABLE t (\n    a int\n);\nThis schema describes the database's structure\n\nQuestion:\nev line\nWhat?\n\nInstructions:"
    assert drop_evidence(p, "ev line").endswith("Question:\nWhat?\n\nInstructions:")
    out, _ = scramble_prompt(p, "ev line", {"t": {"a": "a"}}, keep_evidence=False)
    assert "ev line" not in out


# --- descriptions ------------------------------------------------------------
from src.analysis.descriptions import load_descriptions, add_descriptions


def test_descriptions_loaded_and_added(tmp_path):
    d = tmp_path / "db" / "database_description"
    d.mkdir(parents=True)
    (d / "Patient.csv").write_bytes(
        "﻿original_column_name,column_name,column_description,data_format,value_description\n"
        "ID,,ID,integer,\nSEX ,,Sex,text,\"F: female;\nM: male\"\n"
        "Adm,,admitted (+) or not (-),text,admitted (+) or not (-)\n".encode("utf-8"))
    desc = load_descriptions(str(tmp_path / "db"))
    assert "id" not in desc["patient"]                       # only repeats its name
    assert desc["patient"]["sex"] == ("", "F: female; M: male")
    assert desc["patient"]["adm"] == ("admitted (+) or not (-)", "")   # duplicate dropped
    text = "CREATE TABLE Patient (\n    ID integer, -- example: [1]\n    SEX text,\n    Adm text\n);"
    out, n = add_descriptions(text, desc)
    assert n == 2
    assert "SEX text, -- values: F: female; M: male" in out
    assert "ID integer, -- example: [1]\n" in out


def test_descriptions_skip_text_already_in_comment():
    text = "CREATE TABLE Lab (\n    DNA text, -- anti-DNA, example: ['41.9']\n    RNP text\n);"
    desc = {"lab": {"dna": ("anti-DNA", "Normal range: N < 8"), "rnp": ("anti-RNP", "")}}
    out, n = add_descriptions(text, desc)
    assert n == 2
    assert "DNA text, -- anti-DNA, example: ['41.9'] | values: Normal range: N < 8" in out
    assert "RNP text -- meaning: anti-RNP" in out


# --- self-consistency voting -------------------------------------------------
from src.evaluation.vote import choose, execute_candidates, summarize as vote_summary


def test_choose_majority_ties_and_all_failed():
    assert choose([0, 1, 1, 0, 1]) == 1        # group 1 has three votes
    assert choose([0, 1, 1, 0]) == 0           # tie: earliest candidate wins
    assert choose([-1, 2, -1]) == 1            # failed queries get no vote
    assert choose([-1, -1]) == 0               # nothing ran: fall back to the first


def test_execute_candidates_groups_by_result_set(tmp_path):
    root = _make_db(tmp_path)
    cands = ["```sql\nSELECT name FROM p\n```",
             "```sql\nSELECT DISTINCT name FROM p ORDER BY name DESC\n```",   # same set
             "```sql\nSELECT age FROM p\n```",
             "```sql\nSELECT nope FROM p\n```"]
    groups, correct = execute_candidates(root, "bird", "t", "SELECT name FROM p", cands)
    assert groups == [0, 0, 1, -1]
    assert correct == [True, False]
    votes = {0: (groups, correct), 1: ([0, 1, 1, -1], [True, False])}
    t = vote_summary(votes, [1, 4])
    assert t[1] == {"maj": 1.0, "pass": 1.0, "first": 1.0}
    assert t[4] == {"maj": 0.5, "pass": 1.0, "first": 1.0}


# --- complexity and attempt budget -------------------------------------------
from src.analysis.complexity import complexity_score, sql_features
from src.training.budget import (attempts_for, estimate_success, fit_prior, p_mixed,
                                 plan_buckets, prior_success)


def test_complexity_counts_structure():
    assert complexity_score("SELECT name FROM p") == 0
    f = sql_features("SELECT a.x FROM a JOIN b ON a.id = b.id WHERE a.y > "
                     "(SELECT AVG(y) FROM a) AND b.z = 1 ORDER BY a.x LIMIT 1")
    assert f["tables"] == 1 and f["subqueries"] == 1 and f["aggregates"] == 1
    assert f["order_limit"] == 1 and f["conditions"] == 1
    assert complexity_score("SELEC nonsense FROM") is None


def test_attempts_follow_success_chance():
    assert p_mixed(0.5, 4) == 1 - 2 * 0.5 ** 4
    assert attempts_for(0.5) == 4            # half right: mixed groups come easily
    assert attempts_for(0.1) == 32           # rarely right: needs many tries to see one
    assert attempts_for(0.95) == 0           # solved: skip
    assert attempts_for(0.01) == 0           # hopeless: skip
    assert attempts_for(0.8) == 8            # easy side is capped
    simple, hard = prior_success(0), prior_success(10)
    assert simple > hard
    assert attempts_for(estimate_success(simple, 8, 8)) == 0   # 8/8 right: skip


def test_fit_prior_and_buckets():
    rates = fit_prior([0, 0, 1, 1, 3, 3], [1, 1, 1, 0, 0, 1], min_count=1)
    assert rates[0] == 1.0 and rates[1] == 0.5 and rates[3] == 0.5
    assert all(a >= b for a, b in zip(rates, rates[1:]))
    plan = plan_buckets([{"score": 0, "right": 8, "tries": 8},
                         {"score": 2, "right": 4, "tries": 8},
                         {"score": 5, "right": 0, "tries": 8}])
    assert plan == {4: [1], 32: [2]}
