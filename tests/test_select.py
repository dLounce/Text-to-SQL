"""Answer picking (src/evaluation/select.py, scripts/select_answers.py) on a
tiny SQLite database, with a stand-in for the model."""
import json
import os
import sqlite3
import sys
import types

from src.evaluation.select import (apply_rules, group_candidates, judge, preview, ranked,
                                   selection_prompt)
from src.execution.runner import db_path

GOLD = "SELECT name FROM p WHERE age > 1"


def _db(root):
    path = db_path(str(root), "bird_dev", "t")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE p (name TEXT, age INT)")
    con.executemany("INSERT INTO p VALUES (?, ?)", [("a", 1), ("b", 2), ("c", 3)])
    con.commit()
    con.close()
    return str(root)


def q(sql):
    return f"reasoning...\n```sql\n{sql}\n```"


WRONG = q("SELECT name FROM p")                       # 3 rows
RIGHT = q("SELECT name FROM p WHERE age >= 2")        # = gold
RIGHT2 = q("SELECT DISTINCT name FROM p WHERE age > 1 ORDER BY name DESC")
BROKEN = q("SELECT nope FROM p")


def test_grouping_ranking_and_prompt(tmp_path):
    root = _db(tmp_path)
    p = {"source": "bird_dev", "db_id": "t", "gold_sql": GOLD,
         "candidates": [WRONG, RIGHT, WRONG, BROKEN, RIGHT2, WRONG]}
    groups, correct, previews = group_candidates(root, p)
    assert groups == [0, 1, 0, -1, 1, 0] and correct == [False, True]
    assert previews[0].startswith("Returns 3 rows")
    assert ranked(groups) == [(0, 3, 0), (1, 2, 1)]
    assert preview([]) == "Returns no rows."
    prompt = selection_prompt("schema\n\nQuestion:\nwho?\n\nInstructions:\n- be exact\n",
                              ["SELECT 1", "SELECT 2"], ["Returns 1 row: (1)", "Returns 1 row: (2)"])
    assert prompt.index("Candidate 2:") < prompt.index("Instructions:") < prompt.index("may be wrong")
    assert prompt.endswith("- be exact\n")


def test_judge_and_rules(tmp_path):
    root = _db(tmp_path)
    p = {"source": "bird_dev", "db_id": "t", "gold_sql": GOLD}
    shown_sqls = ["SELECT name FROM p", "SELECT name FROM p WHERE age >= 2"]
    assert judge(root, p, shown_sqls, RIGHT2) == (1, True, True)
    assert judge(root, p, shown_sqls, q("SELECT 'x'")) == (-1, True, False)
    assert judge(root, p, shown_sqls, BROKEN) == (-1, False, False)

    groups, correct = [0, 1, 0, 0, 1], [False, True]
    shown = ranked(groups)
    r = apply_rules(groups, correct, shown, (1, True, True))
    assert r["majority"] == (False, ("cand", 0))
    assert r["pick"] == (True, ("cand", 1))
    assert r["pick_if_top<=3"] == (True, ("cand", 1)) and r["pick_if_top<=4"][0]
    r = apply_rules([0, 1, 0, 0, 0, 1], correct, ranked([0, 1, 0, 0, 0, 1]), (1, True, True))
    assert r["pick_if_top<=3"] == (False, ("cand", 0))          # clear majority kept
    r = apply_rules(groups, correct, shown, (-1, True, True))
    assert r["pick"][0] is False and r["pick_or_new"] == (True, ("new",))


def test_script_end_to_end(tmp_path, monkeypatch):
    root = _db(tmp_path / "data")
    prompt = "schema\n\nQuestion:\nwho is older than 1?\n\nInstructions:\n- x\n"
    rows = [{"input_seq": prompt, "source": "bird_dev", "db_id": "t", "gold_sql": GOLD,
             "group": g} for g in ("choose", "choose", "report", "report")]
    cands = [[WRONG, RIGHT, WRONG, WRONG, RIGHT],          # majority wrong, model picks right
             [RIGHT, RIGHT, RIGHT, WRONG],                 # majority right
             [WRONG, WRONG, RIGHT, WRONG],                 # majority wrong, model picks right
             [RIGHT, RIGHT, RIGHT, RIGHT]]                 # unanimous: not sent
    preds = [{"idx": i, "source": "bird_dev", "db_id": "t", "gold_sql": GOLD, "pred_raw": c[0],
              "candidates": c} for i, c in enumerate(cands)]
    for name, obj in (("preds.json", preds), ("test.json", rows),
                      ("groups.json", [dict(r, source=r["group"]) for r in rows])):
        json.dump(obj, open(tmp_path / name, "w"))

    sent = []

    def fake_generate(model, prompts, out, **kw):
        sent.extend(prompts)
        return [{"pred_raw": RIGHT2} for _ in prompts]

    monkeypatch.setitem(sys.modules, "src.evaluation.generate",
                        types.SimpleNamespace(generate_predictions=fake_generate))
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "select_answers", os.path.join(os.path.dirname(__file__), "..", "scripts", "select_answers.py"))
    sa = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "select_answers", sa)     # so worker processes find it
    monkeypatch.syspath_prepend(os.path.join(os.path.dirname(__file__), "..", "scripts"))
    spec.loader.exec_module(sa)
    monkeypatch.setattr(sys, "argv", [
        "x", "--preds", str(tmp_path / "preds.json"), "--test-file", str(tmp_path / "test.json"),
        "--data-root", root, "--model", "m", "--groups-file", str(tmp_path / "groups.json"),
        "--choose-on", "choose", "--out", str(tmp_path / "out.json"),
        "--details", str(tmp_path / "details.json")])
    sa.main()
    assert len(sent) == 3 and "Candidate 1:" in sent[0]["input_seq"]
    d = json.load(open(tmp_path / "details.json"))
    assert d["table"]["majority"]["overall"] == 0.5 and d["table"]["pick"]["overall"] == 1.0
    out = json.load(open(tmp_path / "out.json"))
    assert d["best"] != "majority" and all(o["rule"] == d["best"] for o in out)
