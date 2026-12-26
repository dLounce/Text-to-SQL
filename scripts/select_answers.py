"""Answer picking: the model chooses among its own sampled queries.

Input: a run_baseline.py predictions file with --n > 1 (candidates). For each
question whose samples return different results, the model sees the most
common different queries with a preview of their results and writes the
final query (src/evaluation/select.py). Every rule in apply_rules is scored,
overall and per group of --groups-file (a copy of the test file whose
"source" field names the group). The rule with the best accuracy on the
--choose-on group is written to --out, so the other groups give a fair
estimate of it.
"""
import argparse
import json
import os
import sys
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluation.select import (apply_rules, group_candidates, judge, ranked,  # noqa: E402
                                   rule_names, selection_prompt)
from src.execution.scoring import extract_sql  # noqa: E402


def _group(args):
    i, root, p, timeout = args
    return i, group_candidates(root, p, timeout)


def _judge(args):
    i, root, p, sqls, text, timeout = args
    return i, judge(root, p, sqls, text, timeout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True, help="run_baseline.py output with candidates")
    ap.add_argument("--test-file", required=True, help="the test file the predictions came from")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", help="LoRA adapter to judge with (normally the one that sampled)")
    ap.add_argument("--groups-file", help="test file whose 'source' names each question's group")
    ap.add_argument("--choose-on", help="group used to choose the rule written to --out")
    ap.add_argument("--max-groups", type=int, default=4, help="most candidates shown to the model")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--out", required=True, help="predictions file with the chosen answers")
    ap.add_argument("--details", help="optional JSON file with every question's verdict")
    args = ap.parse_args()

    preds = json.load(open(args.preds))
    rows = json.load(open(args.test_file))
    assert len(rows) == len(preds), "predictions and test file differ in length"
    workers = os.cpu_count()
    with get_context("spawn").Pool(workers) as pool:
        info = dict(pool.imap_unordered(
            _group, [(i, args.data_root, p, args.timeout) for i, p in enumerate(preds)], chunksize=4))

    # questions whose samples disagree: show the model the top groups
    shown, prompts = {}, []
    for i, p in enumerate(preds):
        groups, _, previews = info[i]
        top = ranked(groups, args.max_groups)
        if len(top) >= 2:
            shown[i] = top
            sqls = [extract_sql(p["candidates"][first]) for _, _, first in top]
            prompts.append({"input_seq": selection_prompt(rows[p["idx"]]["input_seq"], sqls,
                                                          [previews[g] for g, _, _ in top]),
                            "source": p["source"], "db_id": p["db_id"], "gold_sql": p["gold_sql"],
                            "q": i})
    print(f"{len(preds)} questions, {len(shown)} with disagreeing samples sent to the model", flush=True)

    from src.evaluation.generate import generate_predictions
    tmp = args.out + ".selector.json"
    outs = generate_predictions(args.model, prompts, tmp, max_tokens=args.max_tokens,
                                chat_template=True, lora=args.lora)
    texts = {prompts[k]["q"]: o["pred_raw"] for k, o in enumerate(outs)}

    with get_context("spawn").Pool(workers) as pool:
        tasks = [(i, args.data_root, preds[i],
                  [extract_sql(preds[i]["candidates"][f]) for _, _, f in shown[i]], texts[i],
                  args.timeout) for i in shown]
        verdicts = dict(pool.imap_unordered(_judge, tasks, chunksize=2))

    labels = (["all"] * len(preds) if not args.groups_file
              else [r.get("source", "all") for r in json.load(open(args.groups_file))])
    assert len(labels) == len(preds)
    names = rule_names()
    per_q = [apply_rules(info[i][0], info[i][1], shown.get(i, []), verdicts.get(i))
             for i in range(len(preds))]
    groups_order = ["overall"] + sorted(set(labels))
    table = {}
    for name in names:
        row = {}
        for gname in groups_order:
            idx = [i for i in range(len(preds)) if gname == "overall" or labels[i] == gname]
            row[gname] = sum(per_q[i][name][0] for i in idx) / len(idx)
        table[name] = row

    ceiling = {gname: sum(any(g >= 0 and info[i][1][g] for g in info[i][0])
                          for i in range(len(preds)) if gname == "overall" or labels[i] == gname)
               / sum(1 for i in range(len(preds)) if gname == "overall" or labels[i] == gname)
               for gname in groups_order}
    match = [v[0] for v in verdicts.values()]
    print(f"model's query: matches shown candidate {sum(m >= 0 for m in match)}, "
          f"new result {sum(m < 0 and v[1] for m, v in zip(match, verdicts.values()))}, "
          f"fails {sum(not v[1] for v in verdicts.values())}")
    width = max(map(len, names)) + 2
    print("rule".ljust(width) + "".join(g[:22].rjust(24) for g in groups_order))
    for name in names:
        print(name.ljust(width) + "".join(f"{table[name][g] * 100:23.2f}%" for g in groups_order))
    print("any sample right".ljust(width) + "".join(f"{ceiling[g] * 100:23.2f}%" for g in groups_order))

    best = "majority"
    if args.choose_on:
        best = max(names, key=lambda n: (table[n][args.choose_on], n == "majority"))
    print(f"\nrule written to {args.out}: {best}" + (f" (best on {args.choose_on})" if args.choose_on else ""))
    chosen = []
    for i, p in enumerate(preds):
        src = per_q[i][best][1]
        text = p["candidates"][src[1]] if src[0] == "cand" else texts[i]
        chosen.append({k: v for k, v in p.items() if k != "candidates"} | {"pred_raw": text, "rule": best})
    json.dump(chosen, open(args.out, "w"))
    if args.details:
        json.dump({"table": table, "ceiling": ceiling, "best": best,
                   "verdicts": {str(i): v for i, v in verdicts.items()},
                   "shown": {str(i): v for i, v in shown.items()}}, open(args.details, "w"))


if __name__ == "__main__":
    main()
