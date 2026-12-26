"""The GRPO loop end to end on CPU: a tiny random model, scripted answers and a
real SQLite reward. Skipped when torch, transformers or peft are missing."""
import json
import os
import sqlite3

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from src.execution.runner import db_path  # noqa: E402
from src.training.grpo_loop import (Completion, GRPOLoop, Policy, Sample,  # noqa: E402
                                    dapo_token_loss, group_advantages)
from src.training.reward import RewardPool, score_completion  # noqa: E402

RIGHT = ("```sql\nSELECT name FROM p\n```", [5, 6, 7, 8])
WRONG = ("```sql\nSELECT age FROM p\n```", [9, 10, 11])
BROKEN = ("```sql\nSELECT nope FROM p\n```", [12, 13])


class ScriptedGenerator:
    """Answers alternate right, wrong, broken, right, ..."""

    def generate(self, prompts, ns, temperature, max_tokens, adapter=None):
        pick = [RIGHT, WRONG, BROKEN]
        return [([1, 2, 3, 4], [Completion(pick[i % 3][0], list(pick[i % 3][1]), False)
                                for i in range(n)]) for n in ns]


def _db(root):
    path = db_path(str(root), "bird", "t")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE p (name TEXT, age INT)")
    con.executemany("INSERT INTO p VALUES (?, ?)", [("a", 1), ("b", 2)])
    con.commit()
    con.close()
    return str(root)


def _tiny_model(path):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    Qwen2ForCausalLM(cfg).save_pretrained(path)
    return str(path)


CFG = {"lora_r": 4, "lora_alpha": 8, "lr": 5e-3, "warmup_steps": 0, "eps_low": 0.2,
       "eps_high": 0.28, "gradient_checkpointing": False, "questions_per_round": 2,
       "temperature": 1.0, "max_completion_length": 16, "max_tokens_per_micro_batch": 64,
       "updates_per_round": 2, "max_rounds": 6, "eval_every": 3, "patience": 99,
       "save_every": 3, "time_budget_hours": 1, "seed": 0}


def test_advantages_and_loss():
    assert group_advantages([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
    a = group_advantages([1.0, 0.1, 0.0, 1.0])
    assert a[0] > 0 > a[1] > a[2] and abs(sum(a)) < 1e-6
    lp = torch.tensor([-1.0, -2.0], requires_grad=True)
    # ratio 2 with a positive advantage is clipped at 1 + eps_high: no gradient
    loss = dapo_token_loss(lp, lp.detach() - 0.693, 1.0)
    loss.backward()
    assert torch.allclose(lp.grad, torch.zeros(2))


def test_policy_trains_with_checkpointing(tmp_path):
    policy = Policy(_tiny_model(tmp_path / "m"), dict(CFG, gradient_checkpointing=True), device="cpu")
    assert policy.model.training
    layers = [m for m in policy.model.modules() if getattr(m, "gradient_checkpointing", False)]
    assert layers, "no layer has gradient checkpointing on"
    s = Sample(0, [1, 2, 3, 4], [5, 6, 7], 0.0, 1.0)
    policy.old_logprobs([s], 64)
    policy.update([s], 64)                # runs through the checkpointed path


def test_reward_follows_bird_rules(tmp_path):
    root = _db(tmp_path)
    s = lambda text: score_completion(root, "bird", "t", "SELECT name FROM p", text)
    assert s(RIGHT[0]) == 1.0
    assert s("```sql\nSELECT DISTINCT name FROM p ORDER BY name DESC\n```") == 1.0   # sets
    assert s(WRONG[0]) == 0.1
    assert s(BROKEN[0]) == 0.0
    assert s("no sql at all") == 0.0
    assert score_completion(root, "bird", "t", "SELECT broken FROM", RIGHT[0]) is None


def test_training_moves_toward_the_right_answer(tmp_path):
    root = _db(tmp_path / "data")
    model = _tiny_model(tmp_path / "model")
    rows = [{"input_seq": f"question {i}", "source": "bird", "db_id": "t",
             "gold_sql": "SELECT name FROM p", "score": 2.0} for i in range(3)]
    policy = Policy(model, dict(CFG), device="cpu")

    def logp(ids):
        s = Sample(0, [1, 2, 3, 4], list(ids), 0.0)
        with torch.no_grad():
            return policy.logprobs([s])[0].sum().item()

    before = (logp(RIGHT[1]), logp(WRONG[1]), logp(BROKEN[1]))
    rewards = RewardPool(root, timeout=5, workers=2)
    out = str(tmp_path / "out")
    os.makedirs(out)
    loop = GRPOLoop(dict(CFG), rows, rows[:1], ScriptedGenerator(), policy, rewards, out)
    loop.run()
    after = (logp(RIGHT[1]), logp(WRONG[1]), logp(BROKEN[1]))
    assert after[0] > before[0]          # right answer more likely
    assert after[2] < before[2]          # broken answer less likely

    logs = [json.loads(line) for line in open(os.path.join(out, "rounds.jsonl"))]
    assert len(logs) == 6 and all(lg["mixed_groups"] > 0 for lg in logs)
    assert os.path.exists(os.path.join(out, "state", "state.json"))
    assert os.path.exists(os.path.join(out, "adapter_last", "adapter_config.json"))

    # resume: a new loop picks up round, statistics and optimizer steps
    cfg2 = dict(CFG, max_rounds=7, resume_adapter=os.path.join(out, "state"))
    policy2 = Policy(model, cfg2, device="cpu")
    loop2 = GRPOLoop(cfg2, rows, [], ScriptedGenerator(), policy2, rewards, out)
    assert loop2.st.round == 6 and policy2.steps == policy.steps
    loop2.run()
    assert loop2.st.round == 7
    rewards.close()


def test_reward_pool_cuts_off_stuck_queries(tmp_path):
    root = _db(tmp_path)
    slow = ("```sql\nWITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
            "SELECT count(*) FROM c\n```")
    row = {"source": "bird", "db_id": "t", "gold_sql": "SELECT name FROM p"}
    bad = {"source": "bird", "db_id": "t", "gold_sql": "SELECT nope FROM p"}
    pool = RewardPool(root, timeout=1, workers=2)
    scores = pool.score([(row, RIGHT[0]), (row, WRONG[0]), (row, slow), (row, "no sql"),
                         (bad, RIGHT[0])])
    assert scores == [1.0, 0.1, 0.0, 0.0, None]
    assert len(pool.gold) == 2                # one gold run per question
    assert pool.score([(row, RIGHT[0])]) == [1.0]
    pool.close()


def test_result_digest_is_a_set_comparison():
    from src.training.reward import result_digest
    assert result_digest([(1, "a"), (2, "b"), (1, "a")]) == result_digest([(2, "b"), (1, "a")])
    assert result_digest([(1,)]) != result_digest([("1",)])


def test_reward_pool_deadline_replaces_stuck_workers(tmp_path):
    import time as _t
    pool = RewardPool(str(tmp_path), timeout=1, workers=2)
    t = _t.time()
    assert pool._run(_t.sleep, [30, 0], 1.0, "late") == ["late", None]
    assert _t.time() - t < 10 and pool.killed == 1
    assert pool._run(abs, [-3], 5, None) == [3]          # new workers run
    pool.close()
