"""GRPO with DAPO's settings, on one GPU: vLLM generates, PyTorch trains a LoRA.

Each round:
  1. take the next questions and give each an attempt count from its
     estimated success rate (src/training/budget.py); solved and hopeless
     questions are retired;
  2. vLLM writes that many answers per question with the current adapter;
  3. every answer is run on its database and rewarded (src/training/reward.py);
  4. within each question's group, advantage = (reward - mean) / std; groups
     where all answers got the same reward teach nothing and are skipped;
  5. the LoRA adapter is updated with DAPO's loss: every answer token counts
     the same, the ratio to the generating policy is clipped to
     [1 - eps_low, 1 + eps_high] with eps_high > eps_low ("clip-higher"),
     and there is no KL penalty;
  6. the new adapter is saved for vLLM to use next round.

Answers cut off at max_tokens are left out of both the group statistics and
the loss (DAPO's overlong filtering): they were stopped, not wrong.
"""
import json
import os
import random
import shutil
import time
from dataclasses import dataclass, field

from src.training.budget import attempts_for, estimate_success, prior_success

TRAIN_CHOICES = (8, 16, 32)


@dataclass
class Completion:
    text: str
    token_ids: list
    truncated: bool


@dataclass
class Sample:
    question: int
    prompt_ids: list
    completion_ids: list
    reward: float
    adv: float = 0.0
    old_logp: object = None


def group_advantages(rewards, eps=1e-4):
    """(reward - group mean) / group std; all zeros if the group is uniform."""
    n = len(rewards)
    if n < 2:
        return [0.0] * n
    mean = sum(rewards) / n
    std = (sum((r - mean) ** 2 for r in rewards) / n) ** 0.5
    if std < 1e-8:
        return [0.0] * n
    return [(r - mean) / (std + eps) for r in rewards]


def dapo_token_loss(logp, old_logp, adv, eps_low=0.2, eps_high=0.28):
    """Summed clipped policy-gradient loss over one answer's tokens.
    Divide by the token count of the whole update batch (token-level mean)."""
    import torch
    ratio = torch.exp(logp - old_logp)
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    return -torch.minimum(ratio * adv, clipped * adv).sum()


def micro_batches(samples, max_tokens):
    """Split samples into lists whose total length stays under max_tokens."""
    batch, size = [], 0
    for s in sorted(samples, key=lambda s: len(s.prompt_ids) + len(s.completion_ids)):
        n = len(s.prompt_ids) + len(s.completion_ids)
        if batch and size + n > max_tokens:
            yield batch
            batch, size = [], 0
        batch.append(s)
        size += n
    if batch:
        yield batch


def _skip_torchao():
    """Kaggle's torchao is too old for peft's LoRA dispatch; LoRA here does not need it."""
    for mod in ("peft.import_utils", "peft.tuners.lora.torchao"):
        try:
            m = __import__(mod, fromlist=["x"])
            m.is_torchao_available = lambda *a, **k: False
        except Exception:
            pass


class Policy:
    """The trainable model: base weights frozen, a LoRA adapter on top."""

    def __init__(self, model_path, cfg, device="cuda"):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM
        _skip_torchao()

        self.torch, self.device, self.cfg = torch, device, cfg
        dtype = torch.bfloat16 if device != "cpu" else torch.float32
        base = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)
        if cfg.get("resume_adapter"):
            self.model = PeftModel.from_pretrained(base, cfg["resume_adapter"], is_trainable=True)
        else:
            lora = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0,
                              target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                              "gate_proj", "up_proj", "down_proj"],
                              task_type="CAUSAL_LM")
            self.model = get_peft_model(base, lora)
        if cfg.get("gradient_checkpointing", True):
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.enable_input_require_grads()
        # Models load in eval mode, and transformers only checkpoints in train
        # mode: without this every layer's activations are kept. LoRA dropout
        # and Qwen2's attention dropout are 0, so train mode changes nothing else.
        self.model.train()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=cfg["lr"], betas=(0.9, 0.99),
                                     weight_decay=0.0)
        self.steps = 0

    def _lr(self):
        warm = self.cfg.get("warmup_steps", 0)
        return self.cfg["lr"] * min(1.0, (self.steps + 1) / warm) if warm else self.cfg["lr"]

    def logprobs(self, batch):
        """Log-probability of every answer token, one 1-D tensor per sample.
        Sequences are left-padded so all answers end at the same position."""
        torch = self.torch
        lens = [len(s.prompt_ids) + len(s.completion_ids) for s in batch]
        width, keep = max(lens), max(len(s.completion_ids) for s in batch) + 1
        ids = torch.zeros(len(batch), width, dtype=torch.long)
        mask = torch.zeros(len(batch), width, dtype=torch.long)
        for i, s in enumerate(batch):
            seq = s.prompt_ids + s.completion_ids
            ids[i, width - len(seq):] = torch.tensor(seq)
            mask[i, width - len(seq):] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        logits = self.model(input_ids=ids, attention_mask=mask, position_ids=pos,
                            logits_to_keep=keep).logits
        out = []
        for i, s in enumerate(batch):
            c = len(s.completion_ids)
            lg = logits[i, keep - 1 - c: keep - 1].float()
            tgt = ids[i, width - c:]
            out.append(lg.gather(-1, tgt[:, None])[:, 0] - torch.logsumexp(lg, -1))
        return out

    def old_logprobs(self, samples, max_tokens):
        with self.torch.no_grad():
            for batch in micro_batches(samples, max_tokens):
                for s, lp in zip(batch, self.logprobs(batch)):
                    s.old_logp = lp.detach()

    def update(self, samples, max_tokens):
        """One optimizer step on these samples. Returns the mean loss per token."""
        torch = self.torch
        total = sum(len(s.completion_ids) for s in samples)
        self.opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for batch in micro_batches(samples, max_tokens):
            lps = self.logprobs(batch)
            loss = sum(dapo_token_loss(lp, s.old_logp, s.adv, self.cfg["eps_low"],
                                       self.cfg["eps_high"]) for lp, s in zip(lps, batch)) / total
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(self.params, self.cfg.get("max_grad_norm", 1.0))
        for g in self.opt.param_groups:
            g["lr"] = self._lr()
        self.opt.step()
        self.steps += 1
        return loss_sum

    def save(self, path, optimizer=False):
        self.model.save_pretrained(path)
        if optimizer:
            self.torch.save({"opt": self.opt.state_dict(), "steps": self.steps},
                            os.path.join(path, "optimizer.pt"))

    def load_optimizer(self, path):
        f = os.path.join(path, "optimizer.pt")
        if os.path.exists(f):
            st = self.torch.load(f, map_location=self.device)
            self.opt.load_state_dict(st["opt"])
            self.steps = st["steps"]


@dataclass
class LoopState:
    round: int = 0
    order: list = field(default_factory=list)
    pos: int = 0
    right: dict = field(default_factory=dict)
    tries: dict = field(default_factory=dict)
    retired: list = field(default_factory=list)
    best: float = -1.0
    flat: int = 0
    history: list = field(default_factory=list)
    elapsed: float = 0.0


class GRPOLoop:
    def __init__(self, cfg, rows, dev_rows, generator, policy, rewards, out_dir):
        self.cfg, self.rows, self.dev_rows = cfg, rows, dev_rows
        self.gen, self.policy, self.rewards, self.out = generator, policy, rewards, out_dir
        self.state_dir = os.path.join(out_dir, "state")
        self.adapter = None              # path vLLM generates with; None = base model
        self.rng = random.Random(cfg.get("seed", 0))
        self.st = LoopState()
        if os.path.exists(os.path.join(self.state_dir, "state.json")):
            self.st = LoopState(**json.load(open(os.path.join(self.state_dir, "state.json"))))
            self.st.right = {int(k): v for k, v in self.st.right.items()}
            self.st.tries = {int(k): v for k, v in self.st.tries.items()}
            self.policy.load_optimizer(self.state_dir)
            self.adapter = self._publish()
            print(f"resumed at round {self.st.round}, {self.policy.steps} updates", flush=True)

    # ---- question choice ------------------------------------------------
    def attempts(self, q):
        p = estimate_success(prior_success(self.rows[q].get("score")),
                             self.st.right.get(q, 0), self.st.tries.get(q, 0))
        return attempts_for(p, choices=self.cfg.get("attempt_choices", TRAIN_CHOICES))

    def next_questions(self, k):
        retired, picked = set(self.st.retired), []
        for _ in range(2):               # at most one reshuffle per call
            if self.st.pos >= len(self.st.order):
                self.st.order = [q for q in range(len(self.rows)) if q not in retired]
                self.rng.shuffle(self.st.order)
                self.st.pos = 0
            while self.st.pos < len(self.st.order) and len(picked) < k:
                q = self.st.order[self.st.pos]
                self.st.pos += 1
                n = self.attempts(q)
                if n:
                    picked.append((q, n))
                else:
                    self.st.retired.append(q)
                    retired.add(q)
            if len(picked) == k:
                break
        return picked

    # ---- one round --------------------------------------------------------
    def round(self):
        cfg, t0 = self.cfg, time.time()
        picked = self.next_questions(cfg["questions_per_round"])
        if not picked:
            return None
        groups = self.gen.generate([self.rows[q]["input_seq"] for q, _ in picked],
                                   [n for _, n in picked], cfg["temperature"],
                                   cfg["max_completion_length"], self.adapter)
        t_gen = time.time() - t0

        items = [(self.rows[q], c.text) for (q, _), (_, comps) in zip(picked, groups)
                 for c in comps]
        scores = iter(self.rewards.score(items))
        samples, n_mixed, n_trunc, rsum, rcount = [], 0, 0, 0.0, 0
        for (q, _), (prompt_ids, comps) in zip(picked, groups):
            got = [(c, next(scores)) for c in comps]
            if any(r is None for _, r in got):       # gold query failed: drop the question
                self.st.retired.append(q)
                continue
            kept = [(c, r) for c, r in got if not c.truncated]
            n_trunc += len(got) - len(kept)
            right = sum(r == 1.0 for _, r in kept)
            self.st.right[q] = self.st.right.get(q, 0) + right
            self.st.tries[q] = self.st.tries.get(q, 0) + len(kept)
            rsum += sum(r for _, r in kept)
            rcount += len(kept)
            advs = group_advantages([r for _, r in kept])
            if any(advs):
                n_mixed += 1
                samples += [Sample(q, prompt_ids, c.token_ids, r, a)
                            for (c, r), a in zip(kept, advs) if a != 0.0 and c.token_ids]
        t_rew = time.time() - t0 - t_gen

        loss = 0.0
        if samples:
            mt = cfg["max_tokens_per_micro_batch"]
            self.policy.old_logprobs(samples, mt)
            self.rng.shuffle(samples)
            parts = max(1, min(cfg.get("updates_per_round", 2), len(samples)))
            for i in range(parts):
                loss += self.policy.update(samples[i::parts], mt)
            self.adapter = self._publish()
        self.st.round += 1
        log = {"round": self.st.round, "updates": self.policy.steps,
               "questions": len(picked), "answers": len(items), "mixed_groups": n_mixed,
               "trained_answers": len(samples), "truncated": n_trunc,
               "mean_reward": round(rsum / max(rcount, 1), 3), "loss": round(loss, 5),
               "retired": len(self.st.retired),
               "reward_cutoffs": getattr(self.rewards, "killed", 0), "sec_generate": round(t_gen),
               "sec_reward": round(t_rew), "sec_total": round(time.time() - t0)}
        if self.policy.device != "cpu":
            torch = self.policy.torch
            log["train_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
            log["gpu_free_gb"] = round(torch.cuda.mem_get_info()[0] / 2**30, 1)
            torch.cuda.reset_peak_memory_stats()
        with open(os.path.join(self.out, "rounds.jsonl"), "a") as f:
            f.write(json.dumps(log) + "\n")
        return log

    def _publish(self):
        """Save the adapter where vLLM reads it; keep only the newest copy."""
        path = os.path.join(self.out, "adapters", f"r{self.st.round:05d}")
        self.policy.save(path)
        for old in sorted(os.listdir(os.path.dirname(path)))[:-2]:
            shutil.rmtree(os.path.join(os.path.dirname(path), old), ignore_errors=True)
        return path

    # ---- dev check, saving, main loop --------------------------------------
    def evaluate(self):
        groups = self.gen.generate([r["input_seq"] for r in self.dev_rows], [1] * len(self.dev_rows),
                                   0.0, self.cfg["max_completion_length"], self.adapter)
        scores = self.rewards.score([(r, comps[0].text) for r, (_, comps) in zip(self.dev_rows, groups)])
        return sum(s == 1.0 for s in scores) / len(scores)

    def save_state(self):
        os.makedirs(self.state_dir, exist_ok=True)
        self.policy.save(self.state_dir, optimizer=True)
        json.dump(self.st.__dict__, open(os.path.join(self.state_dir, "state.json"), "w"))

    def run(self):
        cfg = self.cfg
        run_start = seg_start = time.time()
        budget = cfg.get("time_budget_hours", 11.0) * 3600
        if self.st.round == 0 and self.dev_rows:
            acc = self.evaluate()
            self.st.history.append({"round": 0, "acc": acc})
            self.st.best = acc
            print(f"[dev] before training: {acc:.3f}", flush=True)
        while self.st.round < cfg["max_rounds"]:
            if time.time() - run_start > budget:
                print("time budget reached", flush=True)
                break
            log = self.round()
            if log is None:
                print("no questions left to train on", flush=True)
                break
            print(json.dumps(log), flush=True)
            if self.dev_rows and self.st.round % cfg["eval_every"] == 0:
                acc = self.evaluate()
                self.st.history.append({"round": self.st.round, "acc": acc})
                if acc > self.st.best:
                    self.st.best, self.st.flat = acc, 0
                    self.policy.save(os.path.join(self.out, "adapter_best"))
                else:
                    self.st.flat += 1
                print(f"[dev] round {self.st.round}: {acc:.3f} (best {self.st.best:.3f}, "
                      f"no gain {self.st.flat}x)", flush=True)
                if self.st.flat >= cfg["patience"]:
                    print("stopping early: dev score stopped improving", flush=True)
                    break
            if self.st.round % cfg["save_every"] == 0:
                self.st.elapsed += time.time() - seg_start
                seg_start = time.time()
                self.save_state()
        self.st.elapsed += time.time() - seg_start
        self.save_state()
        self.policy.save(os.path.join(self.out, "adapter_last"))
