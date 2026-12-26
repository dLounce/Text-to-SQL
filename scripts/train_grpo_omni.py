"""Train OmniSQL-7B with GRPO and DAPO's settings (src/training/grpo_loop.py).

To continue after a stop (e.g. Kaggle's time limit), pass --resume-from with
the earlier run's output folder; its state/ folder is copied in and training
continues from the last save.
"""
import argparse
import json
import os
import shutil

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import yaml  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/grpo_omni.yaml")
    ap.add_argument("--model", required=True, help="OmniSQL-7B folder")
    for k in ("pool_file", "dev_file", "data_root", "output_dir"):
        ap.add_argument("--" + k.replace("_", "-"))
    ap.add_argument("--resume-from", help="output folder of an earlier run")
    ap.add_argument("--max-rounds", type=int)
    ap.add_argument("--time-budget-hours", type=float)
    ap.add_argument("--eval-every", type=int)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    for k in ("pool_file", "dev_file", "data_root", "output_dir", "max_rounds",
              "time_budget_hours", "eval_every"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    out = cfg["output_dir"]
    os.makedirs(out, exist_ok=True)
    state = os.path.join(out, "state")
    if args.resume_from and not os.path.exists(state):
        shutil.copytree(os.path.join(args.resume_from, "state"), state)
        for f in ("rounds.jsonl",):
            if os.path.exists(os.path.join(args.resume_from, f)):
                shutil.copy(os.path.join(args.resume_from, f), out)
        if os.path.exists(os.path.join(args.resume_from, "adapter_best")):
            shutil.copytree(os.path.join(args.resume_from, "adapter_best"),
                            os.path.join(out, "adapter_best"))
    if os.path.exists(os.path.join(state, "state.json")):
        cfg["resume_adapter"] = state

    from transformers import AutoTokenizer
    from src.training.generators import VllmGenerator, chat
    from src.training.grpo_loop import GRPOLoop, Policy
    from src.training.reward import RewardPool, warm_cache

    tok = AutoTokenizer.from_pretrained(args.model)
    rows = json.load(open(cfg["pool_file"]))
    n = len(rows)
    rows = [r for r in rows if len(tok(chat(tok, r["input_seq"])).input_ids) <= cfg["max_prompt_tokens"]]
    dev = json.load(open(cfg["dev_file"])) if cfg.get("dev_file") else []
    print(f"{len(rows)} training questions ({n - len(rows)} prompts too long), {len(dev)} dev", flush=True)

    root = cfg["data_root"]
    n_files, n_bytes, sec = warm_cache([f"{root}/bird/train", f"{root}/bird/dev"])
    print(f"read {n_files} databases ({n_bytes / 1e9:.1f} GB) into memory in {sec:.0f} s", flush=True)

    generator = VllmGenerator(args.model, cfg)          # first, so vLLM gets its share
    policy = Policy(args.model, cfg)
    rewards = RewardPool(cfg["data_root"], cfg["reward_timeout"])
    json.dump(cfg, open(os.path.join(out, "config_used.json"), "w"), indent=2)
    try:
        GRPOLoop(cfg, rows, dev, generator, policy, rewards, out).run()
    finally:
        rewards.close()


if __name__ == "__main__":
    main()
