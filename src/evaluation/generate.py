import json

from vllm import LLM, SamplingParams


def generate_predictions(model_path, rows, out_path, max_tokens=16000,
                         temperature=0.0, max_model_len=32768, chat_template=False,
                         n=1, seed=None, lora=None):
    """chat_template=True wraps each prompt as one user turn with the
    tokenizer's chat template, as OmniSQL and other instruct models expect.
    Models trained on raw prompts (this repo's SFT) need False.

    n > 1 samples n outputs per question (use temperature > 0) and stores
    them all under "candidates" for scripts/vote.py; pred_raw is the first.

    lora: a LoRA adapter folder (e.g. from GRPO) to generate with."""
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=max_model_len,
              gpu_memory_utilization=0.92,
              **({"enable_lora": True, "max_lora_rank": 64} if lora else {}))
    lora_request = None
    if lora:
        from vllm.lora.request import LoRARequest
        lora_request = LoRARequest("adapter", 1, lora)
    params = SamplingParams(temperature=temperature, max_tokens=max_tokens, n=n, seed=seed)
    prompts = [r["input_seq"] for r in rows]
    if chat_template:
        tok = llm.get_tokenizer()
        prompts = [tok.apply_chat_template([{"role": "user", "content": p}],
                                           add_generation_prompt=True, tokenize=False)
                   for p in prompts]
    outputs = llm.generate(prompts, params, lora_request=lora_request)

    preds = [
        {
            "idx": i,
            "source": rows[i]["source"],
            "db_id": rows[i]["db_id"],
            "gold_sql": rows[i]["gold_sql"],
            "pred_raw": out.outputs[0].text,
            **({"candidates": [o.text for o in out.outputs]} if n > 1 else {}),
            **({"gold_source": rows[i]["gold_source"]} if "gold_source" in rows[i] else {}),
        }
        for i, out in enumerate(outputs)
    ]
    with open(out_path, "w") as f:
        json.dump(preds, f)
    return preds