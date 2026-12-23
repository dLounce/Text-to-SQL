"""Answer generators for the GRPO loop.

generate(prompts, ns, temperature, max_tokens, adapter) returns, for each
prompt, (prompt_token_ids, [Completion, ...]) with ns[i] completions. Prompts
are raw OmniSQL prompts; the generator wraps them in the chat template.
"""
from src.training.grpo_loop import Completion


def chat(tokenizer, prompt):
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                         add_generation_prompt=True, tokenize=False)


class VllmGenerator:
    """vLLM with LoRA: each new adapter directory is loaded under a new id."""

    def __init__(self, model_path, cfg):
        from vllm import LLM
        self.llm = LLM(model=model_path, dtype="bfloat16", enable_lora=True,
                       max_lora_rank=cfg["lora_r"], max_loras=1, max_cpu_loras=2,
                       gpu_memory_utilization=cfg["vllm_gpu_memory_utilization"],
                       max_model_len=cfg["vllm_max_model_len"], enable_prefix_caching=True,
                       seed=cfg.get("seed", 0))
        self.tok = self.llm.get_tokenizer()
        self.ids = {}

    def generate(self, prompts, ns, temperature, max_tokens, adapter=None):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest
        lora = None
        if adapter:
            if adapter not in self.ids:
                self.ids[adapter] = len(self.ids) + 1
            lora = LoRARequest(f"a{self.ids[adapter]}", self.ids[adapter], adapter)
        params = [SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens)
                  for n in ns]
        outs = self.llm.generate([chat(self.tok, p) for p in prompts], params,
                                 lora_request=lora, use_tqdm=False)
        return [(list(o.prompt_token_ids),
                 [Completion(c.text, list(c.token_ids), c.finish_reason == "length")
                  for c in o.outputs]) for o in outs]


class HFGenerator:
    """Slow transformers sampling with the policy itself; for CPU tests only."""

    def __init__(self, policy, tokenizer):
        self.policy, self.tok = policy, tokenizer

    def generate(self, prompts, ns, temperature, max_tokens, adapter=None):
        import torch
        out = []
        for p, n in zip(prompts, ns):
            ids = self.tok(chat(self.tok, p), return_tensors="pt").input_ids
            comps = []
            for _ in range(n):
                with torch.no_grad():
                    kw = {"do_sample": True, "temperature": temperature} if temperature > 0 \
                        else {"do_sample": False}
                    g = self.policy.model.generate(ids, max_new_tokens=max_tokens,
                                                   pad_token_id=self.tok.eos_token_id, **kw)
                new = g[0, ids.shape[1]:].tolist()
                trunc = len(new) >= max_tokens and new[-1] != self.tok.eos_token_id
                if new and new[-1] == self.tok.eos_token_id:
                    new = new[:-1] if len(new) > 1 else new
                comps.append(Completion(self.tok.decode(new, skip_special_tokens=True), new, trunc))
            out.append((ids[0].tolist(), comps))
        return out
