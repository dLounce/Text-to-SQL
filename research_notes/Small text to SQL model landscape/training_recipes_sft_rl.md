# Training recipes for open, efficient text-to-SQL models (3B–32B): SFT data synthesis and RL with verifiable rewards

Scope note: these notes cover papers from March 2025 to September 2026 (today is 2026-12-08). Unless stated otherwise, numbers are BIRD **dev** execution accuracy (EX), single greedy/temperature-0 sample. "MV" or "SC" means majority vote or self-consistency. Several papers contradict themselves between tables, and these places are flagged. Numbers from different papers use different eval harnesses, prompts and timeouts, so they are only roughly comparable.

User baseline for reference: Qwen2.5-Coder-7B(-Instruct) LoRA SFT r16 → GRPO (8 rollouts, T=1.0, β=0, reward 1/0.1/0, static 1–7-of-8 filter, early stopping on a 150-example dev set). Results: 50.6 → 66.6 → 68.4.

---

## Q1. SFT data: synthesis pipelines, data scale and diversity vs BIRD+Spider only, full fine-tuning vs LoRA

### Takeaway
Leading groups get their SFT gains from two things. One is CoT-augmented BIRD+Spider, which alone gives +4.5 over plain BIRD+Spider in OmniSQL's 7B ablation. The other is very large synthetic corpora: SynSQL-2.5M adds another +4.3, reaching 63.9 greedy at 7B. Synthetic data helps generalization more than in-domain BIRD, and it has to be filtered by execution and solvability or it hurts. The user's reported 66.6 after SFT on BIRD+Spider CoT alone is already above OmniSQL-7B's published 63.9 greedy. So the user's SFT stage is not the weak link, and the user's combined 68.4 is within about 0.5 points of Arctic-Text2SQL-R1-7B (68.9), the strongest published single 7B model.

### Cited Findings

**OmniSQL / SynSQL-2.5M (Mar 2025)**
- SynSQL-2.5M has 2,544,390 samples over 16,583 synthetic databases built from TabLib web tables. Table counts were drawn from a normal distribution (mean 10, SD 4), then expanded, giving an average of 10.15 tables and 7.3 columns per table. — [OmniSQL, arXiv 2503.02240](https://arxiv.org/html/2503.02240)
- About 300 SQL queries were generated per database (about 5M in total) and filtered to about 2.5M. Queries span four complexity levels: simple, moderate, complex and highly complex. — [OmniSQL](https://arxiv.org/html/2503.02240)
- Questions come in nine language styles: formal, colloquial, imperative, interrogative, descriptive, concise, vague, metaphorical and conversational. Several candidate questions are generated and the one most similar to the others is kept. — [OmniSQL](https://arxiv.org/html/2503.02240)
- For CoT, several candidates are generated per sample and the final solution is chosen by majority vote over execution results. The generators were open models (Llama 3.1, DeepSeek-Coder, Qwen2.5/Qwen2.5-Coder) sampled at T=0.8 with 8 responses per prompt. — [OmniSQL](https://arxiv.org/html/2503.02240)
- Training recipe: base Qwen2.5-Coder-7B/14B/32B-Instruct. 7B and 14B were fully fine-tuned; 32B used LoRA (r=256, α=512, on q/k/v projections only). Peak LR was 2e-5 (7B), 4e-6 (14B) and 2e-4 (32B LoRA), with batch size 512, 2 epochs and 8192-token context. The data was SynSQL-2.5M plus CoT-enhanced Spider and BIRD train; mixture proportions are not given. — [OmniSQL](https://arxiv.org/html/2503.02240)
- Compute: about 6, 12 and 20 days for 7B, 14B and 32B on one 8×A800-80GB node. — [OmniSQL](https://arxiv.org/html/2503.02240)
- **Data ablation (7B, greedy, BIRD dev / Spider dev / Spider test):**
  - Base Qwen2.5-Coder-7B-Instruct: 50.9 / 73.4 / –
  - Original Spider+BIRD only: 55.1 / 76.9 / 80.7
  - **CoT-enhanced Spider+BIRD only: 59.6 / 80.3 / 86.6**
  - SynSQL-2.5M only: 59.9 / 74.6 / –
  - Full (SynSQL + CoT BIRD+Spider): **63.9 / 81.2 / 87.9**
  - Performance rises steadily from 20% to 100% of the data with no plateau, though the exact numbers are only shown in a chart. — [OmniSQL](https://arxiv.org/html/2503.02240)
- Final OmniSQL BIRD dev (greedy / MV): 7B 63.9 / 66.1; 14B 64.2 / 65.9; 32B 64.5 / 67.0. Gains from model scale are small. — [OmniSQL](https://arxiv.org/html/2503.02240)

**Synthetic data inside RL (Arctic-Text2SQL-R1, May 2025)**
- Arctic built "Gretel-Synth-Filtered" (11,811 examples). GPT-4o generated INSERT statements, repeating up to 8 rounds until the reference query returned rows. Only queries over 160 characters were kept. A query was kept only if at least 1 of 10 samples (T=1.0) from a Qwen2.5-Coder-32B-Instruct-trained model was correct. — [Arctic-Text2SQL-R1, arXiv 2505.20315](https://arxiv.org/html/2505.20315)
- Data ablation (14B-Inst GRPO, BIRD dev / Spider test):
  - BIRD+Spider: 64.9 / 86.8
  - +Gretel unfiltered: 64.6 / 86.4 (no gain)
  - **+Gretel filtered: 66.5 / 88.3 (+1.6 BIRD)**
  - — [Arctic](https://arxiv.org/html/2505.20315)
- LLM-generated BIRD augmentation (paraphrase or "complex" questions) did not help. At 32B: BIRD-aug unfiltered dropped to 62.5 from 64.9; filtered stayed at 64.9. — [Arctic](https://arxiv.org/html/2505.20315)
- Arctic also filtered BIRD/Spider train by removing gold SQL that returns empty results or runs longer than 5 s. This took BIRD from 9,428 to 8,017 and Spider from 8,659 to 6,972. Arctic also trained on Spider-dev (985 examples). — [Arctic](https://arxiv.org/html/2505.20315)
- BIRD-only vs mixed training (OmniSQL-7B, six-benchmark average): 54.3 vs 55.7. Mixing helps generalization. — [Arctic](https://arxiv.org/html/2505.20315)

**Smaller or targeted SFT sets**
- SQL-R1 used SynSQL-200K (50K per difficulty level) as a cold start for Qwen2.5-Coder-7B. This SFT *lowered* BIRD dev (58.2 → 57.0) while raising Spider (77.4 → 82.7 dev). — [SQL-R1, arXiv 2504.08600](https://arxiv.org/html/2504.08600)
- SQL-Trail SFT used only 1,000 Claude-3.7-Sonnet multi-turn trajectories with correct final SQL, filtered from 3,000 Spider-train questions. — [SQL-Trail, arXiv 2601.17699](https://arxiv.org/html/2601.17699v1)
- Think2SQL SFT used 1,142 distilled reasoning examples (913 train), run for 5 epochs at LR 4e-5. SFT with reasoning beat SFT without at 3B (0.460 vs 0.427). At 7B, SFT without reasoning (0.443) fell *below* the base (0.476). — [Think2SQL v5, arXiv 2504.15077](https://arxiv.org/html/2504.15077v5)
- CogniSQL-R1-Zero: SFT on QwQ-32B distilled traces dropped BIRD dev from about 52.0 to 46.0 (overfitting to the teacher's style). SFT on self-generated correct samples recovered only to about 57.3. — [CogniSQL-R1-Zero, arXiv 2507.06013](https://arxiv.org/html/2507.06013)
- ReToolSQL (Aug 2026) builds SFT from **privileged-teacher traces**. It mines the train set with pass@16 to find an "all-wrong band", then prompts the model *with the gold SQL as context* to produce a reasoning chain. Only traces whose final SQL executes correctly are kept, and the model's own correct traces are added for easy and medium questions. On Gemma 4 31B this SFT gave +1.50 greedy (71.19 → 72.69) and raised pass@16 from 76.9 to 81.29. — [ReToolSQL, arXiv 2608.27796](https://arxiv.org/pdf/2608.27796)

**XiYan-SQL (Jul 2025; TKDE; v2 Apr 2026)**
- Uses a multi-generator ensemble. Generators get "multi-task fine-tuning" to align SQL and text, and generators with distinct styles are produced by fine-tuning on different SQL formats. A Schema Filter and a selection model with candidate reorganization complete the pipeline. Reported 75.63% on BIRD (abstract does not say dev or test) and 89.65% on Spider test. — [XiYan-SQL, arXiv 2507.04701](https://arxiv.org/abs/2507.04701)

**CodeS (reference point)**
- SFT CodeS-7B scores 57.17 on BIRD dev and CodeS-15B scores 58.47, as cited in MTIR-SQL's comparison table. — [MTIR-SQL, arXiv 2510.25510](https://arxiv.org/html/2510.25510v1)

**Full fine-tuning vs LoRA**
- OmniSQL used full fine-tuning at 7B/14B and LoRA r=256 at 32B, and released LoRA 7B/14B variants too. The paper gives no LoRA vs full comparison numbers. — [OmniSQL](https://arxiv.org/html/2503.02240)
- CogniSQL (RL with PEFT on 7B) tried LoRA ranks 16/32/64/128. "Lower r used less memory but converged more slowly", and r=64 was chosen. — [CogniSQL](https://arxiv.org/html/2507.06013)

### Inferences
- The user's SFT at 66.6 (LoRA r16, BIRD+Spider CoT only) is 7 points above OmniSQL's matched ablation (59.6, full fine-tuning) and above OmniSQL-7B with 2.5M samples (63.9). The difference is probably in CoT quality: the user's completions may come from a stronger teacher, or the eval may differ (subset, timeout, prompt). Either way, the user has already captured most of what SFT data scale buys on BIRD dev. Moving to SynSQL scale would mainly help robustness on other benchmarks (Spider-DK, EHRSQL, Spider2), not BIRD dev.
- The user's base (50.6) matches OmniSQL's Qwen2.5-Coder-7B-Instruct base (50.9), so the user's harness is probably comparable. If the 66.6 holds on the full 1,534-example BIRD dev, it is unusually strong for a 7B model trained only on BIRD+Spider.
- The consistent lesson is that unfiltered synthetic or augmented data is neutral or harmful. The data that helps is filtered by execution (non-empty results, timeout) and by solvability (at least 1 of k model samples correct).

### Gaps
- I found no published head-to-head of LoRA vs full-parameter SFT for text-to-SQL at 7B with numbers.
- XiYan-SQL's generator training details (data sizes, per-generator gains) and SQL-Factory were not retrieved. I fetched only the XiYan abstract and did not search for SQL-Factory.
- CodeS pretraining details were not fetched directly.

---

## Q2. RL recipes: per-method base model, data, algorithm, reward, KL, rollouts, steps, gain

### Takeaway
The strongest open single-model RL recipe at 7B–32B is Arctic-Text2SQL-R1. Its recipe:
- start from an already-strong SFT model (OmniSQL)
- online GRPO with 16 rollouts, T=0.8, KL β=0.001
- the *same* 1 / 0.1 / 0 reward as the user's
- about 27K filtered BIRD+Spider+synthetic prompts
- a stronger reasoning prompt

It reaches 68.9 at 7B (+5.0 over OmniSQL-7B's 63.9). Through 2026 the frontier moved to agentic, multi-turn, tool-integrated RL. In that setup the model executes SQL against the database during rollouts, and runs use DAPO-style dynamic sampling, clip-higher and KL schedules. Even so, the RL increments on strong starting points stay at about +2–3 greedy.

### Cited Findings

**Arctic-Text2SQL-R1 (Snowflake, arXiv May 2025)** — [paper](https://arxiv.org/html/2505.20315)
- Base: OmniSQL-7B/14B/32B SFT checkpoints for the final models. Qwen2.5-Coder Instruct and base, and QwQ-32B, were compared as starting points.
- Data after filtering: BIRD train 8,017; Spider train 6,972; Spider dev 985; Gretel-Synth-Filtered 11,811.
- Algorithm: GRPO with KL to the reference model, β=0.001, clip ε=0.2. 16 rollouts per prompt, T=0.8, batch 256 prompts, update batch 128. **Online RL** beat batch RL. Rollout counts of 16, 24 and 32 made no significant difference.
- Reward: 1.0 for an execution match (strict BIRD criterion), 0.1 if the SQL executes, 0 otherwise. No format or partial-credit terms; "finer-grained rewards led to 'lazy' behavior".
- Prompt: a modified OmniSQL prompt with `<think>` (about 4K tokens) and `<answer>` (about 1K tokens).
- Results:

  | Model | BIRD dev | BIRD test | Spider test |
  |---|---|---|---|
  | 7B | 68.9 | 68.5 | 88.8 |
  | 14B | 70.1 | 70.0 | 89.4 |
  | 32B | 70.5 | 71.83 | 88.7 |

  The 32B test score was #1 on the single-model board at publication. With value retrieval plus 8-sample majority voting, BIRD dev rises to 70.8 (14B) and 71.5 (32B).
- Strategy ablation (32B, BIRD dev):

  | Setup | BIRD dev |
  |---|---|
  | Inst + GRPO | 64.9 |
  | Inst + PPO | 63.0 |
  | Coder-32B *base* + GRPO | 64.4 |
  | QwQ-32B + GRPO | 55.2 |
  | Inst + online GRPO (limited run) | 66.6 |
  | **OmniSQL-32B + online GRPO** | 67.9 |
  | **+ modified prompt** | **70.5** |

  Gains vs the OmniSQL start: 32B 64.5 → 70.5 (+6.0, of which about +2.6 comes from the prompt change); 7B 63.9 → 68.9 (+5.0).
- When trained on BIRD train only, for comparison with prior work: 14B 66.49 (vs Reasoning-SQL 64.21); 7B 63.9 greedy / 64.8 MV (vs SQL-R1 63.1, Think2SQL 56.1).
- Compute: 8 nodes × 8 H100-80GB. 7B took a few hours; 32B took up to 2.5 days.
- The 7B model card confirms 68.9% BIRD dev. — [HF model card](https://huggingface.co/Snowflake/Arctic-Text2SQL-R1-7B)

**Reasoning-SQL (Google, arXiv Mar 2025)** — [paper](https://arxiv.org/html/2503.23157)
- Base: Qwen2.5-Coder-3B/7B/14B-Instruct. Data: BIRD train cleaned to 8,026 examples, removing samples flagged wrong by both Gemini-2.0-flash and GPT-4o. Schema pre-filtered with Gemini-1.5-Pro.
- GRPO: LR 1e-6 constant, effective batch 32, 3 epochs, 6 rollouts, 8×H100. KL β and training temperature not stated.
- Reward weights: execution 3, LLM-judge 2, and syntax, schema-linking Jaccard, bigram Jaccard and format at 1 each.
- 7B ablation (BIRD dev EX):

  | Setup | EX |
  |---|---|
  | Base | 58.73 |
  | SFT | 61.53 |
  | STaR-SFT | 62.84 |
  | GRPO, no reasoning | 62.25 |
  | GRPO, EX only | 62.32 |
  | +syntax | 62.84 |
  | +schema | 63.10 |
  | +n-gram | 63.75 |
  | judge only | 63.75 |
  | **all rewards** | **64.01** |

- GRPO vs SFT: 3B 55.9 → 58.67; 7B 61.53 → 64.01 (+2.5); 14B 63.75 → 65.31 (+1.6). Inside the CHASE-SQL pipeline the 14B scores 72.29 dev / 72.78 test. The paper reports some SFT numbers inconsistently between tables.

**SQL-R1 (arXiv Apr 2025)** — [paper](https://arxiv.org/html/2504.08600)
- Base: Qwen2.5-Coder-3B/7B/14B (plus OmniSQL-7B). RL data: 5K "Complex"-level SynSQL samples, with no CoT in the RL input.
- GRPO: LR 3e-7, 8 rollouts, max response 2048. KL and steps not stated.
- Reward (heavy shaping):
  - format: +1 / −1
  - execution: +2 / −2
  - result: +3 / −3
  - length bonus when correct
- Reward ablation (BIRD dev):

  | Setup | BIRD dev |
  |---|---|
  | Full reward | 63.1 |
  | −format | 60.4 |
  | −execution | 60.7 |
  | −result | 62.4 |
  | −length | 61.0 |
  | Base | 58.2 |

- Main results: 7B 66.6, which is the 8-sample self-consistency number; greedy is 63.7 (Table 8). 14B 67.1; 3B 54.6. The paper is inconsistent and reports 7B as 63.1 in several tables. On OmniSQL-7B (64→) SQL-R1 reaches 66.6 (SC).
- Compute: 8×80GB GPUs.

**Think2SQL (arXiv Apr 2025; v5 May 2026; NeurIPS 2026)** — [paper v5](https://arxiv.org/html/2504.15077v5)
- Base: Qwen2.5-Coder-Instruct 0.5B–32B. GRPO, 1 epoch over 9,007 BIRD samples (567 steps), batch 256, LR 1e-6, **16 generations**, T=0.7, max 4,096 tokens.
- Reward: 0.85·execution + 0.10·format + 0.05·tag count. The execution term is either binary EX or QATCH (the mean of cell precision, cell recall and tuple cardinality, giving partial credit in [0,1]).
- BIRD dev weighted EX:

  | Setting | 3B | 7B | 14B |
  |---|---|---|---|
  | Base | 0.382 | 0.476 | 0.541 |
  | RL-EX | 0.485 | 0.552 | – |
  | **RL-QATCH** | **0.500** | **0.561** | **0.602** |
  | SFT + RL-EX | 0.482 | 0.516 | – |
  | SFT + RL-QATCH | 0.482 | 0.537 | – |

- **SFT+RL was worse than RL alone at both sizes.**
- Compute: RL on 8×H100, about 40 h (3B) and 60 h (7B).
- v3/v5 framing: smaller models need dense rewards and conservative advantage scaling, while large models do fine with sparse rewards. — [v3](https://arxiv.org/html/2504.15077v3)

**CogniSQL-R1-Zero (arXiv Jul 2025)** — [paper](https://arxiv.org/html/2507.06013)
- Base: Qwen2.5-Coder-7B-Instruct with LoRA r=64. Data: 9,428 BIRD train prompts, dropping prompts over 3,000 tokens.
- GRPO: G=6, T=0.9, LR 1e-5, ε=0.2, KL β=0.001 then gradually reduced. About 34K steps with early stopping every 1,000 steps (patience 3). 4×A100-40GB, about 6.2 h per epoch.
- Reward: correctness 2 / 0, format 1 (soft format 0.5), length penalty −0.5.
- Results: base 52.02 → **59.97** greedy (+7.95); best-of-6 69.68; majority over 6 gave about +1.5. Cold-start SFT then RL reached about 58.0, below pure RL.

**SkyRL-SQL (UC Berkeley NovaSky, May 2025)**
- A multi-turn RL agent that probes the database, observes feedback and refines its SQL. Trained on just **653 samples** ("SkyRL-SQL-653-data"). The authors claim it beats GPT-4o, o4-mini and "SFT trained on 2.5M data samples". With the same 653 samples, multi-turn training reached a 60% reward 2.8× faster than single-turn and generalized better even when evaluated single-shot. They note overconfidence and looping failure modes. — [search summary of NovaSky blog / GitHub](https://novasky-ai.notion.site/skyrl-sql); [NeurIPS 2025 talk](https://neurips.cc/virtual/2025/128018)
- The HF repo NovaSky-AI/SkyRL-SQL-7B has no model card (qwen2 architecture). — [HF](https://huggingface.co/NovaSky-AI/SkyRL-SQL-7B)

**ReEx-SQL (arXiv May 2025)** — [abstract](https://arxiv.org/abs/2505.12768)
- Execution-aware RL that interleaves intermediate SQL execution into reasoning, with a composite reward including an "exploration reward" and tree-based decoding. 7B: BIRD dev 64.9 (+2.6 over the standard reasoning baseline), Spider 88.8. Tree decoding cuts inference time by 51.9%.

**Reward-SQL (arXiv May 2025)**
- GRPO with process-supervised rewards on top of SFT: 66.0 vs 63.2 for SFT (+2.8). This comes from a search summary; I did not verify it against the paper. — [Reward-SQL, arXiv 2505.04671](https://arxiv.org/pdf/2505.04671)

**Graph-Reward-SQL (arXiv May 2025; EMNLP Findings 2025)**
- Execution-free reward. GMNScore (a graph-matching network over SQL structure) is the outcome reward, and StepRTM scores CTE subqueries step by step. It is claimed to beat LLM-based Bradley-Terry reward models with less GPU memory and no DB calls. — [arXiv 2505.12380](https://arxiv.org/html/2505.12380v3); [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.694)

**MTIR-SQL (arXiv Oct 2025)** — [paper](https://arxiv.org/html/2510.25510v1)
- Base: Qwen3-4B. Multi-turn tool-integrated reasoning (max 6 turns; the executor returns headers plus up to 10 rows). "GRPO-Filter" removes KL and adds trajectory filtering.
- Settings: batch 64, LR 1e-6, 5 rollouts, T=0.6, 8×A100.
- Reward:
  - format: ±0.1
  - executes: ±0.1
  - result: +1 / −1
- Results: BIRD dev 64.4 (abstract) or 63.1 (Table 4), which is inconsistent.
- Ablations:
  - PPO 58.2 / GRPO 60.3 / GRPO-Filter 63.1
  - Multi-turn GRPO 60.3 vs single-turn 58.9
  - Reward: −format 62.3, −execution 59.4, −result 58.8

**MARS-SQL (HKUST, arXiv Nov 2025; ICML 2026)**
- Three agents (schema grounding, generation, validation). The generator is trained with multi-turn ReAct-style RL. BIRD dev 77.84 trained only on BIRD train; Spider test 89.75. The 7B generator alone scores 66.37. Another paper (AGRO-SQL) lists MARS-SQL at 57.32 under its own eval, which conflicts. — [search summary](https://arxiv.org/html/2511.01008v1); [PMLR](https://proceedings.mlr.press/v306/yang26dh.html)

**SQL-Trail (arXiv Jan 2026)** — [paper](https://arxiv.org/html/2601.17699v1)
- Base: Qwen2.5-Coder-3B/7B/14B. SFT on 1K multi-turn trajectories, then RL on 1,027 questions:
  - 700 "hard but solvable" by pass@6, from SynSQL
  - 327 exploration items with pass@6 = 0 or post-SFT failures
- GRPO with no KL, clip-higher, 6 rollouts, T=1.0, top-p 0.99, max 10 turns, batch 128, LR 1e-6. Evaluated at step 108.
- Reward: 5·exec + 2·turn-budget + schema Jaccard + bigram Jaccard + syntax + format.
- 7B results: 60.1 greedy / 64.2 MV. Over the SFT checkpoint: +2.3 greedy / +5.5 MV. Multi-turn vs single-turn RL (no SFT, MV): 59.3 vs 56.3.
- The paper reports OmniSQL-7B at 63.9 / 66.1, so SQL-Trail-7B's greedy score is *below* OmniSQL's despite the data efficiency it claims.

**ReToolSQL (arXiv Aug 2026)** — [paper](https://arxiv.org/pdf/2608.27796)
- Base: Gemma 4 31B Instruct, with a replication on Gemma 4 E4B. Agentic RL with read-only DB tools (BM25 value search, peek, execute). RL data: 6,601 BIRD train questions.
- Algorithm: GRPO with DAPO loss, asymmetric clip-higher, **dynamic sampling** (drop groups with zero reward variance and resample), DAPO soft overlong penalty (L_target 6,000, L_max 8,000), and a **decaying KL schedule β 0.005 → 0.001 → 0**.
- Settings: 16 samples, T=1.2, top-p 0.95, LR 1e-6, effective 192 completions per step, 1 epoch.
- Reward (binary-heavy composite):

  | Term | Weight |
  |---|---|
  | format | 0.2 |
  | syntax | 0.5 |
  | **exec** | **2.0** |
  | tables ⊇ gold | 0.5 |
  | column Jaccard | 0.5 |
  | non-empty | 0.1 |
  | length | −0.1 |

- Compute: 1 node of 8×H200 (6 for training, 2 for vLLM).
- Results (BIRD dev, 1,534 questions):

  | Setup | Greedy | pass@16 |
  |---|---|---|
  | Base | 71.19 | 76.9 |
  | +SFT | 72.69 | 81.29 |
  | +RL from base | 73.66 | 77.2 |
  | SFT→RL | **74.32** | 81.94 |
  | SFT→RL + SC@16 | 74.77 | – |

  The paper claims #1 on the BIRD single-model dev leaderboard as of 26 Aug 2026.
- E4B: 65.12 → 68.45 (+3.33) vs 31B +1.95 (both with tools).

**BIRD single-model dev leaderboard snapshot (Aug 26 2026, as reproduced in ReToolSQL Table 3)**
- Gemini-SQL2 74.12; SiriusAI (Tencent) 73.70; Gemini-SQL 73.27; Q-SQL (AWS) 72.99; Sophon (ByteDance) 72.43; Arctic-Text2SQL-R1 (32B) 72.20; Spektr-SQL 72.10; Arctic-R1-14B 71.40; Databricks RLVR 32B 71.10; Arctic-R1-7B 70.80. Many of these use self-consistency or voting. — [ReToolSQL](https://arxiv.org/pdf/2608.27796)

**Other 2025–2026 entries (titles and claims only, not verified)**
- AGRO-SQL (Dec 2025, agentic group-relative optimization with data synthesis) — [arXiv 2512.23366](https://arxiv.org/pdf/2512.23366)
- Progress-SQL (Jun 2026, progressive rewards) — [arXiv 2606.06825](https://arxiv.org/pdf/2606.06825)
- ACE-SQL (Jun 2026): SFT 54.2 → 63.6, then execution-based RL; numbers from a search summary — [arXiv 2606.05906](https://arxiv.org/pdf/2606.05906)
- SQL-Zero (Sep 2026): self-play gives +7.3 at 7B over the zero-shot base, but entropy falls from 0.34 to about 0.06 by iteration 3 and transfer stops; from a search summary — [arXiv 2609.04697](https://arxiv.org/html/2609.04697)
- A Nov 2026 survey exists — [arXiv 2611.00171](https://arxiv.org/pdf/2611.00171)

### Inferences
- **The user's reward is Arctic's reward.** The main recipe differences from Arctic are:
  - starting point: Arctic starts from a 2.5M-sample full-fine-tuned SFT model
  - rollouts: 16 vs the user's 8
  - temperature: 0.8 vs the user's 1.0
  - KL: β=0.001 vs the user's 0
  - prompts: about 27K diverse prompts including filtered synthetic ones, vs BIRD+Spider only
  - online, full-parameter RL on 64 H100s
  - a prompt redesign worth about +2.6 on its own at 32B
- Arctic's "pure RL" gain at 32B from OmniSQL with the original prompt was 64.5 → 67.9 (+3.4). The gains attributable to RL alone are about +2–5 everywhere once the starting point is strong.
- Typical gains of RL over a strong SFT model, greedy BIRD dev:

  | Method | Gain |
  |---|---|
  | Reasoning-SQL 7B | +2.5 |
  | Reasoning-SQL 14B | +1.6 |
  | Reward-SQL | +2.8 |
  | SQL-Trail 7B | +2.3 |
  | ReToolSQL 31B | +1.6 (from SFT) / +2.5 (from base) |
  | MTIR multi- vs single-turn | +1.4 |

  The user's +1.8 is at the low end of normal, not an outlier.
- Large RL gains (+5 to +12) are reported only from weak starting points: base or instruct models at 48–58% (CogniSQL +8, Think2SQL +8.5 at 7B, SQL-R1 +5).

### Gaps
- I could not retrieve SkyRL-SQL's exact hyperparameters or BIRD/Spider numbers. The Notion page rendered empty, the HF card is empty, and GitHub access was blocked in this session.
- I found no numeric results for Graph-Reward-SQL.
- I did not obtain a full Arctic LR or step count; the paper does not state it.
- I did not find a GSPO-based text-to-SQL paper, and no 2026 paper with LoRA-vs-full RL numbers.
- AGRO-SQL, Progress-SQL, ACE-SQL and SQL-Zero were not fetched.

---

## Q3. Ablations: reward shaping, format rewards, starting point, difficulty filtering, rollouts, temperature, LoRA vs full, length, entropy, KL

### Takeaway
Evidence on partial credit is genuinely mixed. Arctic says it causes "lazy" behavior. Reasoning-SQL, Think2SQL (QATCH), SQL-R1 and SQL-Trail report +0.9 to +2.7 from dense terms, and these are mostly on *weaker* starting points or smaller models. More consistent findings:
- Start RL from a strong SFT or instruct model, not a reasoning model.
- Filter for solvable-but-not-trivial prompts, ideally *online* (dynamic sampling).
- Keep entropy alive with a small or decaying KL or clip-higher.
- 16 rollouts is the common setting; going higher gave no gain in Arctic.

### Cited Findings

**Reward shaping and partial credit**
- Arctic: the simple 1/0.1/0 reward was chosen because finer-grained rewards led to short-term "lazy" behavior. — [Arctic](https://arxiv.org/html/2505.20315)
- Reasoning-SQL 7B: EX-only 62.32 → all partial rewards 64.01 (+1.7). The LLM judge alone gets 63.75. — [Reasoning-SQL](https://arxiv.org/html/2503.23157)
- Think2SQL: QATCH (cell precision/recall partial credit) beats binary EX by about 1.5 at 3B and about 0.9 at 7B. The paper argues the best reward density depends on model size, with small models needing denser rewards. — [Think2SQL v5](https://arxiv.org/html/2504.15077v5)
- SQL-Trail: removing the bigram reward costs −2.9 greedy, the largest single term. Removing format or exec costs little once other terms are present. — [SQL-Trail](https://arxiv.org/html/2601.17699v1)
- ReToolSQL: binary EX alone "yields sparse, frequently-degenerate groups", so it adds schema-linking terms that "retain signal when execution rewards collapse to uniform values within a group". The paper gives no isolated reward ablation. — [ReToolSQL](https://arxiv.org/pdf/2608.27796)
- CogniSQL: equal weights on format and correctness made the model match format templates while its SQL failed. Correctness has to dominate. — [CogniSQL](https://arxiv.org/html/2507.06013)
- SQL-R1: re-weighting rewards changed BIRD dev by 1–3 points. With the execution weight set to 1.0 it scored 60.0 vs 63.1 at default. — [SQL-R1](https://arxiv.org/html/2504.08600)

**Format rewards**
- SQL-R1: removing the format reward costs −2.7 (63.1 → 60.4). — [SQL-R1](https://arxiv.org/html/2504.08600)
- MTIR-SQL: removing format costs −0.8. — [MTIR-SQL](https://arxiv.org/html/2510.25510v1)
- SQL-Trail: removing format costs −0.3 greedy. — [SQL-Trail](https://arxiv.org/html/2601.17699v1)
- Arctic uses no format reward. — [Arctic](https://arxiv.org/html/2505.20315)

**Starting point**
- Arctic 32B: OmniSQL SFT start (67.9 online) > Instruct (66.6 online) > Coder base (64.4) >> QwQ-32B reasoning model (55.2; ">10 points behind and RL did not close the gap"). — [Arctic](https://arxiv.org/html/2505.20315)
- SQL-R1: a SynSQL-200K CoT SFT cold start *hurt* RL (59.2 vs 63.1 with no SFT). Starting from OmniSQL-7B (2.5M SFT) gave the best result (66.6). The authors conclude cold start "is not universally essential; its benefit depends on data source and volume." Qwen3-8B/14B in thinking mode scored only 50.8 and 51.8 as bases. — [SQL-R1](https://arxiv.org/html/2504.08600)
- Think2SQL: SFT+RL < RL alone (7B 0.537 vs 0.561). — [Think2SQL](https://arxiv.org/html/2504.15077v5)
- CogniSQL: cold-start SFT+RL about 58.0 < pure RL 59.97. — [CogniSQL](https://arxiv.org/html/2507.06013)
- ReToolSQL: SFT→RL (74.32) > RL from base (73.66). This SFT targets the all-wrong band using privileged traces. — [ReToolSQL](https://arxiv.org/pdf/2608.27796)
- SQL-Trail: RL with SFT cold start is best across scales. — [SQL-Trail](https://arxiv.org/html/2601.17699v1)

**Prompt and data filtering by difficulty**
- Arctic filters by data quality (empty gold result, >5 s) and filters synthetic data by solvability (at least 1 of 10 correct). It reports no difficulty filtering on BIRD/Spider. SynSQL filtering was "inconclusive". — [Arctic](https://arxiv.org/html/2505.20315)
- SQL-Trail selects "hard but solvable" prompts by pass@6 and deliberately adds 327 pass@6 = 0 exploration items. — [SQL-Trail](https://arxiv.org/html/2601.17699v1)
- ReToolSQL uses *online* DAPO dynamic sampling. At 31B, only 1–15 of 192 groups per step have reward variance (8–67% fill), because the strong model is very consistent. — [ReToolSQL](https://arxiv.org/pdf/2608.27796)
- MTIR-SQL: GRPO-Filter (trajectory filtering plus no KL) scores 63.1 vs plain GRPO 60.3. — [MTIR-SQL](https://arxiv.org/html/2510.25510v1)
- SQL-R1 trains only on "Complex"-level synthetic prompts. — [SQL-R1](https://arxiv.org/html/2504.08600)

**Number of rollouts**
- Arctic: 16, 24 and 32 rollouts showed no significant difference, and 16 was used. — [Arctic](https://arxiv.org/html/2505.20315)
- CogniSQL tried G ∈ {4,6,8} and chose 6 because larger G caused GPU stalls. — [CogniSQL](https://arxiv.org/html/2507.06013)
- Think2SQL and ReToolSQL use 16; Reasoning-SQL and SQL-Trail use 6; SQL-R1 uses 8; MTIR uses 5. — [papers above]

**Temperature**
- Rollout temperatures used: Arctic 0.8; Think2SQL 0.7; CogniSQL 0.9; SQL-Trail 1.0; MTIR 0.6; ReToolSQL 1.2 (with a 31B model whose initial entropy is low). — [papers above]
- CogniSQL: higher T produced more invalid SQL; it tested T ∈ {0.6, 0.9}. — [CogniSQL](https://arxiv.org/html/2507.06013)

**KL β and entropy**
- ReToolSQL (E4B): β=0 throughout led to entropy collapse (0.40 → 0.10) within 40 steps and accuracy stalled. A decaying schedule (0.005 → 0.001 → 0) gave **+2.09 greedy, +1.96 SC** and preserved entropy about 2× longer. At 31B, initial entropy is already 0.17 and falls to 0.02–0.08, which "partly explains why RL gains are smaller at 31B." — [ReToolSQL](https://arxiv.org/pdf/2608.27796)
- CogniSQL: gradually lowering KL from β=0.001 raised accuracy from 58.4 to 59.97. — [CogniSQL](https://arxiv.org/html/2507.06013)
- Arctic uses β=0.001. SQL-Trail and MTIR use β=0, with clip-higher or filtering instead. — [Arctic](https://arxiv.org/html/2505.20315); [SQL-Trail](https://arxiv.org/html/2601.17699v1); [MTIR](https://arxiv.org/html/2510.25510v1)
- SQL-Zero: entropy 0.34 → about 0.06 over self-play iterations, after which transfer stops (search summary). — [arXiv 2609.04697](https://arxiv.org/html/2609.04697)

**Algorithm**
- PPO vs GRPO: Arctic 63.0 vs 64.9; MTIR 58.2 vs 60.3. — [Arctic](https://arxiv.org/html/2505.20315); [MTIR](https://arxiv.org/html/2510.25510v1)
- Online vs batch RL: online is better in Arctic (32B-Inst limited online run 66.6 vs 64.9). — [Arctic](https://arxiv.org/html/2505.20315)

**LoRA vs full-parameter RL**
- Arctic, Think2SQL, Reasoning-SQL and ReToolSQL appear to be full-parameter (ZeRO-3 / multi-node). CogniSQL is the main LoRA-RL paper (r=64; r16 converged more slowly). I found no direct numeric LoRA-vs-full RL comparison. — [CogniSQL](https://arxiv.org/html/2507.06013)

**Response length**
- SQL-R1 uses a length reward (removing it costs −2.1). CogniSQL penalizes overlong outputs. ReToolSQL uses the DAPO soft overlong penalty with a 6K target. Arctic budgets about 4K think tokens and 1K answer tokens. — [SQL-R1](https://arxiv.org/html/2504.08600); [CogniSQL](https://arxiv.org/html/2507.06013); [ReToolSQL](https://arxiv.org/pdf/2608.27796); [Arctic](https://arxiv.org/html/2505.20315)

**Multi-turn execution feedback**
- MTIR: multi-turn 60.3 vs single-turn 58.9. — [MTIR](https://arxiv.org/html/2510.25510v1)
- SQL-Trail: +3 MV. — [SQL-Trail](https://arxiv.org/html/2601.17699v1)
- ReEx-SQL: +2.6. — [ReEx-SQL](https://arxiv.org/abs/2505.12768)
- ReToolSQL: tools without RL +2.02; RL without tools +0.45; RL with tools +3.97 total (+1.5 interaction effect). — [ReToolSQL](https://arxiv.org/pdf/2608.27796)
- SkyRL: 2.8× faster to a 60% reward. — [NovaSky](https://novasky-ai.notion.site/skyrl-sql)

### Inferences
- The user's settings that differ from the most successful recipes:
  1. **β=0 with no clip-higher**, which ReToolSQL shows leads to fast entropy collapse.
  2. **T=1.0 with only 8 rollouts.** Arctic uses 0.8 with 16. Eight rollouts make the 1–7/8 filter coarse, and many groups become uninformative.
  3. **A static, pre-computed difficulty filter.** Prompts drift to all-correct as the policy improves, unless the filter is recomputed online (DAPO dynamic sampling).
  4. **LoRA r16 for RL.** CogniSQL found r16 slower to converge.
  5. **BIRD+Spider-only prompts.** These are the same prompts the SFT already fit; Arctic's +1.6 came from filtered *new* synthetic prompts.
- The partial-credit debate suggests a 0.1 "executes" reward is fine. Bigger dense rewards help mainly when groups are degenerate, which is exactly what a strong SFT policy produces. A small schema-linking or column-Jaccard term, as in ReToolSQL, is the most defensible addition.

### Gaps
- No paper reports a clean ablation of static vs online difficulty filtering for text-to-SQL.
- No paper gives a direct LoRA-vs-full RL ablation.
- Response-length curves were not extracted for Arctic.
- The effect of temperature specifically on entropy collapse is not ablated numerically anywhere I found.

---

## Q4. Why GRPO on top of strong SFT gives small gains (+1–2), and what produced bigger gains

### Takeaway
The best evidence comes from ReToolSQL's pass@k analysis. **RL sharpens rather than expands**: it raises pass@1 toward pass@k but leaves pass@16 essentially unchanged, while SFT is what expands coverage. When SFT already makes the policy confident and consistent, there are four problems at once:
- few prompts have mixed outcomes
- entropy is low
- the gap between greedy and pass@k is small
- RL gains shrink to +1–3

Bigger gains came from weaker starting points, from new filtered prompts, from online dynamic sampling with entropy preservation, from privileged-trace SFT that expands pass@k on hard questions before RL, and from multi-turn tool feedback. The user's 150-example dev set is also too small to resolve a +1.8 difference.

### Cited Findings
- **RL sharpens, SFT expands.** In ReToolSQL, RL from base raised greedy 71.19 → 73.66 but pass@16 only 76.9 → 77.2. SFT raised pass@16 to 81.29. "RL sharpens the policy toward programs it can already sometimes find… rather than expanding coverage of previously unsolved questions." — [ReToolSQL](https://arxiv.org/pdf/2608.27796)
- **Degenerate groups at high capability.** At 31B only 1–15 of 192 groups per step had reward variance: "when it can solve a query, all 16 samples tend to be correct; when it cannot, most fail identically." The policy produces only 3.37 unique SQL strings per 16 samples (6.31 at E4B). — [ReToolSQL](https://arxiv.org/pdf/2608.27796)
- **Low starting entropy limits RL.** 31B initial entropy is 0.17 vs 0.40 for E4B, and the RL gain is +1.95 vs +3.33. — [ReToolSQL](https://arxiv.org/pdf/2608.27796)
- **Gain scales inversely with the starting score:**

  | Method | Start | End | Gain |
  |---|---|---|---|
  | CogniSQL (base) | 52.0 | 59.97 | +8.0 |
  | Think2SQL 7B (base) | 47.6 | 56.1 | +8.5 |
  | SQL-R1 (base) | 58.2 | 63.1 | +4.9 |
  | Arctic from OmniSQL-7B | 63.9 | 68.9 | +5.0, incl. prompt changes and new data |
  | Reasoning-SQL 14B (from SFT) | 63.75 | 65.31 | +1.6 |
  | ReToolSQL (from SFT) | 72.69 | 74.32 | +1.6 |

  — [CogniSQL](https://arxiv.org/html/2507.06013); [Think2SQL](https://arxiv.org/html/2504.15077v5); [SQL-R1](https://arxiv.org/html/2504.08600); [Arctic](https://arxiv.org/html/2505.20315); [Reasoning-SQL](https://arxiv.org/html/2503.23157); [ReToolSQL](https://arxiv.org/pdf/2608.27796)
- **SFT can reduce RL headroom.** SQL-R1: CoT-SFT cold start + RL 59.2 < RL from base 63.1. Think2SQL: SFT+RL < RL. CogniSQL: SFT+RL 58.0 < RL 59.97. — [SQL-R1](https://arxiv.org/html/2504.08600); [Think2SQL](https://arxiv.org/html/2504.15077v5); [CogniSQL](https://arxiv.org/html/2507.06013)
- **Sampling headroom exists, but RL may not convert it.**
  - CogniSQL: base 52.02 single vs 67.25 best-of-6.
  - SQL-R1 7B: greedy 63.7 vs SC 66.6.
  - ReToolSQL: SC 74.12 vs pass@16 77.2, a selection gap of about 3 points.
  — [CogniSQL](https://arxiv.org/html/2507.06013); [SQL-R1](https://arxiv.org/html/2504.08600); [ReToolSQL](https://arxiv.org/pdf/2608.27796)
- **What produced bigger RL-stage gains:**
  - Online RL beats batch (Arctic +1.7 at 32B-Inst). — [Arctic](https://arxiv.org/html/2505.20315)
  - Filtered new synthetic prompts (+1.6). — [Arctic](https://arxiv.org/html/2505.20315)
  - A better reasoning prompt (+2.6). — [Arctic](https://arxiv.org/html/2505.20315)
  - Decaying-KL entropy preservation (+2.1). — [ReToolSQL](https://arxiv.org/pdf/2608.27796)
  - Privileged-teacher SFT on the all-wrong band before RL. — [ReToolSQL](https://arxiv.org/pdf/2608.27796)
  - Multi-turn tool use with RL (+3.5 over no-tools/no-RL at 31B). — [ReToolSQL](https://arxiv.org/pdf/2608.27796)
  - Including pass@k = 0 "exploration" prompts. — [SQL-Trail](https://arxiv.org/html/2601.17699v1)
  - Trajectory filtering (+2.8). — [MTIR](https://arxiv.org/html/2510.25510v1)
- **Majority-vote gains after RL can exceed greedy gains.** SQL-Trail 7B: +2.3 greedy but +5.5 MV over SFT. — [SQL-Trail](https://arxiv.org/html/2601.17699v1)

### Inferences
- **Statistical noise in the user's setup.** At accuracy about 0.68, the standard error on 150 examples is sqrt(0.68·0.32/150) ≈ 3.8 points. Early stopping on that set selects partly on noise, and the measured +1.8 is well within one standard error. On the full 1,534-example BIRD dev the standard error is about 1.2 points. The user should early-stop on a larger held-out set (for example 500+ train-split examples from held-out databases) and report the final number on the full BIRD dev.
- **The user is close to the published 7B frontier.** At 68.4 the user is within about 0.5 of Arctic-R1-7B (68.9 dev, single greedy) and above OmniSQL-7B MV (66.1) and SQL-R1-7B SC (66.6). The "small" RL gain partly reflects a ceiling on BIRD dev for 7B single-pass models.
- **Most likely causes of the limited RL gain, in order:**
  1. The SFT policy is already sharp on BIRD/Spider train. Few prompts survive 1–7/8, and the static filter goes stale.
  2. β=0 with T=1.0 and no clip-higher leads to early entropy collapse.
  3. RL uses the same prompts as SFT, with no new filtered synthetic prompts.
  4. 8 rollouts instead of 16.
  5. LoRA r16 capacity and convergence speed.
  6. Early stopping on a noisy 150-example dev set.
- **Diagnostics worth running, by analogy to ReToolSQL:**
  - pass@1 vs pass@8/16 on BIRD dev before and after GRPO. If pass@k barely moves, RL is only sharpening.
  - unique-SQL count per group
  - fraction of training groups with nonzero reward variance per step
  - policy entropy curve
- **Highest-expected-value changes, inferred from the evidence:**
  - online dynamic sampling (resample groups with zero variance)
  - 16 rollouts at T≈0.8
  - a small or decaying KL, or clip-higher
  - adding about 10K solvability-filtered synthetic prompts (SynSQL complex/highly-complex, or Gretel-style)
  - optionally a privileged-trace SFT on the all-wrong band
  - longer-term: multi-turn execution-feedback RL

### Gaps
- No paper directly measures "RL headroom as a function of SFT saturation on the training distribution" for text-to-SQL. The evidence is indirect: pass@k, entropy, group variance, and the fact that gains shrink with stronger starts.
- Arctic does not report pass@k before and after RL.

---

## Q5. Training cost and compute reported

### Takeaway
SFT on SynSQL-2.5M is the expensive part: about 6 days on 8×A800 for 7B. RL recipes range from a single 4×A100 node with LoRA (CogniSQL) to 64 H100s (Arctic). 7B RL typically takes hours to a few days.

### Cited Findings
| Method | Stage | Hardware | Time |
|---|---|---|---|
| OmniSQL | SFT | 8×A800-80GB | 7B ~6 days; 14B ~12 days; 32B ~20 days — [OmniSQL](https://arxiv.org/html/2503.02240) |
| Arctic-Text2SQL-R1 | RL | 64×H100 (8 nodes) | 7B a few hours; 32B up to 2.5 days — [Arctic](https://arxiv.org/html/2505.20315) |
| Reasoning-SQL | RL | 8×H100 | not stated — [Reasoning-SQL](https://arxiv.org/html/2503.23157) |
| SQL-R1 | RL | 8×80GB GPUs | not stated — [SQL-R1](https://arxiv.org/html/2504.08600) |
| Think2SQL | SFT | 4×A100 | 10–20 minutes — [Think2SQL](https://arxiv.org/html/2504.15077v5) |
| Think2SQL | RL | 8×H100 | 3B ~40 h; 7B ~60 h — [Think2SQL](https://arxiv.org/html/2504.15077v5) |
| CogniSQL (LoRA) | RL | 4×A100-40GB | ~6.2 h/epoch; ~34K steps total — [CogniSQL](https://arxiv.org/html/2507.06013) |
| MTIR-SQL | RL | 8×A100 | not stated — [MTIR](https://arxiv.org/html/2510.25510v1) |
| ReToolSQL (31B) | RL | 8×H200 (6 train + 2 vLLM) | 1 epoch over 6,601 prompts — [ReToolSQL](https://arxiv.org/pdf/2608.27796) |

- Reasoning-SQL estimates its pipeline at about 93% lower inference cost than Gemini-1.5-Pro, at about 1 point lower accuracy. — [Reasoning-SQL](https://arxiv.org/html/2503.23157)

### Inferences
- Arctic-scale RL (batch 256 × 16 rollouts, about 27K prompts, online) is feasible for 7B on a single 8-GPU node within roughly a day or two, by extrapolation from Arctic's "few hours on 64 H100s". The user's main constraints are probably rollout count and batch size rather than wall-clock time.

### Gaps
- No paper reports GPU-hours or dollar costs consistently. SkyRL-SQL and SQL-Trail compute were not found.
