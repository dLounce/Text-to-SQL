# Inference-time (post-training) techniques in SOTA text-to-SQL, with emphasis on ~7B models

Context for the reader: the target system is Qwen2.5-Coder-7B fine-tuned with SFT + GRPO, currently single greedy decoding, no schema linking / value retrieval / self-correction, deployed as GGUF Q4_K_M on CPU (~12 s per SQL-only answer, ~422 s per full-CoT answer). Research date: 2026-12-08. arXiv dates below are the version dates shown on the pages fetched. "Open-small" means 7B–32B open-weight models; "frontier" means GPT-4/4o, Gemini, Claude-class models. All accuracies are execution accuracy (EX, %) unless noted.

## 1. Schema linking / schema pruning / column filtering

### Takeaway
For small models, schema filtering gives modest end-to-end gains (roughly +0.5 to +2 EX on BIRD dev) and carries a clear recall risk: filters with high precision drop needed columns (CHESS filter: ~75% column recall). On BIRD-size schemas (~76 columns per DB on average), a well-formatted full schema with sample values often does nearly as well. Filtering matters most when the schema is too big for the context window or the model's attention, as in Spider 2.0 (>1,000 columns). For a GRPO-tuned 7B on BIRD/Spider-scale schemas, the expected gain is small. If filtering is used, tune it for recall rather than precision.

### Cited Findings
- **Full-schema baseline size:** on BIRD dev the full schema averages 7.44 tables and 76.28 columns per database. RSL-SQL's bidirectional linking cuts this to 5.40 tables and 13.02 columns, an 83% column reduction, with strict recall (SRR) of 94.32% using GPT-4o and 93.28% using DeepSeek. The CHESS filter keeps only 1.92 tables and 4.47 columns, with SRR 89.70%. — [RSL-SQL, arXiv 2411.00073v2, Nov 2024](https://arxiv.org/html/2411.00073)
- **RSL-SQL cumulative ablation (BIRD dev):**
  - Bidirectional schema linking itself adds only +0.65 with GPT-4o (62.06 → 62.71) and +1.17 with DeepSeek.
  - "Contextual info augmentation" (column descriptions plus predicted SQL components) adds +2.35 and +2.87.
  - Few-shot examples add +9.97 and +12.52; data samples add +3.39 and +2.15.
  - For DeepSeek, the paper notes that bidirectional linking's extra recall added noise, and backward-only linking did slightly better.

  — [RSL-SQL](https://arxiv.org/html/2411.00073)
- **XiYan-SQL schema-filter comparison (BIRD dev):**

  | Filter | Precision | Column recall | Value recall | End-to-end EX |
  |---|---|---|---|---|
  | Full schema | 10.14 | 100 | – | 61.57 |
  | CHESS filter | 85.90 | 74.77 | 63.71 | 63.30 |
  | TA-SQL | 82.50 | 76.83 | – | – |
  | XiYan S1 | 74.89 | 83.64 | 91.31 | 63.75 (+2.18 over full schema) |
  | XiYan S2 | 54.90 | 89.77 | 93.63 | 62.97 |

  In the full XiYan pipeline, removing the schema filter costs −1.24 (73.34 → 72.10). The keyword-extraction and column-selection steps of this filter use GPT-4o. — [XiYan-SQL, arXiv 2507.04701v2, rev. Apr 2026](https://arxiv.org/html/2507.04701)
- **Alpha-SQL (zero-shot MCTS, Qwen2.5-Coder-7B):** removing the Schema Selection action costs −1.5 (64.6 → 63.1) on a 147-question BIRD subsample. — [Alpha-SQL, arXiv 2502.17248v2, Jun 2025](https://arxiv.org/html/2502.17248)
- **Agentar-Scale-SQL (#1 BIRD test, 81.67):** reports that it built no schema-linking strategy (Appendix D). Only "Task Understanding" is ablated, and removing it costs −0.45. — [Agentar-Scale-SQL, arXiv 2509.24403v6, Dec 2025](https://arxiv.org/html/2509.24403)
- **"The Death of Schema Linking?":**
  - Newer models can identify the relevant schema during generation even with lots of irrelevant schema present, so the authors skip schema linking when the full schema fits in context. Their pipeline reached 71.83% on BIRD.
  - Caveat from the paper: "for smaller or prior generation models, the accuracy gains from schema linking often justify the potential loss."

  — [Maamari et al., arXiv 2408.07702, Aug 2024, NeurIPS 2024 TRL workshop](https://arxiv.org/abs/2408.07702)
- **ReFoRCE (Spider 2.0):** targets enterprise schemas with over 1,000 columns. It uses "database compression" (pattern-based table grouping plus LLM-guided schema linking) to handle long-context problems. It reports 35.83 on Spider 2.0-Snow and 36.56 on Spider 2.0-Lite (v5, Jun 2025). — [ReFoRCE abstract, arXiv 2502.00675](https://arxiv.org/abs/2502.00675)
- **Schema representation (format) matters as much as filtering:**
  - OmniSQL's prompt renders CREATE TABLE statements. Each column carries a comment with its description, two representative values, and question-relevant values retrieved from the DB. — [OmniSQL, arXiv 2503.02240v2, PVLDB 18(11) 2025](https://arxiv.org/html/2503.02240)
  - The OmniSQL prompt alone raised Llama-3.1-70B on BIRD dev from 57.4 to 65.1. Switching Arctic's RL run to a modified OmniSQL prompt raised OmniSQL-32B-start from 67.9 to 70.5. — [Arctic-Text2SQL-R1, arXiv 2505.20315v2, rev. Jan 2026](https://arxiv.org/html/2505.20315)
  - XiYan uses "M-Schema" but reports no ablation for it. — [XiYan-SQL](https://arxiv.org/html/2507.04701)

### Inferences
- The model was trained (SFT + GRPO) on some prompt format. Most of the "schema representation" gain is only available if inference uses the same format as training. If training used an OmniSQL-style prompt (with sample and relevant values), filtering adds little. If training used bare DDL, retraining or prompting with descriptions and sample values may help more than filtering would.
- **Failure mode:** precision-oriented filters (CHESS: 4.47 columns kept, ~75% column recall) put a hard ceiling on accuracy, because any query whose gold columns were dropped cannot be answered. Recall-oriented filters (RSL-SQL at ~94% SRR, XiYan S1 at ~84% column recall) are safer.
- **CPU-specific benefit:** on CPU, filtering mostly pays off as latency reduction. Prompt-processing time for a 76-column schema with sample values can be a meaningful part of the 12 s. A cheap embedding or keyword filter, or a filter applied only to very large DBs, may lower latency more than it raises accuracy.

### Gaps
- I did not fetch the CHESS (2405.16755), E-SQL, LinkAlign, or CodeS papers directly. The CHESS filter's numbers above come from comparison tables in XiYan-SQL and RSL-SQL.
- No source found that ablates schema linking specifically on a GRPO-tuned 7B model.
- The RSL-SQL risk analysis (cases where linking removed needed columns) is only given as a figure (Fig. 7), with no numbers in the text.

## 2. Database value retrieval (LSH / embedding retrieval, sample values, evidence)

### Takeaway
Value retrieval gives large gains for frontier prompting pipelines (CHASE-SQL: −2.92 without LSH retrieval). For an RL-tuned small model it gives only about +0.4 on BIRD dev (Arctic 14B and 32B). It is cheap: an offline LSH/MinHash index plus a millisecond-scale lookup, with no extra LLM call. That gives a good gain-per-cost ratio even at small absolute gains. Gains likely depend on the domain (string-literal-heavy questions).

### Cited Findings
- **CHASE-SQL (Gemini-1.5-Pro):** removing LSH value retrieval drops BIRD dev from 73.01 to 70.09 (−2.92). — [CHASE-SQL, arXiv 2410.01943v1, Oct 2024](https://arxiv.org/html/2410.01943)
- **Arctic-Text2SQL-R1 (GRPO-tuned, BIRD dev):**

  | Setting | 14B | 32B |
  |---|---|---|
  | Neither | 70.1 | 70.5 |
  | Value retrieval only (method from CHESS / Talaei et al. 2024) | 70.5 | 70.9 |
  | Majority voting only (8 candidates) | 70.6 | 71.2 |
  | Both | 70.8 | 71.5 |

  The authors describe the combined techniques as adding about 1 point. — [Arctic-Text2SQL-R1](https://arxiv.org/html/2505.20315)
- **XiYan-SQL value retrieval:** edit distance → RoBERTa tokenization + LSH → embedding threshold. It reaches 91.31% value recall at S1, versus CHESS's 63.71%. There is no standalone EX ablation. — [XiYan-SQL](https://arxiv.org/html/2507.04701)
- **OmniSQL's prompt:** includes two representative values per column plus question-relevant DB values. — [OmniSQL](https://arxiv.org/html/2503.02240)
- **RSL-SQL:** adding data samples to the prompt gives +3.39 (GPT-4o) and +2.15 (DeepSeek) on BIRD dev. Adding column descriptions gives +1.17 and +1.37. — [RSL-SQL](https://arxiv.org/html/2411.00073)
- **Alpha-SQL (Qwen2.5-Coder-7B):** removing the "Column Value Identification" action costs −0.4. — [Alpha-SQL](https://arxiv.org/html/2502.17248)

### Inferences
- **Implementation cost:**
  - Retrieval: a MinHash LSH or BM25/embedding index over distinct string cell values, built once per DB, then n-gram matching of question keywords. This is CPU-friendly.
  - The real cost is extra prompt tokens. Prompt processing is also the CPU bottleneck.
- **Format-match caveat:** if the GRPO training prompts already contained sample/relevant values (OmniSQL-style), retrieval mostly keeps inference consistent with training. If not, adding values at inference without retraining could be neutral or even harmful. This is an inference, not a measured result.
- **BIRD evidence:** benchmark scores assume the BIRD "evidence" hint is supplied. Real deployments rarely have it, and value retrieval partly substitutes for it.

### Gaps
- No source gave an EX ablation of "with vs. without BIRD evidence" for a 7B model within my call budget.
- No direct latency numbers for value retrieval were found.

## 3. Self-consistency / majority voting over execution results

### Takeaway
Execution-based majority voting (execute N samples, group by result set, pick the biggest group) gains a lot for un-tuned instruct models: Qwen2.5-Coder-7B-Instruct goes from 50.9 to 61.3 on BIRD dev (+10.4) at maj@8. The gain shrinks sharply after SFT/RL: OmniSQL-7B gains +2.2 (63.9 → 66.1); Arctic-R1-7B gains +0.9 to +1.8; Arctic-R1-32B gains +0.7. GRPO already concentrates probability mass on the majority answer, so for the user's GRPO-tuned 7B, expect roughly +1 to +2 on BIRD dev for maj@8, at about 8× the generation compute.

### Cited Findings
- **OmniSQL (Table 4; greedy / maj@8; 8 samples at T=0.8, most-voted execution group):**

  | Model | Spider dev | Spider test | BIRD dev |
  |---|---|---|---|
  | OmniSQL-7B | 81.2 / 81.6 | 87.9 / 88.9 | 63.9 / 66.1 |
  | OmniSQL-14B | 81.4 / 82.0 | 88.3 / 88.3 | 64.2 / 65.9 |
  | OmniSQL-32B | 80.9 / 80.9 | 87.6 / 89.8 | 64.5 / 67.0 |
  | Qwen2.5-Coder-7B-Instruct | 73.4 / 77.1 | 82.2 / 85.6 | 50.9 / 61.3 |

  OmniSQL outputs CoT followed by SQL. — [OmniSQL](https://arxiv.org/html/2503.02240)
- **Arctic-Text2SQL-R1, greedy / MV@8:**
  - R1-7B from Qwen2.5-Coder-7B-Inst: BIRD dev 63.9 / 64.8; Spider test 85.0 / 87.1.
  - R1-7B from OmniSQL-7B: BIRD dev 67.6 / 69.4; Spider test 87.8 / 88.6.
  - 32B: 70.5 → 71.2.

  — [Arctic-Text2SQL-R1](https://arxiv.org/html/2505.20315)
- **CHASE-SQL (Gemini-1.5-Pro, BIRD dev):** single query 63.01; self-consistency 68.84 (+5.8); oracle upper bound 82.79. — [CHASE-SQL](https://arxiv.org/html/2410.01943)
- **Reward-SQL (Qwen3-8B policy, BIRD dev):** greedy 66.0 → SC@8 66.6 (+0.6). On the 5-benchmark OOD average: greedy 61.9 → Maj@8 64.9 (+3.0). — [Reward-SQL, arXiv 2505.04671v3, Jun 2026, SIGMOD 2026](https://arxiv.org/html/2505.04671)
- **XiYan-SQL multi-generator pool (BIRD dev):** majority voting 69.94 at 5 candidates and 70.21 at 10. The paper's text elsewhere says 69.82, which conflicts. — [XiYan-SQL](https://arxiv.org/html/2507.04701)

### Inferences
- The user's model is SFT + GRPO from Qwen2.5-Coder-7B, the same recipe family as Arctic-R1-7B. Arctic's +0.9 (BIRD dev) and +2.1 (Spider test) from MV@8 are the closest analog. The OmniSQL-7B +2.2 is an SFT-only analog.
- **On CPU:** 8 sequential SQL-only samples cost about 8 × 12 s ≈ 96 s. Several things can cut this:
  - llama.cpp parallel slots and batched decoding reuse one prompt-processing pass, because the prompt KV cache is shared.
  - Memory-bandwidth-bound decoding on CPU benefits from batching.
  - With those, true cost could be substantially below 8× (inference; not measured in any source).
  - Even N = 3–5 captures part of the gain.
- **Cheap variant:** vote only when the greedy SQL errors or returns empty. This is an adaptive/early-exit scheme and an inference, not a sourced result.

### Gaps
- No source reports maj@N curves (N = 1…64) for a GRPO-tuned 7B with greedy as the N = 1 point. CSC-SQL gives SC from n = 4 to 64 but not greedy.

## 4. Multi-candidate generation + selection (pairwise selectors, selection models, reward models)

### Takeaway
The biggest documented inference-time gains on BIRD come from diverse candidate pools plus a trained selector:
- CHASE-SQL: selector beats self-consistency by ~4–6 pts.
- XiYan: selector beats majority voting by ~3 pts.
- Agentar: tournament selector beats majority voting by +1.82.

The gap between oracle upper bound (pass@k-like) and selected accuracy stays around 8–10 pts even for SOTA systems (82–84% oracle vs 73–75% selected). Small trained selectors work: XiYan uses a fine-tuned Qwen2.5-Coder-7B selector, Reward-SQL a 7B PRM. Those systems run many LLM calls (Agentar 20–630, CHASE ~297), so they are impractical on CPU. A light version, a 7B merge/selector over the top 2 vote groups as in CSC-SQL, gives +2 to +4 over SC for 7B models.

### Cited Findings
- **CHASE-SQL (Gemini-1.5-Pro; 3 CoT generators + query fixer + pairwise selector; BIRD dev 73.01, test 73.0):**
  - **Ablation, BIRD dev:** self-consistency instead of the selector costs −4.17 (68.84); a ranker agent instead of the selector costs −7.5 (65.51); removing the query fixer costs −3.78; removing LSH costs −2.92; removing DC CoT −1.24, OS −0.85, QP −0.65.
  - **Selector vs SC, per generator, 10 samples:** e.g. QP (T=0.5) SC 65.78 vs selector 71.7, with upper bound 78.55.
  - **Pairwise selection accuracy:** tuned Gemini-1.5-Flash 71.01; tuned Gemma-2-9B 64.28; untuned Gemini-1.5-Pro 63.98; Claude 3.5 Sonnet 60.21. A tuned 9B open model therefore matched an untuned frontier model as a judge.
  - **Candidates and training:** 21 candidates (7 per generator), beyond which gains were not significant. The selector was trained on ~3.8K BIRD-train samples (LoRA r = 16).

  — [CHASE-SQL](https://arxiv.org/html/2410.01943)
- **XiYan-SQL (BIRD dev 73.34, test 75.63, Spider test 89.65):**
  - **Setup:** 4 generators fine-tuned from Qwen2.5-Coder-32B plus a GPT-4o ICL generator, 10 candidates, and a selection model fine-tuned from Qwen2.5-Coder-7B.
  - **Selection results:** majority voting 70.21; selector with random candidate order 68.19; selector with the proposed reorganized order 73.34.
  - **Standalone judge accuracy:** fine-tuned 7B selector 69.56; GPT-4o 67.47; Gemini-1.5-Pro 66.30; base Qwen2.5-Coder-7B 62.84.
  - **Oracle:** ~82.2% at 10 candidates.
  - **Ablation:** only one SFT generator costs −4.04; only majority voting costs −3.13.

  — [XiYan-SQL](https://arxiv.org/html/2507.04701)
- **Agentar-Scale-SQL (BIRD test 81.67, #1; dev 74.90):**
  - **Ablation:** w/o RL reasoning generator (fine-tuned from OmniSQL-32B) −4.89; w/o ICL generator (Gemini-2.5-Pro / GPT-5) −3.78; w/o tournament selection (majority vote instead) −1.82; w/o iterative refinement −0.52; w/o task understanding −0.45.
  - **Upper bounds:** ICL generator 81.36, reasoning generator 75.88, combined 84.29.
  - **Pool and selector:** 17 candidates (9 ICL + 8 reasoning); gains diminish after ~8 candidates. Selector fine-tuned from Qwen2.5-Coder-32B.
  - **Cost:** 20–630 LLM calls per query, versus CHASE-SQL ≈297 and Contextual-SQL 2,048.

  — [Agentar-Scale-SQL](https://arxiv.org/html/2509.24403)
- **CSC-SQL (Corrective Self-Consistency): SC, then a merge/revision model that takes the top-2 vote groups. BIRD dev, n = 64:**

  | Generator | SC | CSC | Gain |
  |---|---|---|---|
  | Qwen2.5-Coder-7B-Instruct | 64.45 | 68.70 | +4.25 |
  | Qwen2.5-Coder-7B + GRPO | 66.15 | 69.19 | +3.04 |
  | OmniSQL-7B | 67.54 | 69.62 | +2.08 |
  | Qwen2.5-Coder-32B | 68.67 | 70.69 | +2.02 |

  - **Sample-count curve (7B-Instruct, CSC):** n = 4/8/16/32/64 gives 59.63 / 64.28 / 66.41 / 67.54 / 68.70.
  - **Merge group size:** top-2 (k = 2) is best: 67.93, versus 65.38 for k = 1 and 65.97 for k = 3.
  - **BIRD test:** 7B with CSC 71.72; XiYan-32B with CSC 73.67.
  - **Cost on an H800:** 7B-GRPO at n = 4 takes 0.16 h for 1,534 questions (64.91 EX); at n = 64, 1.08 h (69.19 EX), $0.0014 per question.

  — [CSC-SQL, arXiv 2505.13271v2, Jun 2025](https://arxiv.org/html/2505.13271)
- **Reward-SQL (PRM over CTE-decomposed reasoning steps; policy Qwen3-8B; PRM built on Qwen2.5-Coder-7B-Instruct):**
  - **BIRD dev:** greedy 65.9 → PRM@8 68.5 → PRM@32 70.3. Spider test: 81.2 → 83.1 → 85.4.
  - **Selector comparison at N = 8:** SC 66.6, ORM 67.1, PRM 68.7.
  - **Oracle ceiling:** Pass@N rises from 65.9 to 76.1.
  - **Latency (GPU):** 0.8 s at n = 1, 6.3 s at n = 16 (69.6 EX), 12.31 s at n = 32. PRM scoring is 5–20% of latency.

  — [Reward-SQL](https://arxiv.org/html/2505.04671)

### Inferences
- **Training-free, cheap:** for a 7B on limited hardware, CSC-style "vote, then let the same 7B (or a small merge model) adjudicate the top 2 groups" is the most cost-efficient selection scheme documented. It adds one LLM call on top of SC.
- **Biggest ceiling, but needs training:** training a small pairwise selector or ORM (CHASE-style, ~3.8K pairs from BIRD train, LoRA) is feasible and the most powerful option. Training a PRM is more complex.
- Pass@k versus selected accuracy: oracle ceilings of 76–84% against selected 69–75% imply that better selection, not more candidates, is the remaining frontier.

### Gaps
- No source reports a full CHASE/XiYan-style selector pipeline run entirely on ≤7B models end to end.
- Arctic and OmniSQL do not report pass@k.

## 5. Self-correction / refinement with execution feedback; agentic DB exploration

### Takeaway
Execution-feedback fixing of erroring or empty queries is cheap and reliably positive: CHASE-SQL single-generator +0.9 to +3.8; Alpha-SQL SQL revision 1.8 pts; XiYan ~+1%. In pipelines that already vote or select, it adds less: Agentar −0.52 without it, RSL-SQL +0.78 / +0.26. It is cheapest when triggered only on failure, since most queries need no extra call. Full agentic multi-turn exploration (ReFoRCE, Spider-Agent) targets Spider 2.0-scale enterprise schemas. Its benefit for a 7B on BIRD-size DBs is not well documented, and it is expensive on CPU.

### Cited Findings
- **CHASE-SQL single-generator results, without → with query fixer (BIRD dev):** baseline zero-shot CoT 57.75 → 61.58 (+3.83); QP CoT 63.62 → 65.51; DC CoT 63.92 → 65.77; OS CoT 67.09 → 68.02. In the full system, removing the fixer costs −3.78. — [CHASE-SQL](https://arxiv.org/html/2410.01943)
- **Alpha-SQL (Qwen2.5-Coder-7B):** removing SQL Revision (execution-guided correction) costs −1.8 (64.6 → 62.8), the largest single-action effect. — [Alpha-SQL](https://arxiv.org/html/2502.17248)
- **XiYan-SQL:** execution-feedback refinement at inference adds "about 1%" (no table). Self-refine is also one of its training-time auxiliary tasks. — [XiYan-SQL](https://arxiv.org/html/2507.04701)
- **RSL-SQL:** multi-turn self-correction as the final step adds +0.78 (GPT-4o) and +0.26 (DeepSeek). — [RSL-SQL](https://arxiv.org/html/2411.00073)
- **Agentar-Scale-SQL:** w/o iterative refinement −0.52 (74.90 → 74.38); refinement uses 1–51 LLM calls. — [Agentar-Scale-SQL](https://arxiv.org/html/2509.24403)
- **ReFoRCE (Spider 2.0):** combines self-refinement across dialects, majority-vote consensus that defers low-confidence cases, and iterative column exploration guided by execution feedback. It reports 35.83 on Snow and 36.56 on Lite (v5, Jun 2025). — [ReFoRCE](https://arxiv.org/abs/2502.00675)
- **MCTS-SQL (MCTS-guided progressive refinement, Qwen2.5-Coder-1.5B):** removing the MCTS refiner drops BIRD dev from 40.7 to 16.8. Single-shot is 14.7. — [MCTS-SQL, arXiv 2501.16607v3, Nov 2025](https://arxiv.org/html/2501.16607v3)

### Inferences
- **For the GRPO-tuned 7B, a guarded fixer:** re-prompt with the DB error message, or with "returned 0 rows", only when execution fails or comes back empty. This is likely the best accuracy-per-second addition. On CPU it adds ~12 s only for the fraction of queries that fail (inference).
- **Fixer models:** since the model was RL-tuned with execution reward, its own error rate may already be low. Note that a GRPO model trained to emit SQL in one shot may not follow "fix this" prompts well without fixer-style training data (XiYan trains self-refine as an auxiliary task).

### Gaps
- **ReFoRCE small-model claim unverified:** a search snippet said ReFoRCE's workflow lifts Qwen2.5-7B and Arctic-Text2SQL-7B by ">10–20 points", but I could not verify this in the abstract page fetched. The same applies to the per-component ablation and the cost figures (one snippet: ~1.69 calls and 15K tokens per example without column exploration).
- I did not fetch DIN-SQL, MAC-SQL, or Spider-Agent papers.
- No source found on multi-turn agentic tool use (inspect tables, probe queries) specifically for 7B models on BIRD.

## 6. Test-time scaling: sample count, MCTS-based search (MCTS-SQL, Alpha-SQL, SQL-o1)

### Takeaway
Accuracy scales roughly log-linearly with samples and saturates around 8–16 for selected accuracy (CHASE: >21 candidates not significant; Agentar: diminishing after ~8). The oracle ceiling keeps rising with more samples. MCTS methods give large gains for un-tuned or zero-shot small models:
- Alpha-SQL: Qwen2.5-Coder-7B goes from 47.6 to 64.6 on a BIRD subsample (+17.0), and reaches 66.8 on full BIRD dev, zero-shot.
- SQL-o1: Qwen2.5-7B reaches 66.7.
- MCTS-SQL: 1.5B goes from 14.7 to 40.7.

These are all comparisons against weak baselines. A GRPO-tuned 7B already gets ~64–69 greedy (Arctic-R1-7B 68.9 from OmniSQL-7B). MCTS's marginal gain over a strong RL model plus SC is not shown and is likely small relative to its cost (dozens of calls).

### Cited Findings
- **Alpha-SQL (zero-shot, training-free MCTS over 7 actions; N_rollout = 24):**
  - **BIRD dev:** Qwen2.5-Coder-7B 66.8; 14B 68.7; 32B 69.7.
  - **Spider dev:** 7B 84.0; 14B 87.0.
  - **Direct prompting on the 147-question subsample:** Qwen2.5-Coder-7B goes from 47.6 to 64.6 (+17.0); Phi-4 from 43.5 to 60.0.
  - **Compute:** hyperparameters N_expansion = 3, N_reward = 5, N_revision = 10; 8×80 GB GPUs. No latency or call counts are reported.

  — [Alpha-SQL](https://arxiv.org/html/2502.17248)
- **SQL-o1 (MCTS with log-likelihood self-reward, on fine-tuned "cold-start" models):**
  - **BIRD dev:** Qwen2.5-7B 66.7; Llama3-8B 63.4; Qwen2.5-14B 73.1 (Appendix G; Table 11 says 72.8, which conflicts).
  - **Ablation, Llama3-8B:** w/o MCTS, BIRD drops 63.4 → 52.0 and Spider 87.4 → 79.8.
  - **Rollouts:** 8 on BIRD.
  - **Cost and latency:** 9,683 tokens per query for Qwen2.5-7B (15,778 for 14B). Average latency 4.32 s at pruning λ = 0.9 versus 10.78 s with no pruning, on GPU.
  - Note that SQL-o1 uses general Qwen2.5-7B, not the Coder model.

  — [SQL-o1, arXiv 2502.11741v3, May 2025](https://arxiv.org/html/2502.11741v3)
- **MCTS-SQL:**
  - **BIRD dev:** Qwen-Coder 1.5B 40.69, 3B 46.71, 7B 53.61; GPT-4o 69.40; Gemini-2.5-Pro 72.91.
  - **Latency (1.5B):** single-shot 0.63 s and 197 tokens; with prefix cache 2.84 s and 864 tokens; without cache 6.12 s.
  - **Rollouts:** 5 versus 7 makes no difference (40.69 vs 40.64).
  - Its 7B result (53.61) is well below SFT/RL 7B models.

  — [MCTS-SQL](https://arxiv.org/html/2501.16607v3)
- **CSC-SQL scaling, Qwen2.5-Coder-7B-Instruct with CSC, BIRD dev:** n = 4 gives 59.63; n = 8, 64.28; n = 16, 66.41; n = 32, 67.54; n = 64, 68.70. — [CSC-SQL](https://arxiv.org/html/2505.13271)
- **Reward-SQL PRM scaling, Qwen3-8B, BIRD dev:** greedy 65.9 → @8 68.5 → @16 69.6 → @32 70.3. — [Reward-SQL](https://arxiv.org/html/2505.04671)

### Inferences
- **Rough doubling rule:** for small models, doubling samples yields diminishing gains of about +1 to +2 per doubling between n = 8 and 64 (CSC: +2.1, +1.1, +1.2), so n ≈ 8–16 is the efficient region.
- **MCTS fit:** MCTS is best seen as a way to get a zero-shot or base model to RL-tuned levels without training. The user already has an RL-tuned model, so MCTS is low priority, especially on CPU, where ~10K tokens per query would take minutes.

### Gaps
- I found no study of MCTS on top of an already-GRPO-tuned text-to-SQL 7B.
- Alpha-SQL's rollout-scaling figure (Fig. 5) has no numbers in the text.

## 7. Query decomposition, few-shot example retrieval, question rewriting

### Takeaway
Few-shot example retrieval is the largest single prompting gain for frontier prompting pipelines: RSL-SQL +9.97 (GPT-4o) and +12.52 (DeepSeek); XiYan GPT-4o 58.47 → 62.65; CHASE's online-synthetic few-shot is the best generator. Decomposition CoT helps prompting-based systems (CHASE DC/QP: about +6 over plain CoT). Question rephrasing adds little (Alpha-SQL −0.7 when removed). For a model that was SFT + GRPO-trained without few-shot examples, these gains are mostly already absorbed by training. Few-shot prompts also lengthen CPU prompt processing. Value for the user's setup is likely low, except as a source of candidate diversity.

### Cited Findings
- **CHASE-SQL single-generator BIRD dev without the fixer:** zero-shot CoT 57.75; query-plan CoT 63.62; divide-and-conquer CoT 63.92; online-synthetic few-shot 67.09. In the full system, removing DC costs −1.24, OS −0.85, QP −0.65. — [CHASE-SQL](https://arxiv.org/html/2410.01943)
- **RSL-SQL BIRD dev:** few-shot examples add +9.97 (GPT-4o, 48.70 → 58.67) and +12.52 (DeepSeek). — [RSL-SQL](https://arxiv.org/html/2411.00073)
- **XiYan-SQL BIRD dev:** GPT-4o zero-shot 58.47 versus few-shot 62.65. Fine-tuned Qwen2.5-Coder-7B: 50.39 (base) → 56.06 (SFT) → 60.10 (SFT + multi-task). — [XiYan-SQL](https://arxiv.org/html/2507.04701)
- **Alpha-SQL (Qwen2.5-Coder-7B):** removing question rephrasing −0.7; removing column function identification −0.6. — [Alpha-SQL](https://arxiv.org/html/2502.17248)
- **Agentar-Scale-SQL:** removing the ICL generator (few-shot prompted Gemini-2.5-Pro / GPT-5) costs −3.78. Its oracle ceiling (81.36) exceeds the RL generator's (75.88), so ICL mainly adds diversity. — [Agentar-Scale-SQL](https://arxiv.org/html/2509.24403)

### Inferences
- For multi-candidate pipelines, mixing generation styles (DC, QP, few-shot) raises the oracle ceiling more than sampling one style at higher temperature (CHASE, Agentar). With a single 7B, prompt-style diversity could be a cheap diversity source for voting (inference).

### Gaps
- Ambiguity handling and question-clarification techniques were not covered by the sources I fetched.
- No source isolates few-shot gains for an RL-tuned 7B.

## 8. Cost / latency and best gain per unit cost (synthesis for a CPU-deployed GRPO 7B)

### Takeaway
Ranked by expected gain per unit cost for this setup (GRPO-tuned Qwen2.5-Coder-7B, CPU, ~12 s per SQL-only call). The estimates are inferences from the cited numbers.

1. **Execution-guarded fixer** (re-prompt only on error or empty result). ~+0.5–2 EX; extra cost only on failing queries.
2. **Value retrieval and sample values in the prompt**, matching the training format. ~+0.4 for RL models, up to ~+3 for prompting pipelines. No extra LLM calls; adds prompt tokens.
3. **Small-N execution majority voting** (N = 4–8) with a shared-prompt KV cache and batched decoding. ~+1–2 for an RL-tuned 7B; ≤N× decode cost.
4. **CSC-style top-2 merge adjudication.** +2–3 over SC, one extra call.
5. **Recall-oriented schema filter, only for large DBs.** Mostly a latency saver; ±1 EX.
6. **Trained selector or reward model.** +2–4 over SC; needs training and N+ calls.
7. **MCTS or agentic exploration** (tens of calls, ~10K tokens). Low value on CPU for an already-RL-tuned model.

Separately, avoid full-CoT at inference on CPU unless it is measured to help: 422 s versus 12 s is a 35× cost. Sampling 8 SQL-only answers plus voting costs far less than one CoT answer.

### Cited Findings
- **LLM calls per query:** Agentar-Scale-SQL 20–630; CHASE-SQL ≈297; Contextual-SQL 2,048. — [Agentar-Scale-SQL](https://arxiv.org/html/2509.24403)
- **SQL-o1 cost:** 9,683 tokens per query for a 7B; 4.32 s average on GPU with pruning. — [SQL-o1](https://arxiv.org/html/2502.11741v3)
- **MCTS-SQL (1.5B):** single-shot 0.63 s / 197 tokens versus MCTS 2.84 s / 864 tokens with prefix caching, a 53% time reduction from the cache. — [MCTS-SQL](https://arxiv.org/html/2501.16607v3)
- **Reward-SQL (GPU):** PRM best-of-N latency 0.8 s at n = 1, 6.3 s at n = 16, 12.31 s at n = 32. — [Reward-SQL](https://arxiv.org/html/2505.04671)
- **CSC-SQL (H800):** 7B-GRPO over 1,534 questions takes 0.16 h at n = 4 (64.91 EX) and 1.08 h at n = 64 (69.19 EX). The merge step adds only 0.06–0.11 h. — [CSC-SQL](https://arxiv.org/html/2505.13271)
- **RSL-SQL dollar cost over BIRD dev:** $3.27 with DeepSeek versus $62.06 with GPT-4o, against $182.56 for E-SQL (GPT-4o). — [RSL-SQL](https://arxiv.org/html/2411.00073)
- **Small-model reference points, BIRD dev single model greedy:**
  - Arctic-Text2SQL-R1-7B 68.9 (test 68.5); 14B 70.1; 32B 70.5.
  - OmniSQL-7B 63.9.
  - XiYan SFT + multi-task Qwen2.5-Coder-7B 60.10.

  — [Arctic-Text2SQL-R1](https://arxiv.org/html/2505.20315); [OmniSQL](https://arxiv.org/html/2503.02240); [XiYan-SQL](https://arxiv.org/html/2507.04701)
- **Frontier vs open:** SOTA BIRD test results (Agentar 81.67, XiYan 75.63, CHASE 73.0) rely on frontier models (Gemini-2.5-Pro, GPT-5, GPT-4o, Gemini-1.5-Pro) for at least some components. The best fully open small-model results are about 69–72 on BIRD test: CSC-SQL 7B 71.72; Arctic-R1-32B 71.83. — [Agentar-Scale-SQL](https://arxiv.org/html/2509.24403); [CSC-SQL](https://arxiv.org/html/2505.13271); [Arctic-Text2SQL-R1](https://arxiv.org/html/2505.20315)

### Inferences
- **Practical ceiling:** a fully open 7B with SC + CSC reaches ~69 on BIRD dev and 71.7 on BIRD test (CSC-SQL, GPU, n = 64). On CPU, n = 4–8 is realistic: CSC 7B at n = 8 is 64.28 from the un-tuned instruct model, and 64.91 at n = 4 from the GRPO model.
- **Expected gain for this model:** if the GRPO model is currently around 60–65 greedy on BIRD dev, realistic CPU-feasible additions (fixer, values, N = 4–8 voting, top-2 merge) plausibly total about +2–5 EX. Approaching frontier-pipeline levels would require trained selectors and much more compute. This is an inference combining the Arctic, OmniSQL, CSC, and CHASE numbers, not a measured result for this exact model.
- **Quantization caveat:** all published numbers are FP16/BF16 on GPU. Q4_K_M quantization may change sample diversity and greedy accuracy. No source quantifies this for text-to-SQL.

### Gaps
- No sources report CPU or GGUF-quantized text-to-SQL inference benchmarks, or the effect of quantization on SC gains.
- No source gives per-query wall-clock latency for CHASE-SQL, XiYan-SQL, or Alpha-SQL.
- I did not survey 2025–2026 text-to-SQL survey papers or the live BIRD / Spider 2.0 leaderboards directly (tool budget). Leaderboard positions after Dec 2025 are unverified.
