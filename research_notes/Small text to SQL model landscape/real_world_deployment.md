# Text-to-SQL on Real-World / Enterprise Databases: The Benchmark-to-Production Gap (focus: small efficient models)

Context: a Qwen2.5-Coder-7B model trained with SFT + GRPO on BIRD/Spider train (SQLite only), served on CPU via llama.cpp + FastAPI. Research date: 2026-12-08. Items marked "[not fetched this session]" are well-known primary sources cited from background knowledge, without a live fetch to check them. Treat them as lower-confidence than the rest.

---

## 1. How large is the drop from BIRD/Spider 1.0 to enterprise-style benchmarks, and why?

### Takeaway
The drop is very large. The same frontier model scores about 91% on Spider 1.0 and 73% on BIRD, but about 21–24% on Spider 2.0 (original Nov 2024 results). Real private-warehouse benchmarks (BEAVER) and interactive benchmarks (BIRD-Interact) put frontier models at roughly 9–17%. Base Qwen2.5-Coder-scale models get about 5% on Spider 2.0-Lite/Snow, and the best SQLite-trained 7B RL models (Arctic-Text2SQL-R1-7B, OmniSQL-7B) get about 13–16% even on the SQLite-only Spider2.0 subset. The main causes are schema scale (hundreds to 1,000+ columns), long multi-step SQL, dialect-specific functions, nested columns, and reliance on external documentation.

### Cited Findings
**Spider 2.0 (ICLR 2025 Oral; arXiv v1 12 Nov 2024, v2 17 Mar 2025)**
- 632 real-world workflow problems. Databases often have more than 1,000 columns and run on BigQuery, Snowflake, and others. o1-preview (code-agent framework) scores 21.3% on Spider 2.0, against 91.2% on Spider 1.0 and 73.0% on BIRD — [Spider 2.0 abstract](https://arxiv.org/abs/2411.07763)
- Average columns per database: 743.5 for Spider 2.0 (Lite 803.6, Snow 812.1), against 27.1 for Spider 1.0 and 54.2 for BIRD. Average gold-SQL length: 148.3 tokens for Spider 2.0 (Snow 161.8), against 18.5 for Spider 1.0 and 30.9 for BIRD. About 7.1 functions per SQL — [Spider 2.0 paper, Table 2](https://arxiv.org/html/2411.07763v2) (the paper is internally inconsistent, also giving 812 average columns in the intro)
- Dialect mix of the 632 tasks: BigQuery 214 (33.9%), Snowflake 198 (31.3%), SQLite 135 (21.4%), DuckDB 68 (10.8%), Postgres 10, ClickHouse 7. DBT project tasks: 78 — [Spider 2.0 paper](https://arxiv.org/html/2411.07763v2)
- Spider 2.0-Lite execution accuracy: o3-mini 23.40%, o1-preview 23.22%, Claude-3.5-Sonnet 15.54%, GPT-4o 13.16%, Qwen2.5-Coder 5.30% (size not stated on page). Spider 2.0-Snow: o1-preview 23.77%, GPT-4o 12.98%, Qwen2.5-Coder 5.48% — [Spider 2.0 paper](https://arxiv.org/html/2411.07763v2)
- Classic text-to-SQL pipelines collapse on Spider 2.0-Lite: DIN-SQL+GPT-4o 1.46%, DAIL-SQL+GPT-4o 5.68%, CHESS+GPT-4o 3.84%, fine-tuned CodeS-15B 0.73%. The best method on Snow reaches 2.20% — [Spider 2.0 paper](https://arxiv.org/html/2411.07763v2)
- Error analysis of 300 failures: erroneous data analysis 35.5% (intricate query planning 17.7%, **dialect function usage 10.3%**, advanced calculation 7.5%), wrong schema linking 27.6% (column 16.6%, table 10.1%), JOIN errors 8.3% — [Spider 2.0 paper](https://arxiv.org/html/2411.07763v2)
- Task characteristics that hurt: success is 10.34% with **nested columns** against 27.38% without, and 11.54% when **external documents** are needed against 26.64% without — [Spider 2.0 paper](https://arxiv.org/html/2411.07763v2)
- Current leaderboard (undated entries, fetched Dec 2026). Spider 2.0-Snow (547 Snowflake examples) top: Genloop Sentinel Agent v2 Pro 96.70, QUVI-3 + Gemini-3-pro-preview 94.15. Spider 2.0-Lite (547 examples: BigQuery 214, Snowflake 198, SQLite 135) top: Tianqiong Data Agent + GLM 5.2 76.23. Spider 2.0-DBT (68 DuckDB examples) top: SignalPilot Agent 65.6. **Small open models are far behind:** Spider-Agent + QwQ-32B gets 8.96 (Snow) / 11.33 (Lite), Spider-Agent + Qwen2.5-Coder-32B-Instruct gets 5.48 / 5.85, and no 7B entries are listed — [Spider 2.0 leaderboard](https://spider2-sql.github.io/). Caution: the very high Snow scores come from heavily engineered agent systems with frontier LLMs. I could not check the methodology or whether those entries are contamination-free.

**SQLite-trained small models on Spider2.0-SQLite and robustness sets** (Arctic-Text2SQL-R1, arXiv 2505.20315, ACL Findings 2026)
| Model | BIRD-dev | Spider-test | Spider2.0-SQLite | Spider-DK | EHRSQL | ScienceBenchmark |
|---|---|---|---|---|---|---|
| Arctic-Text2SQL-R1-7B | 68.9 | 88.8 | 15.6 | 81.5 | 36.7 | 51.8 |
| OmniSQL-7B | 63.9 | 87.9 | 13.3 | 76.1 | 34.9 | 50.2 |
| Qwen2.5-Coder-7B-Instruct | 50.9 | 82.2 | 4.4 | 67.5 | 24.3 | 45.2 |
| Arctic-Text2SQL-R1-32B | 70.5 | 88.7 | 16.3 | 80.6 | 40.1 | 60.9 |
| GPT-4o | 61.9 | 83.2 | 17.0 | 72.9 | 44.9 | 55.5 |
— [Arctic-Text2SQL-R1 paper, Table 7](https://arxiv.org/html/2505.20315v2)
- So a best-in-class 7B RL model loses about 53 points going from BIRD-dev (68.9) to Spider2.0-SQLite (15.6), on the same dialect. It also loses about 32 points on EHRSQL, a domain-specific medical DB — [Arctic-Text2SQL-R1](https://arxiv.org/html/2505.20315v2)

**BEAVER (enterprise data warehouses; arXiv 2409.02038)**
- Built from real private data warehouses, with questions paired to SQL from actual query logs. v1 had 93 queries across two warehouses. GPT-4o and Llama3.1-70B-Instruct scored close to 0% end-to-end execution accuracy — [BEAVER v1](https://arxiv.org/html/2409.02038v1); [BEAVER v2](https://arxiv.org/html/2409.02038v2)
- Revised version: agentic frameworks with GPT-5.2 reach only 10.8% execution accuracy, rising to 30.1% when oracle subtask annotations are given as hints — [BEAVER PDF](https://arxiv.org/pdf/2409.02038). Dataset size varies by version (one 2026 paper cites 209 questions over 463 tables) — [Schema-Free Text-to-SQL, arXiv 2610.33946](https://arxiv.org/pdf/2610.33946)

**BIRD-Interact (ICLR 2026 Oral; arXiv 2510.05318), built on LiveSQLBench**
- GPT-5 completes only 8.67% of tasks in the conversational (c-Interact) setting and 17.00% in the agentic (a-Interact) setting. Full set: 600 tasks unfolding into up to 11,796 interactions. Lite set: 300 tasks. A sub-task counts as correct only if the SQL passes all of its test cases — [BIRD-Interact paper](https://arxiv.org/html/2510.05318); [project page](https://bird-interact.github.io/)
- The databases and tasks are "live" and continuously updated through LiveSQLBench, which is meant to limit contamination — [bird-interact.github.io](https://bird-interact.github.io/)

**Robustness: Dr.Spider (ICLR 2023)**
- 17 perturbation test sets (3 DB, 9 NLQ, 5 SQL), with 15K before/after pairs. The strongest model (Picard) drops 14.0% overall and 50.7% on the hardest perturbation (DB content-equivalence). Codex with in-context learning was more robust than fine-tuned models to DB and SQL perturbations — [Dr.Spider](https://arxiv.org/abs/2301.08881); [ICLR slides](https://ICLR.cc/media/iclr-2023/Slides/11467.pdf)

**Real enterprise systems as a sanity check**
- LinkedIn's internal SQL Bot: expert review found 53% of responses correct or close to correct on an internal benchmark (KDD'25 workshop paper, Jul 2025) — [arXiv 2507.14372](https://arxiv.org/abs/2507.14372)

### Inferences
- The user's model is almost certainly in the Qwen2.5-Coder-7B / OmniSQL-7B / Arctic-R1-7B band: about 60–69 on BIRD-dev but only about 4–16 on Spider2.0-SQLite. On Snowflake/BigQuery-style enterprise warehouses, expect single-digit accuracy without schema retrieval, docs, and dialect adaptation.
- Most of the gap is **context** (schema linking across ~800 columns, external docs, business definitions) and **planning** (148-token SQL against 30), not SQL syntax. That suggests investing in retrieval and context over more BIRD-style RL.
- Execution accuracy on single-turn, fully specified questions overstates production readiness. Interactive benchmarks (BIRD-Interact) cut frontier success by another 2–5x.

### Gaps
- I did not retrieve per-model LiveSQLBench numbers, Spider-Realistic/Syn numbers for current 7B models, or AmbiQT/AMBROSIA accuracy figures for small models.
- I did not check the methodology behind the very high (above 90) Spider 2.0-Snow leaderboard entries.

---

## 2. Dialect generalization: SQLite-trained models on other dialects

### Takeaway
The leading open small text-to-SQL models (OmniSQL, Arctic-Text2SQL-R1) are trained and evaluated almost only on SQLite. Their generalization is reported only on Spider2.0-SQLite, not on BigQuery/Snowflake/Postgres. Dialect function misuse alone causes about 10% of Spider 2.0 failures. Fixes include dialect-specific training data, documentation retrieval, transpiling with a parser, and validating with dry runs.

### Cited Findings
- The OmniSQL model card says it "currently supports only SQLite" because SynSQL-2.5M (2.5M samples, 16K+ synthetic DBs, with CoT) was synthesized in the SQLite dialect. It warns of limited performance in multi-dialect settings and suggests synthesizing new data with its framework and fine-tuning further — [OmniSQL-7B model card](https://huggingface.co/seeklhy/OmniSQL-7B); [OmniSQL paper, VLDB 2025](https://arxiv.org/html/2503.02240v2)
- Arctic-Text2SQL-R1 reports no non-SQLite dialect results. Its Spider2.0 column is the SQLite variant only — [Arctic-Text2SQL-R1](https://arxiv.org/html/2505.20315v2)
- Dialect function usage accounts for 10.3% of sampled Spider 2.0 errors — [Spider 2.0](https://arxiv.org/html/2411.07763v2)
- Google Cloud names dialect differences as one of the three core text-to-SQL problems (with business context and user intent). Its example is BigQuery `EXTRACT(MONTH FROM ts)` against MySQL `MONTH()`. Google uses different Gemini versions for different SQL tasks and sometimes fine-tunes for a specific dialect (May 2025) — [Google Cloud: Techniques for improving text-to-SQL](https://cloud.google.com/blog/products/databases/techniques-for-improving-text-to-sql)
- Google's Databricks-to-BigQuery translation pipeline uses retrieval-augmented prompts and validates output with BigQuery **dry runs** — [Google Cloud blog](https://cloud.google.com/blog/products/data-analytics/automate-sql-translation-databricks-to-bigquery-with-gemini)
- SQLGlot is an open-source Python SQL parser and transpiler that supports 20+ dialects (including SQLite, Postgres, Snowflake, BigQuery, DuckDB, T-SQL) and can parse, validate, and transpile between them — [sqlglot GitHub](https://github.com/tobymao/sqlglot) [not fetched this session]

### Inferences
- A practical path for a SQLite-trained 7B model: (a) for core SELECT/JOIN/GROUP BY logic, generate SQLite-style SQL and transpile with `sqlglot.transpile(sql, read="sqlite", write=<target>)`; (b) for dialect-only features (Snowflake `FLATTEN`/`VARIANT` paths, BigQuery `UNNEST`/`STRUCT`, Postgres JSONB operators, date functions), add dialect-specific SFT/RL data. Generating it means re-running an OmniSQL-style synthesis pipeline against target-dialect engines (DuckDB and Postgres are free to run locally), or transpiling existing SQLite training SQL and checking it by execution; (c) inject short dialect "cheat sheets" or retrieved function docs into the prompt.
- Transpilation cannot add knowledge of nested/JSON columns or warehouse-specific functions the model never saw, so it covers only part of the dialect gap.

### Gaps
- I found no published, controlled study of SQLite-trained 7B models evaluated directly on Postgres/Snowflake/BigQuery versions of the same questions. I also found no measured accuracy gain from SQLGlot transpilation specifically. The user would need to measure both.

---

## 3. Large schema handling in practice

### Takeaway
Every production system narrows the schema before generation, through domain workspaces, table retrieval, column pruning, and curated metadata or semantic layers. They also retrieve example SQL from query logs. Curated semantic metadata is the largest reported accuracy lever (Snowflake reports 57% to 78% on BIRD from adding a semantic model).

### Cited Findings
- **Uber QueryGPT** (Sep 2024): about 1.2M interactive queries per month on Uber's platform. Large tables reach 200+ columns and 40–60K tokens, so three such tables exceeded a 32K context. Even with GPT-4 Turbo (128K), some requests hit limits. The architecture uses: **workspaces** (curated tables + SQL samples per business domain, 12 system workspaces); an **intent agent** that maps the question to workspaces; a **table agent** whose chosen tables the user confirms or edits, because early table picks were often wrong; and a **column-prune agent** that cuts irrelevant columns to reduce tokens, cost, and latency. The first version retrieved 3 tables + 7 SQL samples from 7 Tier-1 tables and 20 queries — [Uber Engineering: QueryGPT](https://www.uber.com/blog/query-gpt)
- **LinkedIn SQL Bot**: a knowledge graph indexes DB metadata, historical query logs, wikis, and code. Clustering finds relevant tables per team or product area. The agent retrieves and ranks context, writes the query, and auto-corrects hallucinated names and syntax errors — [arXiv 2507.14372](https://arxiv.org/abs/2507.14372)
- **Pinterest** (Querybook): RAG-based table retrieval evaluated on offline data from past table searches. Only top-tier tables are indexed, to steer toward high-quality datasets — [Pinterest Engineering](https://medium.com/pinterest-engineering/how-we-built-text-to-sql-at-pinterest-30bad30dabff) (page returned 403. Details come from the search snippet and the [ZenML LLMOps summary](https://www.zenml.io/llmops-database/natural-language-to-sql-query-generation-at-scale))
- **Snowflake Cortex Analyst**: the semantic model is credited with "90%+" SQL accuracy on real-world use cases (vendor-reported, internal dataset). Adding a semantic model reportedly lifts the same LLM on BIRD from 57% to 78% — [Snowflake engineering blog: agentic semantic model improvement](https://www.snowflake.com/en/blog/engineering/agentic-semantic-model-text-to-sql/); [Atlan summary (secondary)](https://atlan.com/know/snowflake/cortex-analyst-vs-text-to-sql/). The primary Cortex Analyst accuracy post returned 403, so these numbers come from search snippets.
- **Google BigQuery NL2SQL** (Nov 2024): vector search over stored question–SQL pairs retrieves few-shot examples, which go into the prompt with the schema — [Google Cloud blog](https://cloud.google.com/blog/products/data-analytics/nl2sql-with-bigquery-and-gemini). Google's AlloyDB guidance: better table and column descriptions raise the chance of choosing the right tables and columns — [Google Cloud: AlloyDB AI text-to-SQL accuracy](https://cloud.google.com/blog/products/databases/optimizing-alloydb-ai-text-to-sql-accuracy)
- Commentary contrasts Cortex Analyst, which depends on the quality of a curated YAML semantic model, with Databricks Genie, which depends on Unity Catalog metadata quality plus instructions and example queries — [colrows comparison (secondary)](https://colrows.com/blogs/cortex-analyst-vs-genie/)
- 2026 research continues on learning schema structure from query logs ("Schema-Free Text-to-SQL") and on optimizing "context artifacts" for enterprise text-to-SQL — [arXiv 2610.33946](https://arxiv.org/pdf/2610.33946); [arXiv 2608.22830](https://arxiv.org/pdf/2608.22830) (abstracts only, not read in full)

### Inferences
- A 7B model on CPU cannot afford 40–60K-token schema prompts: prefill latency on CPU grows with prompt length. So schema retrieval and column pruning matter even more for this deployment than for GPT-4-class APIs. A small embedding retriever (tables, then columns) plus value/description retrieval should sit in front of the model. The prompt should stay at a few thousand tokens.
- Training should include **retrieved, partially noisy schemas** (extra distractor tables, missing descriptions) rather than only gold BIRD schemas, so the model is robust to imperfect retrieval.

### Gaps
- I found no published Databricks Genie accuracy number (Databricks docs describe Genie as nondeterministic). Pinterest's quantitative numbers (task speedup, acceptance rate, retrieval hit rate) could not be fetched (403).

---

## 4. Ambiguity, clarification, abstention, and multi-turn interaction

### Takeaway
Real questions are often ambiguous or unanswerable. Models tend to commit silently to one reading, and interactive or ambiguity-aware evaluation shows very low success even for frontier models. Production systems handle this with clarification turns, user confirmation of intermediate choices (tables), and follow-up chat.

### Cited Findings
- AMBROSIA (NeurIPS 2024 D&B) covers scope, attachment, and vagueness ambiguity. Even advanced models struggle to identify ambiguity, often give only one interpretation, and are biased toward particular ambiguity types — [AMBROSIA](https://arxiv.org/abs/2406.19073)
- AmbiQT (Bhaskar et al., 2023) has 3,000+ examples, each with two valid SQLs. Systems should return all valid alternatives in their top-k. The paper proposes LogicalBeam decoding — [AmbiQT](https://arxiv.org/pdf/2310.13659)
- SQUAB (EMNLP 2025) auto-generates ambiguous **and unanswerable** test cases. It argues prior benchmarks focus on column vagueness and overlook unanswerable queries — [SQUAB](https://iris.polito.it/retrieve/984318a7-8cfe-4c86-ba23-9ef130008994/2025.emnlp-main.906.pdf). CLARITY (2026) covers ambiguity and unanswerability in single- and multi-turn NL2SQL and checks whether systems localize the schema elements that cause the uncertainty — [arXiv 2604.22313](https://arxiv.org/html/2604.22313)
- AmbiSQL (Aug 2025) proposes interactive ambiguity detection and resolution for text-to-SQL — [arXiv 2508.15276](https://arxiv.org/html/2508.15276v1)
- BIRD-Interact tests ambiguity resolution plus follow-up questions, with a user simulator. GPT-5 scores 8.67% conversational and 17% agentic — [BIRD-Interact](https://arxiv.org/html/2510.05318)
- In industry, Uber added user confirmation of selected tables, a chat mode for iteration, and a "prompt enhancer" for short, typo-filled questions — [Uber QueryGPT](https://www.uber.com/blog/query-gpt). LinkedIn's results UI is designed to encourage follow-up questions, and interactive clarification helps users refine answers — [arXiv 2507.14372](https://arxiv.org/abs/2507.14372)

### Inferences
- For a 7B model, a cheap, workable design is: (1) train a short "clarify / abstain / answer" decision, e.g. emit a special token or a JSON field, using synthetic ambiguous and unanswerable data (AMBROSIA/SQUAB-style); (2) use sampling self-consistency (agreement among N executed candidates) as an uncertainty signal for abstention or for showing alternatives; (3) show the selected tables and assumptions to the user, as Uber does.

### Gaps
- I found no quantitative abstention or calibration results for ≤8B text-to-SQL models. I did not retrieve CoSQL/SParC-era multi-turn numbers for current small models.

---

## 5. Safety and governance

### Takeaway
LLM-generated SQL is an injection surface, both directly through user prompts and indirectly through poisoned database rows. Prompt hardening alone is fragile. Defenses have to be enforced in layers: database permissions (read-only role), parse-and-rewrite of SQL (allow only SELECT, add LIMIT), auxiliary validation, and execution guards (timeouts, cost limits).

### Cited Findings
- P2SQL (Pedro et al., ICSE 2025): LLM-integrated apps (LangChain-style) are "highly susceptible" to prompt-to-SQL injection across 7 LLMs. Attacks can be direct, via the chatbot, or **indirect, by poisoning DB records** that the LLM later reads. Defenses: DB permission hardening, SQL query rewriting, auxiliary LLM-based validation, and in-prompt data preloading. Manually hardening prompts proved "exceedingly fragile" — [arXiv 2308.01990](https://arxiv.org/abs/2308.01990v2); [ICSE 2025 paper](https://syssec.dpss.inesc-id.pt/papers/pedro_icse25.pdf)
- A 2026 paper proposes multi-layer detection of LLM-mediated SQL injection (prompt injection, obfuscated payloads, context manipulation) — [arXiv 2605.10176](https://arxiv.org/pdf/2605.10176) (abstract only)
- Uber plans a validation agent because hallucinated tables and columns remain unsolved — [Uber QueryGPT](https://www.uber.com/blog/query-gpt). Google validates generated SQL with BigQuery dry runs, which also return the bytes that would be scanned — [Google Cloud blog](https://cloud.google.com/blog/products/data-analytics/automate-sql-translation-databricks-to-bigquery-with-gemini)
- Arctic-Text2SQL-R1 dropped training queries that took over 5 s to execute, a reminder that generated SQL can be expensive — [Arctic-Text2SQL-R1](https://arxiv.org/html/2505.20315v2)

### Inferences
- A concrete guard stack for the FastAPI service:
  1. Connect as a read-only DB role with row-level and column-level permissions, and exclude PII columns from the schema shown to the model.
  2. Parse with sqlglot. Reject anything that is not a single SELECT/WITH statement. Reject unknown tables and columns against the allowed schema, which catches hallucinations. Inject `LIMIT`.
  3. Set a statement timeout, plus EXPLAIN-based or dry-run cost limits.
  4. Treat DB values that go back into prompts (multi-turn, value retrieval) as untrusted data.
  5. Log all queries for audit and evaluation.

### Gaps
- I found no quantitative benchmark of how often small text-to-SQL models emit unsafe SQL under adversarial prompts. PII-specific guidance came from inference, not sources.

---

## 6. Evaluation for production

### Takeaway
Execution accuracy on public benchmarks is a weak proxy. Production teams build golden sets from their own query logs, score components separately (intent, table selection, execution success, non-empty results, similarity to golden SQL), use human or expert review, and track metrics over time with tolerance for run-to-run noise.

### Cited Findings
- Uber's evaluation uses a golden set of real QueryGPT-log questions, each with manually verified intent, schema, and golden SQL. It has two flows: "Vanilla" (end-to-end) and "Decoupled" (human-provided intent and tables, to isolate components). Signals: intent accuracy, table-overlap score (0–1), whether the query runs, whether it returns rows, and an LLM-judged similarity to the golden SQL (0–1). Run-to-run variation of about 5% is not treated as significant — [Uber QueryGPT](https://www.uber.com/blog/query-gpt)
- LinkedIn scored its system by expert review (53% correct or close to correct) and used ablations to rank knowledge-graph components — [arXiv 2507.14372](https://arxiv.org/abs/2507.14372)
- BIRD-Interact counts a sub-task as correct only if it passes all of its test cases, a test-suite style metric — [BIRD-Interact](https://arxiv.org/html/2510.05318)
- Many BIRD and Spider gold queries return empty results, which gives uninformative execution-match signals. Training only on BIRD inflated BIRD-dev but lowered the cross-benchmark average by 1.4 points, so the authors recommend multi-dataset evaluation — [Arctic-Text2SQL-R1](https://arxiv.org/html/2505.20315v2)
- Test-suite accuracy (Zhong et al., EMNLP 2020) runs predicted and gold SQL on many distilled DB variants, to reduce false positives from coincidental result matches — [arXiv 2010.02840](https://arxiv.org/abs/2010.02840) [not fetched this session]

### Inferences
- For this project: build an evaluation harness with (a) BIRD-dev and Spider-test for regression only; (b) Spider2.0-SQLite / Spider2.0-Lite, Spider-DK/Syn/Realistic, and EHRSQL for generalization; (c) a held-out "own database" set of 100–300 real questions with golden SQL, scored by execution match plus Uber-style component metrics; (d) a small ambiguous/unanswerable slice to measure abstention.

### Gaps
- I did not retrieve published agreement rates between LLM-as-judge and human judges for SQL correctness.

---

## 7. Industry systems: architectures, lessons, numbers

### Takeaway
Industry systems are compound pipelines (intent routing, then schema/table retrieval, then column pruning, then generation with retrieved examples and docs, then validation and self-correction, then a UI for confirmation and follow-up) built on curated metadata. Reported accuracy is about 50–90% depending on curation, far below benchmark-implied numbers for uncurated warehouses. Integration into existing tools drives adoption.

### Cited Findings
- **Uber QueryGPT**: started at a May 2023 hackathon and went through 20+ iterations. Limited release: about 300 daily active users, and 78% said it saved time. Goal: cut query authoring from about 10 minutes to about 3. Key lessons: LLMs work best as narrow classifiers (intent, table, and column-prune agents); hallucinations remain unsolved; user prompts vary widely in quality; users expect queries to "just work" — [Uber Engineering](https://www.uber.com/blog/query-gpt); [ZenML summary](https://www.zenml.io/llmops-database/natural-language-to-sql-query-generation-at-scale)
- **LinkedIn SQL Bot** (on the DARWIN platform, LangChain/LangGraph multi-agent): 300+ weekly users. 53% of answers correct or close to correct by expert review. Adoption reportedly rose 5–10x after integrating into DARWIN instead of a standalone chatbot — [arXiv 2507.14372](https://arxiv.org/abs/2507.14372); integration claim via [ZenML LLMOps database](https://www.zenml.io/llmops-database/building-a-production-text-to-sql-assistant-with-multi-agent-architecture) (secondary)
- **Pinterest** Querybook text-to-SQL: started simple, then added RAG table retrieval over top-tier tables, evaluated on past table-search data — [Pinterest Engineering](https://medium.com/pinterest-engineering/how-we-built-text-to-sql-at-pinterest-30bad30dabff) (403. Snippet only)
- **Snowflake**: Cortex Analyst is driven by a semantic model ("90%+" vendor-reported). Arctic-Text2SQL-R1 (May 2025) uses GRPO with a simple execution-correctness reward: 7B gets 68.5% BIRD test / 68.9% dev, matching ExCoT-70B. 14B passes 70%. 32B gets 71.83% test, #1 on BIRD as of 20 May 2025. GRPO beat PPO, online RL beat batch RL, and starting from a stronger SFT checkpoint (OmniSQL) helped — [Snowflake blog](https://www.snowflake.com/en/blog/engineering/arctic-text2sql-r1-sql-generation-benchmark/); [arXiv 2505.20315](https://arxiv.org/html/2505.20315v2)
- **Google Cloud** (Gemini in BigQuery/AlloyDB): business context, intent understanding, and dialects are the core problems. Mitigations are few-shot example retrieval, table and column descriptions, multiple specialized Gemini versions, and dialect fine-tuning — [Google Cloud blog](https://cloud.google.com/blog/products/databases/techniques-for-improving-text-to-sql); [How to get Gemini to deeply understand your database (Nov 2025)](https://cloud.google.com/blog/products/databases/how-to-get-gemini-to-deeply-understand-your-database/)
- **Databricks**: Mosaic/Genie published SQL-reasoning research (arXiv 2509.21459). Results not retrieved — [arXiv 2509.21459](https://arxiv.org/html/2509.21459v1)

### Inferences
- The pattern that works in industry, decomposing into small narrow LLM tasks, suits a 7B model well. Small models are good classifiers and rerankers, so one quantized 7B (or a 1–3B helper) can handle intent routing, table selection, and column pruning, as well as generation.

### Gaps
- I found no primary accuracy numbers for AWS (Bedrock/Q in QuickSight), Vanna, or Databricks Genie. Vanna's architecture (RAG over DDL, docs, and past SQL pairs) is commonly described but was not fetched.

---

## 8. Efficiency: what ≤8B models can do; quantization; latency; reasoning modes

### Takeaway
On SQLite benchmarks, ≤8B RL-tuned models now match or beat GPT-4o and 70B models (Arctic-R1-7B 68.9 BIRD-dev against GPT-4o 61.9). On enterprise-scale tasks they remain far behind (about 15% on Spider2.0-SQLite, and no 7B entries on the Spider 2.0 Lite/Snow leaderboards). They work best inside a pipeline that keeps prompts short and supplies curated context. I found no SQL-specific quantization study, so Q4 against Q8 against FP16 must be measured in-house.

### Cited Findings
- Arctic-Text2SQL-R1-7B: 68.9 BIRD-dev, 88.8 Spider-test, 15.6 Spider2.0-SQLite, 81.5 Spider-DK, 57.2 six-benchmark average. GPT-4o: 61.9 / 83.2 / 17.0 / 72.9 / 55.9. Base Qwen2.5-Coder-7B-Instruct: 50.9 / 82.2 / 4.4 / 67.5 / 45.8 — [Arctic-Text2SQL-R1](https://arxiv.org/html/2505.20315v2)
- Training lessons relevant to the user's GRPO setup: filter empty-result and slow (over 5 s) gold queries; naive synthetic data hurts, but keeping synthetic samples where at least 1 of 10 rollouts is correct helps (64.9 to 66.5); prompt format and DB serialization "dramatically" affect open models (OmniSQL-32B RL rose from 67.9 to 70.5 from a prompt change) — [Arctic-Text2SQL-R1](https://arxiv.org/html/2505.20315v2)
- General quantization: 4-bit can cause significant accuracy drops in smaller LLMs (especially GPTQ), while 70B models hold up well. The hardest tasks are not always the most affected — [arXiv 2409.11055](https://arxiv.org/pdf/2409.11055v3). A llama.cpp-focused study evaluates GGUF formats from 3 to 8 bits on Llama-3.1-8B and notes that GGUF guidance has relied mainly on anecdotes and perplexity — [arXiv 2601.14277](https://arxiv.org/html/2601.14277v1)
- Community text-to-SQL GGUF releases recommend q4_k_m as a "good default" and q8_0 as "near-lossless", but publish no SQL accuracy at each level — [Qwen3-4B Text-to-SQL GGUF card](https://huggingface.co/Ellbendls/Qwen-3-4b-Text_to_SQL-GGUF)
- Uber pruned columns specifically to cut tokens, cost, and latency — [Uber QueryGPT](https://www.uber.com/blog/query-gpt)

### Inferences
- On CPU, the dominant latency costs are (a) prefill of long schema prompts and (b) long reasoning traces. Both argue for retrieval or pruning to keep prompts short, and for a "short answer" mode (SQL only, or brief CoT) by default, with reasoning plus self-consistency only as an escalation when validation fails or candidates disagree.
- Recommended in-house experiment: evaluate FP16 against Q8_0, Q6_K, Q5_K_M, and Q4_K_M GGUF on BIRD-dev plus the own-DB set, measuring execution accuracy, valid-SQL rate, and tokens per second. Long-CoT models may be more sensitive to quantization than short-answer models; this is a hypothesis to test, not sourced.

### Gaps
- I found no peer-reviewed measurement of GGUF quantization effects on text-to-SQL execution accuracy. I found no published CPU latency figures for 7B text-to-SQL models.
