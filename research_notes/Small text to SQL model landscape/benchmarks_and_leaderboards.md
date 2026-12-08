# Benchmarks and leaderboards for small open text-to-SQL models (3B–32B), as of Dec 2026

Researched 2026-12-08. All leaderboard numbers are as shown on the pages when fetched. Abbreviations: EX = execution accuracy; SC = self-consistency / majority voting; maj@8 = majority vote over 8 samples; TS = test-suite accuracy. Leaderboard "open/closed" labels are inferred from model names unless the page says otherwise. Some dates on the BIRD page are out of order or invalid (e.g. "Jun 31, 2024" in the legacy Mini-Dev table), so they are reported as the page shows them.

## Q1. BIRD dev / test EX and R-VES: small open models vs. top overall entries

### Takeaway
The best single small open models published in papers reach about 64–71% BIRD dev EX with greedy decoding: OmniSQL-7B 63.9, Arctic-Text2SQL-R1-7B 68.9, Arctic-R1-32B 70.5 (test 71.8). On the official BIRD board in late 2026, small models (4B–31B) inside pipelines or with heavy sampling reach 75–79% test EX. Examples: DataGallery-Text2SQL-4B at 77.42 test, SiriusAI-SQL-27B at 78.70 test. The overall #1 is AskData at 83.40 test (Oct 2026), against human performance of 92.96.

### Cited Findings
**BIRD overall EX leaderboard (fetched Dec 2026), top entries (dev / test, date):**
- 1. AskData (AT&T CDO-DSAIR), size undisclosed: 78.49 / **83.40** (Oct 22, 2026) — [BIRD leaderboard](https://bird-bench.github.io/)
- 2. GrainSQL (Purdue): 77.77 / 82.95 (Sep 26, 2026); 3. DataGallery-Text2SQL (Huawei 2012 Labs): 78.10 / 82.39 (Sep 7, 2026); 4. SiriusAI-SQL (Tencent): 77.77 / 82.28 (Aug 22, 2026); 5. Agentar-Scale-SQL (Ant Group): 74.90 / 81.67 (Sep 25, 2025); 6. Sber Text2SQL: 75.74 / 81.33 (Jun 19, 2026); 7. Xiaomi Text2SQL: 73.66 / 80.83 (May 27, 2026) — [BIRD leaderboard](https://bird-bench.github.io/)
- CHASE-SQL + Gemini (Google Cloud, closed): 74.90 / 76.02 (Apr 16, 2025). XiYan-SQL (Alibaba) ensemble: 73.34 / 75.63 (Dec 17, 2024). Contextual-SQL: 73.50 / 75.63 (Feb 27, 2025) — [BIRD leaderboard](https://bird-bench.github.io/)
- Raw frontier models as baselines on the board: GPT-5.5-xhigh 72.55 test; Claude Opus 4.6 70.15 test; GPT-4 54.89 test; OmniSQL-32B 72.05 test — [BIRD leaderboard](https://bird-bench.github.io/)
- Human performance: 92.96 test EX; R-VES human 83.26 — [BIRD leaderboard](https://bird-bench.github.io/)

**Overall-board entries with small or disclosed open sizes:**
- DeepEye-SQL (HKUST-GZ), 27B: 74.49 dev / 78.42 test (Jul 10, 2026) — [BIRD leaderboard](https://bird-bench.github.io/)
- DataGallery-Text2SQL-4B (Huawei), 4B: 74.84 / 77.42 (Dec 2, 2026) — [BIRD leaderboard](https://bird-bench.github.io/)
- AxisSQL (UST), 31B: — / 76.86 (Aug 3, 2026) — [BIRD leaderboard](https://bird-bench.github.io/)
- Q-SQL (AWS Quick Science), 30B-A3B MoE: 72.99 / 76.47 (Dec 4, 2025) — [BIRD leaderboard](https://bird-bench.github.io/)
- JoyDataAgent-SQL (JD), 4B: — / 76.19 (Sep 19, 2026) — [BIRD leaderboard](https://bird-bench.github.io/)
- RED-SQL (South China Normal Univ.), 30B: 74.19 / 75.91 (Feb 21, 2026) — [BIRD leaderboard](https://bird-bench.github.io/)
- flash-sqlite-4b, 4B: 71.41 / 75.68 (Oct 27, 2026). A 2B flash-sqlite entry scores 73.73 test — [BIRD leaderboard](https://bird-bench.github.io/)
- MCR-SQL + Qwen2.5-Coder-32B, 32B: 72.88 / 75.29 (Jan 8, 2026) — [BIRD leaderboard](https://bird-bench.github.io/)
- Spektr-SQL (Amazon Ads), 30B-A3B MoE: 72.10 / 74.85 (Oct 30, 2025) — [BIRD leaderboard](https://bird-bench.github.io/)
- CSC-SQL with XiYanSQL-32B: 73.67 test — [BIRD leaderboard](https://bird-bench.github.io/)
- "schemagate" shows dev 84.03 but test only 74.34. A gap this large suggests dev overfitting. — [BIRD leaderboard](https://bird-bench.github.io/)

**BIRD "Single Trained Model" track (test EX; the board labels sampling as Few/Many):**
- Gemini-SQL2 (Google Research & Cloud): 74.12 dev / **80.04 test**, SC = Many (Jun 3, 2026) — [BIRD leaderboard](https://bird-bench.github.io/)
- SiriusAI-SQL-27B (Tencent): 75.94 / 78.70, Many (Nov 13, 2026) — [BIRD leaderboard](https://bird-bench.github.io/)
- ReToolSQL (JPMorganChase): 74.77 / 78.14, Many (Sep 29, 2026) — [BIRD leaderboard](https://bird-bench.github.io/)
- Prime SeQueL (Amazon Prime Video): 75.95 / 77.81, Many (Nov 5, 2026) — [BIRD leaderboard](https://bird-bench.github.io/)
- Gemini-SQL (Google Cloud Databases): 73.27 / 77.14, Many (Mar 12, 2026) — [BIRD leaderboard](https://bird-bench.github.io/)
- An Aug 26, 2026 snapshot of this track, reproduced in the ReToolSQL paper, lists these EX values with SC labels: Arctic-Text2SQL-R1 32B 72.20 (Few), 14B 71.40 (Few), **7B 70.70 (Few)**; Jiayin-Pangu-14B 71.10 (Many); Q-SQL 30B-A3B 72.99 (Many); Spektr-SQL 72.10 (Few); ShepherdSQL (JD) 30B-A3B 71.71 (Many); FTEL-Text2SQL (FPT) 71.19 (Few); SiriusAI-Text2SQL 27B 73.70 (Many). — [ReToolSQL, arXiv 2608.27796](https://arxiv.org/html/2608.27796). The values differ from the test numbers in the Arctic paper (7B 68.5, 32B 71.8). Either the leaderboard was later updated or the column is a different split; the paper does not say which.

**R-VES (efficiency), test, top entries:** GrainSQL 84.10; AskData 80.21; DataGallery-Text2SQL 77.64; Agentar-Scale-SQL 77.00; JoyDataAgent-SQL 75.67; RAS 74.95; SiriusAI-SQL 74.76; MarkovSQL 74.68; RS 74.20; Xiaomi Text2SQL 73.93 — [BIRD leaderboard](https://bird-bench.github.io/)

**Paper-reported small open models (BIRD dev EX unless noted):**
- OmniSQL (Qwen2.5-Coder SFT on 2.5M synthetic samples + BIRD/Spider train), greedy / maj@8: 7B **63.9 / 66.1**; 14B 64.2 / 65.9; 32B 64.5 / 67.0. Base models: Qwen2.5-Coder-7B-Instruct **50.9 / 61.3**; 14B 61.5 / 66.1; 32B 64.5 / 67.0. GPT-4o 61.9 / 64.0; DeepSeek-V3 63.2 / 63.8. Paper is arXiv 2503.02240, published in PVLDB 18(11) 2025, v2 dated Jul 13, 2025 — [OmniSQL paper](https://arxiv.org/html/2503.02240)
- Arctic-Text2SQL-R1 (Snowflake; GRPO from OmniSQL checkpoints; reward 1 for an execution match, 0.1 for SQL that runs, 0 otherwise; data: BIRD train, Spider train/dev, Gretel-Synth filtered). Single model, greedy:
  - 7B: dev 68.9 / test 68.5
  - 14B: dev 70.1 / test 70.0
  - 32B: dev 70.5 / test 71.8
  - The paper claims the 32B was #1 single model on BIRD as of May 22, 2025, ahead of Infly-RL-SQL-32B (70.1 / 70.6). arXiv 2505.20315 (May 2025; v2 Jan 12, 2026) — [Arctic-Text2SQL-R1](https://arxiv.org/html/2505.20315)
- Other models in the Arctic paper's comparison table: XiYan-SQL-32B 67.0 dev / 69.0 test; ExCoT-32B 68.3 dev; ExCoT-70B 68.5 / 68.5; Reasoning-SQL-14B 64.2 dev; Think2SQL-7B 56.1 dev; SQL-R1-7B 66.6 (majority vote) — [Arctic-Text2SQL-R1](https://arxiv.org/html/2505.20315)
- SQL-R1 (Qwen2.5-Coder bases, SC over 8 candidates at temperature 0.8): 3B 54.6; 7B **66.6**; 14B 67.1 BIRD dev. The paper's own text and other tables give 63.1 for the 7B, so it is internally inconsistent. Its comparison table also lists Alpha-SQL-7B 66.8 (SC), SQL-o1-7B 66.7 (SC), OmniSQL-7B 66.1 (SC), Reasoning-SQL-14B 65.3 (SC), CodeS-15B 57.0, DTS-SQL-7B 55.8, CHESS (DeepSeek-Coder-33B) 61.5, CHASE-SQL (Gemini-1.5-Pro) 73.0, MCTS-SQL (GPT-4o) 69.4, OpenSearch-SQL (GPT-4o) 69.3. arXiv 2504.08600 (v5, Oct 2025) — [SQL-R1](https://arxiv.org/html/2504.08600)
- XiYanSQL-QwenCoder (Alibaba), BIRD dev with M-Schema prompt / DDL prompt:
  - 7B-2502: 59.65 / 56.32
  - **7B-2504: 62.13 / 57.43**
  - 32B-2412: 67.07 / 63.04
  - 32B-2504: 67.14 / 62.26
  - Same table, different (XiYan) protocol: OmniSQL-32B 60.37 / 55.87 and GPT-4o-0806 58.47. Their protocol gives lower numbers than OmniSQL's own paper (64.5).
  - Release dates: 32B Dec 2024; 3B/7B/14B Feb 2025; 2504 versions Apr 29, 2025 — [XiYanSQL-QwenCoder GitHub](https://github.com/XGenerationLab/XiYanSQL-QwenCoder)
- CogniSQL-R1-Zero-7B: 59.97 BIRD dev (Jul 2025), compared against Think2SQL-7B 56.1 and SFT CodeS-7B 57.17 — [CogniSQL-R1-Zero, arXiv 2507.06013](https://arxiv.org/html/2507.06013)
- Progress-SQL (GRPO with progressive rewards, Jun 5, 2026): 7B **62.6 greedy / 64.3 vote@8**; 14B 66.2 / 67.5 BIRD dev. Baselines as the paper reports them, decoding not stated: Qwen2.5-Coder-7B-Instruct 52.3; Qwen2.5-Coder-14B 60.2; OmniSQL-7B 63.0; Reasoning-SQL-7B 64.0; Reward-SQL-7B 59.7; Graph-Reward-SQL-7B 63.0; SQL-R1-7B 59.8; SQL-Trail-7B 57.0; SFT CodeS-7B 57.2 — [Progress-SQL, arXiv 2606.06825](https://arxiv.org/html/2606.06825v1)
- SQL-Trail-7B (multi-turn RL with interleaved feedback, Jan 2026): 60.1 greedy / 64.2 majority BIRD dev — [SQL-Trail, arXiv 2601.17699](https://arxiv.org/pdf/2601.17699) (from the search snippet)
- MARS-SQL: 77.84 BIRD dev, but it uses three 7B agents (about 21B at inference), so it is not a single 7B model — [MARS-SQL, arXiv 2511.01008](https://arxiv.org/pdf/2511.01008) (from the search snippet)
- ReToolSQL (Gemma 4 31B Instruct, agentic RL with tools, Aug 28, 2026), BIRD dev:
  - Base: 71.19 (or 69.69, the paper reports both)
  - RFT: 73.66 single-pass / 74.12 SC@16
  - SFT→RFT: 74.32 / 74.77
  - Leaderboard: 78.14 test — [ReToolSQL](https://arxiv.org/html/2608.27796)
- Arctic-R1-7B's BIRD dev appears as 67.73 in a later paper's re-evaluation, against 68.9 self-reported — search summary of [arXiv 2603.20004 / related](https://arxiv.org/pdf/2603.20004) (not verified in the primary table)

### Inferences
- Greedy and SC numbers differ by about 2–10 points at 7B. For base Qwen2.5-Coder-7B the gap is 50.9 → 61.3, and for OmniSQL-7B it is 63.9 → 66.1. Leaderboard entries labelled "Many" or "Few" use sampling, so they are not comparable to a greedy result.
- Small models now reach ~77% BIRD test, but only through agent pipelines or heavy sampling with undisclosed details (DataGallery-4B, JoyDataAgent-4B, flash-sqlite-4b). The best fully documented single-pass 7B paper result remains Arctic-R1-7B at 68.9 dev / 68.5 test.
- The same model can score several points differently under different prompts. OmniSQL-32B gets 64.5 dev in its own paper and 60.37 in XiYan's evaluation, and baseline Qwen2.5-Coder-7B is reported as 50.9 or 52.3. Prompt format (OmniSQL CREATE TABLE + value examples vs. M-Schema) must be stated.

### Gaps
- Reasoning-SQL's headline numbers: a ~72% BIRD dev/test figure using the CHASE-SQL pipeline is often cited, but I could not verify it in the primary paper during this session. Only the 64.2 (Arctic table), 65.3 SC (SQL-R1 table) and 64.0 7B (Progress-SQL table) secondary figures were found.
- Qwen3 / Qwen3.x small dense models (4B/8B/14B/32B) on BIRD dev with greedy decoding: no primary numbers found. Several 4B/30B-A3B leaderboard entries likely use Qwen3 bases, but the board does not state this.
- CodeS-7B/15B BIRD test numbers were not re-verified. CodeS-15B is 57.0 BIRD dev in the SQL-R1 table.
- How the leaderboard's Arctic values (70.70 etc.) were computed, and why they differ from the paper's numbers.

## Q2. Spider 1.0 dev/test EX

### Takeaway
Spider 1.0 is frozen and no longer accepts submissions. Small open models score 82–89% on Spider test EX, a range that no longer separates strong models well. OmniSQL-7B gets 87.9 greedy and 88.9 maj@8, and Arctic-R1-14B gets 89.4. The official test-set top was MiniSeek at 91.2 EX (Nov 2023).

### Cited Findings
- Spider 1.0 site: "We will no longer accept submissions for Spider 1.0 evaluations or update its leaderboard". It points users to Spider 2.0 (released Nov 12, 2024). Top test EX: MiniSeek 91.2 (Nov 2, 2023); DAIL-SQL + GPT-4 + SC 86.6 (Aug 2023); DAIL-SQL + GPT-4 86.2; DIN-SQL + GPT-4 85.3. Test-suite accuracy has been the official metric since Nov 15, 2020 — [Spider 1.0](https://yale-lily.github.io/spider)
- OmniSQL paper, greedy / maj@8. Spider dev is reported as TS accuracy; Spider test is EX.
  - Spider test: Qwen2.5-Coder-7B 82.2 / 85.6; OmniSQL-7B 87.9 / 88.9; OmniSQL-14B 88.3 / 88.3; OmniSQL-32B 87.6 / 89.8; Qwen2.5-Coder-32B 87.5 / 88.0; GPT-4o 83.2 / 84.9
  - Spider dev (TS): Qwen2.5-Coder-7B 73.4 / 77.1; OmniSQL-7B 81.2 / 81.6
  - [OmniSQL](https://arxiv.org/html/2503.02240)
- Arctic-Text2SQL-R1 Spider test (greedy): 7B 88.8, 14B 89.4, 32B 88.7. Other reported values: Reasoning-SQL-14B 81.4; ExCoT-32B 85.1 — [Arctic](https://arxiv.org/html/2505.20315)
- SQL-R1 with SC@8, Spider dev / test: 3B 78.1 / 78.9; 7B 87.6 / 88.7; 14B 86.7 / 88.1 — [SQL-R1](https://arxiv.org/html/2504.08600)
- Progress-SQL Spider test, greedy / vote@8: 7B 86.8 / 87.8; 14B 87.6 / 88.1. Baselines in the same table: Qwen2.5-Coder-7B 81.8; OmniSQL-7B 87.2; SkyRL-SQL-7B 85.2; SQL-Trail-7B 84.0 — [Progress-SQL](https://arxiv.org/html/2606.06825v1)
- XiYanSQL-QwenCoder Spider test (M-Schema): 7B-2504 85.97; 32B-2504 89.20; OmniSQL-32B 85.16 — [XiYan GitHub](https://github.com/XGenerationLab/XiYanSQL-QwenCoder)

### Inferences
- Spider test EX is still commonly reported alongside BIRD dev (OmniSQL, Arctic, SQL-R1 and Progress-SQL all report it). Since all strong 7B models land at 86–89%, it is a sanity check rather than a differentiator.
- Watch the metric: OmniSQL reports Spider dev as TS, which runs ~5–7 points below EX. Many other papers report Spider dev EX.

### Gaps
- None material. The leaderboard is frozen.

## Q3. Spider 2.0 (Lite / Snow / DBT)

### Takeaway
Spider 2.0 (ICLR 2025 oral) has 632 enterprise workflow tasks on BigQuery, Snowflake, SQLite and DuckDB/DBT. Agent systems built on frontier or large open models dominate it. Snow is close to saturated (96.70), and Lite tops out at 76.23. Small open models are near zero when used directly: Spider-Agent with Qwen2.5-Coder-32B scores 5.48 on Snow and 5.85 on Lite. Small-model papers instead report the SQLite subset "Spider2.0-SQLite", where 7B models score 10–16%.

### Cited Findings
- Settings:
  - Spider 2.0-Snow: 547 tasks on Snowflake
  - Spider 2.0-Lite: 547 tasks across BigQuery (214), Snowflake (198) and SQLite (135)
  - Spider 2.0-DBT: 68 repository-level code-agent tasks on DuckDB
  - Evaluation compares output results (CSV for the agent settings). Entries using ground-truth tables are not ranked, and gold SQL should not be used for SFT. Per-entry dates are not shown.
  - [Spider 2.0](https://spider2-sql.github.io/)
- Snow top (fetched Dec 2026): Genloop Sentinel Agent v2 Pro 96.70; Native mini 96.53; QUVI-3 + Gemini-3-pro-preview 94.15; TCDataAgent-SQL 93.97; Prism Swarm + Claude-Sonnet-4.5 90.49 — [Spider 2.0](https://spider2-sql.github.io/)
- Lite top: Tianqiong Data Agent + GLM 5.2 (Tencent) 76.23; DecisionX Agent 74.95; ktx (Kaelio) 73.67; DivSkill-SQL (Snowflake × UCSD) 73.13; SOMA-SQL (Oracle) 72.02 — [Spider 2.0](https://spider2-sql.github.io/)
- DBT top: SignalPilot Agent 65.6; Databao Agent (JetBrains) 60.29; Shadowfax-DBT-Agent + GPT-5 41.18 — [Spider 2.0](https://spider2-sql.github.io/)
- Open-weight entries:
  - Snow: QiSi-SQL + DeepSeek-V3.2 70.38; FlexSQL + gpt-oss-120b 65.45; AutoLink + DeepSeek-R1 54.84; ReFoRCE + DeepSeek-V3 38.03; Spider-Agent + Qwen3-Coder 31.08; Spider-Agent + QwQ-32B 8.96; Spider-Agent + Qwen2.5-Coder-32B 5.48
  - Lite: AutoLink + DeepSeek-R1 52.28; AgenticData + Qwen3 44.5; ReFoRCE + Qwen3 35.6; Spider-Agent + QwQ-32B 11.33; Spider-Agent + Qwen2.5-Coder-32B 5.85
  - [Spider 2.0](https://spider2-sql.github.io/)
- Spider2.0-SQLite subset, greedy / maj@8: Qwen2.5-Coder-7B 1.5 / 2.2; OmniSQL-7B 10.4 / 10.4; OmniSQL-32B 11.9 / 13.3; GPT-4o 14.8 / 15.6 — [OmniSQL](https://arxiv.org/html/2503.02240). Arctic-R1 on the same subset: 7B 15.6, 14B/32B 16.3 — [Arctic](https://arxiv.org/html/2505.20315)
- Fine-tuning Qwen3-235B on BIRD-Platinum (2.5k expert-verified BIRD-train instances, 61% of which had errors corrected) gave 11–16% gains on Arcwise-Plat and Spider2 over training on raw BIRD train. ReViSQL-BIRD-K2.6 reached 92.96% on Arcwise-Plat, described as human-level (Mar–Aug 2026) — [arXiv 2603.20004](https://arxiv.org/abs/2603.20004)

### Inferences
- A 7B single-pass model is not competitive on Spider 2.0 Lite/Snow. Reporting the Spider2.0-SQLite subset, as OmniSQL and Arctic do, is the standard way to show a small model's harder-generalization behaviour.
- The 2603.20004 finding that BIRD train labels are noisy (61% corrected) matters for the user. Their train-split evaluation inherits those label errors, which caps achievable "accuracy" on their own split.

### Gaps
- Spider2.0-SQLite numbers for SQL-R1, XiYan and Progress-SQL were not found.

## Q4. Newer benchmarks: BIRD-Interact, LiveSQLBench, BIRD-Critic, Mini-Dev, Spider-DK/Syn/Realistic, EHRSQL, ScienceBenchmark, others

### Takeaway
The BIRD team's newer suites test PostgreSQL, DML, interactive clarification and contamination resistance: LiveSQLBench, BIRD-Interact, BIRD-Critic, Mini-Dev and the Data Intelligence Index. Small open models score poorly there. Qwen2.5-Coder-7B gets 6.33% on LiveSQLBench, against 57.00 for the top entry. The robustness and domain sets popularized by OmniSQL (Spider-DK/Syn/Realistic, EHRSQL, ScienceBenchmark) are the de facto generalization suite for small-model papers.

### Cited Findings
- **LiveSQLBench** (BIRD team, HKU + Google Cloud):
  - Base-Lite: 270 tasks / 18 DBs (180 SELECT + 90 management SQL), May 28, 2025; SQLite version Jul 28, 2025
  - Base-Full v1: 600 tasks / 22 DBs, Sep 4, 2025
  - Large-v1: 480 tasks over 18 industrial DBs with ~1K columns each and ~84K-token prompts, plus "business rule drift", Mar 2, 2026
  - Metric is success rate (SELECT results compared against gold; DML checked with test cases). Contamination resistance: each release's hidden test set becomes the next release's dev set, and business rules can change between releases.
  - Scores: top AntQL 1.1 (Claude Opus 5.5) 57.00; AskRUI 50.33; Qwen3.8-27B Agent 31.17; Kimi K2.6 29.33; GLM-5.1 29.00; DeepSeek R1 24.50; QwQ-32B 18.17; Qwen2.5-Coder-32B 12.50; Codestral 22B 8.67; **Qwen2.5-Coder-7B 6.33**; Mistral-7B 2.83
  - [LiveSQLBench](https://livesqlbench.ai/)
- **BIRD-Interact** (arXiv 2510.05318; ICLR 2026 oral):
  - 600 tasks built on LiveSQLBench. Modes: c-Interact (conversational, fixed workflow) and a-Interact (agentic). Versions: Mini-Interact (300, SQLite, Nov 13, 2025), Lite (300, PostgreSQL), Full (600, PostgreSQL, Aug 26, 2025).
  - Metrics: success rate, normalized reward, and efficiency (turns / "BIRD COIN" budget).
  - Best reasoning models solve ~24% (c) / 18% (a) of Lite and ~16% of Full. The Oct 2025 release reported GPT-5 (Med) at 8.67% SR on c-Interact and 17.00% on a-Interact.
  - No small-model scores were displayed.
  - [BIRD-Interact](https://bird-interact.github.io/); [BIRD leaderboard news](https://bird-bench.github.io/)
- **BIRD-Critic / SWE-SQL**: BIRD-Critic-SQLite (500 issues) was released Mar 23, 2026, together with RL-trained open models Talon-14B, Talon-7B and Zeno-7B — [BIRD leaderboard news](https://bird-bench.github.io/)
- **BIRD Mini-Dev**:
  - 500-instance dev subset in SQLite/MySQL/PostgreSQL. A 2026 update corrected annotations and replaced instances (Oct 28, 2026).
  - Top overall EX: KORD bundle + inspect mode + Claude Opus 5.5 89.60; Execution-guided repair + Claude Opus 5.5 89.13; GPT-6.1 Sol 87.27. Empirical upper bound 96.80.
  - [BIRD leaderboard](https://bird-bench.github.io/)
- **Data Intelligence Index (DII) v1.0** "Muscle" set (Nov 9, 2026; 200 public + 300 held-out tasks): Claude Opus 5.5 71.2, GPT-6 Astra 70.4 — [BIRD leaderboard](https://bird-bench.github.io/); [LiveSQLBench](https://livesqlbench.ai/)
- **Robustness / domain suite** (OmniSQL protocol), greedy / maj@8:

  | Model | Spider-DK | Spider-Syn (TS) | Spider-Realistic (TS) | EHRSQL | ScienceBenchmark |
  |---|---|---|---|---|---|
  | Qwen2.5-Coder-7B | 67.5 / 73.6 | 63.1 / 66.9 | 66.7 / 70.5 | 24.3 / 36.9 | 45.2 / 51.2 |
  | OmniSQL-7B | 76.1 / 77.8 | 69.7 / 69.6 | 76.2 / 78.0 | 34.9 / 40.0 | 50.2 / 55.9 |
  | OmniSQL-32B | 76.1 / 77.6 | 69.7 / 72.1 | 78.1 / 77.2 | 42.4 / 46.8 | 57.2 / 58.5 |
  | GPT-4o | 72.9 | — | — | 44.9 | 55.5 |

  OmniSQL's 9-benchmark averages: Qwen2.5-Coder-7B 52.8 / 58.4; OmniSQL-7B 61.2 / 63.1; OmniSQL-32B 63.2 / 64.8 — [OmniSQL](https://arxiv.org/html/2503.02240)
- Arctic-R1 on the same sets: 7B Spider-DK 81.5, EHRSQL 36.7, ScienceBench 51.8; 32B 80.6 / 40.1 / 60.9. Arctic's 7-benchmark average: 7B 57.2, 14B 59.0, 32B 59.5, against OmniSQL-7B 54.4 and GPT-4o 55.9 — [Arctic](https://arxiv.org/html/2505.20315)
- Progress-SQL-7B on Spider-Syn: 75.5 greedy / 76.6 vote@8 (EX, not TS) — [Progress-SQL](https://arxiv.org/html/2606.06825v1)
- XiYan's own "DW" enterprise sets (M-Schema): XiYanSQL-7B-2504 PostgreSQL 42.08 / MySQL 44.67; 32B-2504 53.52 / 57.74; OmniSQL-32B 38.19 / 42.34; DeepSeek-R1 60.56 / 62.00 — [XiYan GitHub](https://github.com/XGenerationLab/XiYanSQL-QwenCoder)
- Arcwise-Plat / BIRD-Platinum: an expert-cleaned BIRD subset used by 2603.20004 — [arXiv 2603.20004](https://arxiv.org/abs/2603.20004)

### Inferences
- For a SQLite-trained 7B model, LiveSQLBench and BIRD-Interact involve dialect shift (PostgreSQL), DML and interaction. Scores will be low (single digits to teens), but they are the "modern" signal reviewers increasingly ask for.
- EHRSQL and ScienceBenchmark show the largest SFT/RL gains over base Qwen2.5-Coder-7B (+10.6 and +5 points greedy for OmniSQL-7B), so they reveal domain transfer.

### Gaps
- BEAVER (enterprise data-warehouse benchmark): no numbers found in this session.
- Per-model small-model scores on BIRD-Interact and BIRD-Critic: the leaderboard table did not render in the fetch.

## Q5. Typical Qwen2.5-Coder-7B baseline on BIRD dev, and the realistic 7B ceiling

### Takeaway
Greedy Qwen2.5-Coder-7B-Instruct scores about 50.9–52.3% on BIRD dev, depending on the prompt, and about 61.3% with maj@8. Documented single-model 7B results today run from 62–64% for SFT-only (OmniSQL-7B 63.9; Progress-SQL-7B 62.6 greedy) to about 69% after RL (Arctic-R1-7B 68.9 dev / 68.5 test, greedy). Pipeline or sampling 4B–7B systems reach the mid-70s on test.

### Cited Findings
- Qwen2.5-Coder-7B-Instruct BIRD dev: 50.9 greedy / 61.3 maj@8 (OmniSQL prompt) — [OmniSQL](https://arxiv.org/html/2503.02240); 52.3 (Progress-SQL setup) — [Progress-SQL](https://arxiv.org/html/2606.06825v1); 50.9 (repeated in Arctic) — [Arctic](https://arxiv.org/html/2505.20315)
- 7B single-model results: OmniSQL-7B 63.9 greedy / 66.1 maj@8; Arctic-R1-7B 68.9 greedy (test 68.5); SQL-R1-7B 66.6 SC@8 (or 63.1); CogniSQL-R1-Zero 59.97; SQL-Trail-7B 60.1 / 64.2; Progress-SQL-7B 62.6 / 64.3; XiYanSQL-7B-2504 62.13 (M-Schema); Think2SQL-7B 56.1 — sources as above ([OmniSQL](https://arxiv.org/html/2503.02240), [Arctic](https://arxiv.org/html/2505.20315), [SQL-R1](https://arxiv.org/html/2504.08600), [CogniSQL](https://arxiv.org/html/2507.06013), [SQL-Trail](https://arxiv.org/pdf/2601.17699), [Progress-SQL](https://arxiv.org/html/2606.06825v1), [XiYan](https://github.com/XGenerationLab/XiYanSQL-QwenCoder))
- Leaderboard Arctic-R1-7B at 70.70 (SC "Few"), Aug 2026 snapshot — [ReToolSQL](https://arxiv.org/html/2608.27796)
- 4B systems on BIRD test: DataGallery-Text2SQL-4B 77.42 (dev 74.84); JoyDataAgent-SQL-4B 76.19; flash-sqlite-4b 75.68 (dev 71.41) — [BIRD leaderboard](https://bird-bench.github.io/)

### Inferences
- The user's base result (50.6% on a database-disjoint split of BIRD+Spider train) is close to the published 50.9% BIRD dev greedy for Qwen2.5-Coder-7B. That suggests the split is similar in difficulty to BIRD dev, but it does not make the numbers comparable: their split mixes Spider (easier) and BIRD train (noisier labels).
- 66.6 (SFT) → 68.4 (SFT+GRPO) is the same shape as OmniSQL-7B (63.9) → Arctic-R1-7B (68.9). That pipeline also does SFT on OmniSQL-format data and then GRPO, and gains about 5 points from RL. The user's RL gain (+1.8) is smaller. Likely causes are the different split, data and reward. This is an inference, not an established finding.
- Realistic 7B ceiling for a documented single greedy model: ~69–71% BIRD dev. Getting above ~72–75% currently takes test-time scaling (sampling + selection), schema linking or agentic tools.

### Gaps
- No primary-source greedy BIRD dev numbers were found for Qwen3-8B or Qwen3.x small dense models, so a 2026 base-model calibration point is missing.

## Q6. Standard benchmark and protocol for publishing a small-model result

### Takeaway
The convention set by OmniSQL and Arctic-R1, and followed by SQL-R1, Progress-SQL and others, has five parts:
1. BIRD dev EX with greedy decoding as the headline, optionally plus maj@8 / SC@8.
2. Spider test EX, and Spider dev EX or TS.
3. Robustness sets: Spider-DK, Spider-Syn, Spider-Realistic.
4. Domain sets: EHRSQL, ScienceBenchmark.
5. Spider2.0-SQLite.

An official BIRD test number requires submitting to the BIRD team, which is how Arctic and XiYan got their test scores.

### Cited Findings
- OmniSQL evaluates 9 datasets with greedy (temperature 0) and maj@8 (temperature 0.8, 8 samples, vote by execution result). It uses EX except TS for Spider dev/Syn/Realistic, and runs single-step inference with no multi-stage pipelines on vLLM 0.6.3. The prompt is CREATE TABLE DDL + column descriptions + 2 representative values per column + question-relevant values, and the model outputs CoT then SQL — [OmniSQL](https://arxiv.org/html/2503.02240)
- Arctic-R1 uses single-model, single-inference (greedy) evaluation on BIRD dev, Spider test, Spider2.0-SQLite, Spider-DK, EHRSQL and ScienceBench. It notes that "the BIRD leaderboard does not clearly require greedy decoding" and that comparison numbers mix decoding settings — [Arctic](https://arxiv.org/html/2505.20315)
- The BIRD board keeps a separate "Single Trained Model" track and labels sampling as Few/Many. It also reports R-VES efficiency — [BIRD leaderboard](https://bird-bench.github.io/)
- SQL-R1 and Progress-SQL report BIRD dev plus Spider dev/test with both greedy and vote@8 — [SQL-R1](https://arxiv.org/html/2504.08600); [Progress-SQL](https://arxiv.org/html/2606.06825v1)
- Spider 1.0 no longer accepts test submissions — [Spider 1.0](https://yale-lily.github.io/spider). Spider 1.0 test gold has been public since 2024, which is why papers can self-report "Spider test" (inference).

### Inferences
- For the user's results to be comparable, they should:
  1. Evaluate on the official BIRD dev (1,534 questions; the count is from general knowledge, not fetched here) with greedy decoding and the OmniSQL prompt, then report maj@8 separately.
  2. Report Spider test EX.
  3. Run the OmniSQL eval suite (Spider-DK/Syn/Realistic, EHRSQL, ScienceBenchmark, Spider2.0-SQLite).
  4. Optionally submit to the BIRD single-trained-model track for a test number.
- Their numbers from the train-set split cannot be compared directly with any published result.
- Reference points, BIRD dev greedy: Qwen2.5-Coder-7B 50.9; OmniSQL-7B 63.9; Arctic-R1-7B 68.9.
- Optional modern additions: LiveSQLBench Base-Lite in its SQLite version (in-dialect for a SQLite-trained model) and BIRD Mini-Dev.

### Gaps
- No formal community statement mandating greedy decoding was found. The convention is inferred from paper practice.
