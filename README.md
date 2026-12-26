# Text-to-SQL: SFT and GRPO on Qwen2.5-Coder-7B, served on a CPU

I fine-tuned Qwen2.5-Coder-7B to turn plain-English questions into SQL. The first stage is supervised fine-tuning (SFT). The second is Group Relative Policy Optimization (GRPO), where the reward comes from running the generated SQL and checking what it returns. I then shrank the SFT model to 4.4 GB and put it behind a monitored FastAPI endpoint on a small AWS CPU instance.

On 1,600 questions from 21 databases the model never saw during training, execution accuracy went from **50.6%** for the base model to **68.4%** for SFT + GRPO.

[Try the browser demo](https://dlounce.github.io/Text-To-SQL-demo/). The server behind it is not on all the time, to save cost, so the demo can be offline.

Built with Qwen2.5-Coder-7B, Unsloth, TRL, vLLM, llama.cpp, FastAPI, MLflow and Amazon CloudWatch.

## Results

### Held-out execution accuracy

All four models were scored with the same execution-match pipeline on 1,600 questions from 21 held-out databases. No test database appears in the training or validation splits.

| Model | Overall EX | BIRD EX | Spider EX | Model size |
|---|---|---|---|---|
| Base Qwen2.5-Coder-7B | 50.6% | 38.1% | 67.1% | ~15 GB |
| SFT | 66.6% | 53.1% | 84.3% | ~15 GB |
| SFT + GRPO | **68.4%** | **55.1%** | **85.9%** | ~15 GB |
| SFT GGUF Q4_K_M | 66.0% | 52.8% | 83.5% | **4.4 GB** |

A few things stand out:

- SFT does most of the work. It adds 16.0 points over the base model (50.6% to 66.6%).
- GRPO adds 1.8 more (66.6% to 68.4%). That is a small gain, so read it with the sampling-error note under Limitations.
- BIRD is much harder than Spider. The base model scores 38.1% on BIRD and 67.1% on Spider, and after SFT + GRPO it scores 55.1% and 85.9%.
- Quantizing to 4 bits costs 0.6 points (66.6% to 66.0%) and makes the model 3.4 times smaller.

These are project results, not official BIRD or Spider leaderboard scores. The examples come from the source training sets, which I filtered by execution and then split by database myself.

### Inference latency

The deployed GGUF model runs with `llama.cpp` on an AWS EC2 `t3.xlarge` instance.

| Prompt and output mode | Single-request latency |
|---|---|
| Full reasoning, matching the raw benchmark generation format | ~422 seconds per query |
| SQL-only production prompt | ~12 seconds per query |

Both rows use the same quantized model on the same CPU. The difference is output length. Without a direct instruction to return only SQL, the model writes a long step-by-step analysis before the query. The production prompt asks for SQL alone, and that is what brings a query down to about 12 seconds.

The 12-second figure is one request at a time. It says nothing about sustained throughput or concurrent load, and a burstable EC2 instance can slow down when its CPU credits run out.

## How the project works

```mermaid
flowchart TD
    A["BIRD and Spider data<br/>(OmniSQL format)"] --> B["Run every gold query<br/>and filter"]
    B --> C["Split by database"]
    C --> D["Supervised fine-tuning"]
    D --> E["Sample eight answers<br/>per training prompt"]
    E --> F["Keep prompts with<br/>mixed results"]
    F --> G["GRPO with execution rewards"]
    G --> H["Held-out execution evaluation"]
```

The split happens at the database level, not the question level. If the same schema showed up in both training and test, the score would be easier to reach and would tell you nothing about how the model handles a database it has never seen.

## Data

### Source and filtering

The source is the OmniSQL-formatted BIRD and Spider training data, together with the original SQLite databases. The loader joins the OmniSQL rows (`input_seq` and `output_seq`) to the original BIRD and Spider files by index to recover each example's `db_id` and gold SQL. It also checks that every source question appears in the matching OmniSQL prompt, which catches an index misalignment before it can reach training.

Before splitting, the preparation script executes every gold query. It removes examples whose gold SQL fails, times out or returns no rows. Missing database files are counted in the filter statistics.

### Duplicate checks

I wanted to be sure the test score was not helped by repeated examples. I treated each example as a database ID, a question, a SQL query and, where BIRD provides it, an evidence string, and went through these steps:

1. **Exact duplicates.** I looked for examples with identical values across all those fields and kept one copy in the training data.
2. **Normalised questions.** For comparison only, I lowercased questions and collapsed extra spaces, and kept the original text.
3. **Repeated questions in the same database.** I compared their SQL and evidence. Where those differed, I reviewed whether the difference was real or an annotation error.
4. **Repeated SQL in the same database.** I inspected the questions. Different questions that ask the same thing are valid paraphrases, so I kept them.
5. **Near duplicates.** I looked for similarly worded questions, and for SQL that differs only in formatting. I flagged these for review instead of deleting them on similarity alone.
6. **Semantic duplicates.** I reviewed whether differently written questions and queries express the same request. Identical results on one database do not prove two queries are equivalent, so a matching result was not treated as proof.
7. **Overlap between splits.** I looked for confirmed duplicates across train, validation and test. Because the split is by database, anything repeated inside one database stays on one side of it. I did not change any official benchmark evaluation set.
8. **Outcome.** I found no duplicates.

### Data layout

The loader expects the OmniSQL-formatted BIRD and Spider files next to the original dataset files and SQLite databases. Put them under `data/omnisql` like this:

```
data/omnisql/
├── train_bird.json
├── train_spider.json
├── bird/
│   └── train/
│       ├── train.json
│       └── train_databases/
│           └── <db_id>/<db_id>.sqlite
└── spider/
    ├── train_spider.json
    └── database/
        └── <db_id>/<db_id>.sqlite
```

One easy mistake is to point the BIRD loader at the development databases. This project uses the BIRD **training** split as its source and then builds its own database-disjoint train, validation and test partitions.

## Evaluation

The main metric is execution accuracy. A prediction counts as correct when its result matches the result of the gold SQL on the same SQLite database. Accuracy is reported overall and separately for BIRD and Spider.

The evaluator handles a few details that can distort text-to-SQL scores:

- Each database connection is set to SQLite's query-only mode.
- A progress handler stops any query that runs longer than 15 seconds.
- Row order matters when the gold query has an `ORDER BY`.
- Without an `ORDER BY`, results are compared as multisets, so row order is ignored but duplicate counts are kept.
- A prediction that returns more rows than the gold query is marked wrong.
- SQL is taken from a fenced `sql` block when the model returns one. Otherwise the whole stripped response is treated as the query.

## Training

### Supervised fine-tuning

SFT trains a rank-16 LoRA adapter on Qwen2.5-Coder-7B. The adapter covers the attention projections and the MLP projections:

```
q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
```

The run uses completion-only loss, a maximum sequence length of 10,240 tokens, two epochs and a learning rate of `1e-4`. The effective batch size is 16, from a per-device batch of 8 and two gradient-accumulation steps. The code saves both the LoRA adapter and a merged 16-bit checkpoint. The full settings are in [`configs/sft.yaml`](configs/sft.yaml).

### Building the GRPO training set

Not every training example is equally useful for reinforcement learning. A prompt the model always gets right teaches nothing, and neither does one it never gets right. So I let the SFT model sample eight answers per prompt at temperature 1.0, ran every answer, and kept only the prompts with a mix of right and wrong.

```mermaid
flowchart LR
    P["One training prompt"] --> S["Sample 8 SQL answers<br/>temperature 1.0"]
    S --> X["Run each query<br/>on its database"]
    X --> K{"How many of the 8<br/>match the gold result?"}
    K -->|"none"| D1["Drop: nothing to learn from"]
    K -->|"all 8"| D2["Drop: already solved"]
    K -->|"1 to 7"| Keep["Keep for GRPO"]
```

### GRPO rewards

Each completion gets one of three rewards:

| Outcome | Reward |
|---|---|
| Result matches the gold query | 1.0 |
| SQL runs but returns the wrong result, times out, or returns too many rows | 0.1 |
| SQL fails to run | 0.0 |

Training uses eight generations per prompt, temperature 1.0, one epoch and `beta: 0.0`. A fixed 150-example development set is evaluated every 50 steps, and training stops after two checks without improvement. The best and the latest adapters are saved separately. The settings are in [`configs/grpo.yaml`](configs/grpo.yaml).

#### Reproducibility note

The reported GRPO run starts from the merged SFT checkpoint and attaches the saved SFT adapter again as the trainable adapter, so the SFT update is present twice at initialization. That is unusual, but it is the exact setup that produced the 68.4% result, so the repo keeps and documents it instead of quietly changing the recipe.

## Deployment

```mermaid
flowchart LR
    A["SFT LoRA adapter"] --> B["Merge into<br/>Qwen2.5-Coder-7B"]
    B --> C["Convert to GGUF"]
    C --> D["Quantize to Q4_K_M<br/>15 GB to 4.4 GB"]
    D --> E["llama.cpp server<br/>EC2 t3.xlarge"]
    F["Client"] --> G["FastAPI proxy"]
    G --> E
    G --> H["CloudWatch<br/>logs and metrics"]
```

The model on the endpoint is the quantized **SFT** model, not the higher-scoring GRPO checkpoint. The FastAPI proxy in front of `llama.cpp` validates input, applies a hard request timeout, writes structured JSON logs, and exposes a health check that tests the whole serving path. I checked the endpoint with both internal and external generation requests. The public address is not written in this README because the EC2 instance is stopped when it is not in use.

### Compute

Generating the full benchmark in full-reasoning mode on the CPU instance would have taken roughly a week. Moving generation to a rented RTX 4090 finished it in 48 minutes, about 40 times faster in what I measured. So the setup is a GPU for the short, parallel generation job and a small CPU instance for occasional inference, rather than a GPU server left running.

## Experiment tracking and monitoring

MLflow stores the four benchmark runs (base, SFT, SFT + GRPO and GGUF) with their overall, BIRD and Spider execution scores. From the directory that holds the local `mlruns` store, open the comparison view with:

```
mlflow ui
```

The deployed endpoint sends structured logs to Amazon CloudWatch through an IAM role scoped to the EC2 instance. Three custom metrics are recorded from real requests: request count, error count and request latency. A CloudWatch dashboard shows them next to EC2 CPU utilization, so failed and slow requests are visible without logging into the server.

## Demo

The [browser demo](https://dlounce.github.io/Text-To-SQL-demo/) lets you pick a question from one of six SQLite databases, look at the model's query, edit it or write your own, and run it against the same database. Queries are read-only with an 8-second cap. Correctness is decided by executing the SQL and comparing the result set to a held-out gold query, not by matching strings, and the public endpoint never exposes the gold SQL. The demo calls a live endpoint, so if the case list never loads, the server is off.

## Run it yourself

### Requirements

- Python 3.10 or newer
- Linux, for the current timeout handling and training setup
- A CUDA-capable NVIDIA GPU for vLLM generation and practical training
- The OmniSQL-formatted BIRD and Spider data, plus their original SQLite databases

GRPO runs vLLM next to the trainer in colocate mode, so it needs more memory than SFT. Check the sequence lengths and `gpu_memory_utilization` values in the YAML files before starting on a smaller GPU.

### Install

```
git clone https://github.com/dLounce/Text-to-SQL.git
cd Text-to-SQL

python -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Run every command below from the repository root.

### 1. Prepare the data

```
python scripts/prepare_data.py \
  --data-root data/omnisql
```

This writes the database-disjoint splits, the SFT files and the fixed GRPO development subset under `outputs/data`.

### 2. Score the base model

```
mkdir -p outputs/preds outputs/results

python scripts/run_baseline.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --test-file outputs/data/test.json \
  --out outputs/preds/base.json

python scripts/evaluate.py \
  --preds outputs/preds/base.json \
  --data-root data/omnisql \
  --out outputs/results/base.json
```

### 3. Train the SFT adapter

```
python scripts/train_sft.py \
  --config configs/sft.yaml
```

By default the adapter is written to `outputs/sft/adapter` and the merged 16-bit model to `outputs/sft/merged`.

### 4. Evaluate the merged SFT model

```
python scripts/run_baseline.py \
  --model outputs/sft/merged \
  --test-file outputs/data/test.json \
  --out outputs/preds/sft.json

python scripts/evaluate.py \
  --preds outputs/preds/sft.json \
  --data-root data/omnisql \
  --out outputs/results/sft.json
```

### 5. Build the GRPO training set

First sample eight completions per training prompt:

```
python scripts/build_grpo_pool.py \
  --stage generate \
  --model outputs/sft/merged \
  --train-file outputs/data/train.json \
  --data-root data/omnisql
```

Then run the sampled SQL and sort each prompt by how many of its completions were correct:

```
python scripts/build_grpo_pool.py \
  --stage bucket \
  --model outputs/sft/merged \
  --train-file outputs/data/train.json \
  --data-root data/omnisql
```

Generation picks up from the existing JSONL file if it is interrupted. The bucket stage writes `outputs/data/grpo_pool.json` by default.

### 6. Train with GRPO

```
python scripts/train_grpo.py \
  --config configs/grpo.yaml
```

The best and latest adapters go to `outputs/grpo/lora_best` and `outputs/grpo/lora_last`. To resume a later run, point `init_adapter` at the adapter you want to continue from and set `step_offset`, so the development history keeps its original step numbering.

### 7. Measure how much schema linking costs

This step tests whether a model fails because it picks the wrong tables and columns, or because it writes the wrong logic. It reruns the test set with each prompt's schema cut down to what the gold SQL uses (the "oracle schema") and compares that run with the normal one, question by question.

```
python scripts/make_oracle_split.py \
  --test-file outputs/data/test.json \
  --level columns \
  --out outputs/data/test_oracle_columns.json

python scripts/run_baseline.py \
  --model outputs/sft/merged \
  --test-file outputs/data/test_oracle_columns.json \
  --out outputs/preds/sft_oracle_columns.json

python scripts/evaluate.py \
  --preds outputs/preds/sft_oracle_columns.json \
  --data-root data/omnisql \
  --out outputs/results/sft_oracle_columns.json

python scripts/compare_runs.py \
  --test-file outputs/data/test.json \
  --a outputs/results/sft.json \
  --b outputs/results/sft_oracle_columns.json
```

To run all of this for one model in one go (normal, oracle tables and oracle columns, then the comparisons and the error breakdown), use `bash scripts/run_oracle_experiment.sh outputs/sft/merged sft`. It skips any run whose predictions already exist, so it can be restarted.

`--level columns` keeps only the columns the gold SQL uses, plus the keys among them. `--level tables` keeps every column of the gold tables. Running both separates finding the right tables from finding the right columns. The oracle prompt keeps the rest of the prompt byte for byte. A row whose prompt or gold SQL cannot be processed keeps its full schema and is marked `oracle_ok: false`, and the script prints how many there were.

`compare_runs.py` reports both accuracies, how many questions only one run got right, an exact McNemar p-value and a 95% interval for the difference, overall and for BIRD and Spider. It works for any two runs on the same test file, such as SFT against GRPO or the full model against the GGUF.

To sort the normal run's failures into categories:

```
python scripts/analyze_errors.py \
  --test-file outputs/data/test.json \
  --preds outputs/preds/sft.json \
  --results outputs/results/sft.json \
  --data-root data/omnisql \
  --out outputs/results/sft_errors.json
```

Each failure is labelled wrong tables, wrong columns, right tables and columns but wrong logic, unknown table or column (a SQLite error), syntax error, other error or timeout. The labels compare the tables and columns each query uses, so they are a strong hint, not a proof: a prediction can use different columns and still mean the same thing.

How to read the result:

- A small oracle gap means schema linking is not the main problem, and work on logic, values or training data will pay more.
- A large gap means the model often has the right logic but the wrong schema items, and schema retrieval, value hints and messier training schemas are the places to work.
- The model was trained on full schemas, so a cut-down prompt is slightly unfamiliar to it. A short schema also removes distractions, which is itself part of linking. Treat the gap as an estimate of the headroom, not an exact cost.

### 8. Score on the official BIRD dev set

Papers and the BIRD leaderboard report BIRD dev, 1,534 questions on 11 databases that the training data never touches. Build it from OmniSQL's `dev_bird.json` and BIRD's `dev.json`, and put the dev databases under `data/omnisql/bird/dev/dev_databases/<db_id>/<db_id>.sqlite`:

```bash
python scripts/prepare_bird_dev.py \
  --omnisql-dev data/omnisql/dev_bird.json \
  --bird-dev data/omnisql/bird/dev/dev.json \
  --out outputs/data/bird_dev.json
```

Two options make the score comparable with published numbers:

- `--chat-template` on `run_baseline.py` wraps each prompt in the model's chat template. OmniSQL and other instruct models need it. This repo's SFT model was trained on raw prompts, so leave it off for that model.
- `--metric bird` on `evaluate.py` uses the official BIRD rule, which compares results as sets: duplicate rows and row order do not count. The default `strict` rule counts duplicates and checks order when the gold query has `ORDER BY`, so it scores lower. The official script also allows 30 seconds per query (`--timeout 30`).

```bash
python scripts/run_baseline.py --model <model> --chat-template \
  --test-file outputs/data/bird_dev.json --out outputs/preds/omnisql_dev.json

python scripts/evaluate.py --preds outputs/preds/omnisql_dev.json \
  --data-root data/omnisql --metric bird --timeout 30 \
  --out outputs/results/omnisql_dev.json
```

`run_oracle_experiment.sh` takes the same options as environment variables: `CHAT_TEMPLATE=1` and `METRIC=bird`.

### 9. Measure schema understanding with a scrambled BIRD dev

The same 1,534 questions, with the database columns renamed into abbreviated forms such as `cds_cd` or `fr_ml_cnt_k_12`. The question keeps its natural wording, so the model has to connect the two on its own:

```bash
python scripts/make_scrambled_dev.py \
  --dev-file outputs/data/bird_dev.json --bird-dev data/omnisql/bird/dev/dev.json \
  --data-root data/omnisql --out-root data/omnisql --out-dir outputs/data
```

It writes renamed copies of the databases under `bird/dev_scrambled`, checks that every table keeps its rows and gets exactly the planned names, and writes three test files: `bird_dev_noevid.json` (original schema, no evidence), `bird_dev_scrambled.json` (renamed schema, evidence renamed to match) and `bird_dev_scrambled_noevid.json`. BIRD's evidence line often names the columns, which hands the model the mapping, so the no-evidence files are the cleaner test of schema understanding. The gold SQL is not rewritten: scrambled rows run it on the original database (`gold_source`) and compare results with the prediction run on the renamed copy, so score them with a data root that holds both.

### 10. Add BIRD's column descriptions to the prompt

Every BIRD database ships `database_description/*.csv` files that say what each column means and how its values are coded (for example `SEX`: `F: female; M: male`). This builds BIRD dev prompts with those descriptions added to the column comments:

```bash
python scripts/make_description_dev.py \
  --dev-file outputs/data/bird_dev.json --bird-dev data/omnisql/bird/dev/dev.json \
  --data-root data/omnisql --out-dir outputs/data
```

It writes `bird_dev_desc.json` (descriptions and evidence) and `bird_dev_noevid_desc.json` (descriptions, no evidence). Text that OmniSQL's schema comment already contains is not repeated. The databases are unchanged, so both files score with the normal BIRD dev data root. Comparing `bird_dev_noevid_desc` with `bird_dev_noevid` shows how much of the evidence the documentation can replace.

### 11. Self-consistency voting

Sample several queries per question, run them all, and answer with the query whose result most of the others agree on:

```bash
python scripts/run_baseline.py --model <model> --chat-template \
  --test-file outputs/data/bird_dev.json --out outputs/preds/omni_n8.json \
  --n 8 --temperature 0.8 --seed 0
python scripts/vote.py --preds outputs/preds/omni_n8.json --data-root data/omnisql \
  --out outputs/preds/omni_vote8.json --summary outputs/results/omni_vote8_k.json
python scripts/evaluate.py --preds outputs/preds/omni_vote8.json --data-root data/omnisql \
  --metric bird --timeout 30 --out outputs/results/omni_vote8.json
```

Results are grouped as sets of rows, like the official BIRD metric. Failed queries get no vote, and ties go to the earliest sample. `vote.py` prints, for k = 1, 2, 4 and 8 samples, the majority-vote accuracy, the share of questions where at least one sample is right (the most any way of choosing could reach) and the accuracy of the first sample alone. The voted file scores and compares like any other run.

### 12. GRPO on OmniSQL-7B with DAPO's settings

`scripts/train_grpo_omni.py` trains a LoRA adapter on OmniSQL-7B with its own GRPO loop (`src/training/grpo_loop.py`): vLLM writes the answers, PyTorch updates the adapter, and the new adapter goes back to vLLM every round.

1. **Training questions.** `scripts/make_grpo_pool.py` combines BIRD train (without its 5 largest databases) and complex SynSQL-2.5M questions, keeps those whose gold query returns rows, and scores each gold query's complexity:

   ```bash
   python scripts/make_grpo_pool.py --omnisql-bird-train data/omnisql/train_bird.json \
     --bird-train data/omnisql/bird/train/train.json \
     --synsql-picks syn_picks.json --synsql-prompts syn_prompts.json \
     --data-root data/omnisql --bird-dev outputs/data/bird_dev.json --out-dir outputs/data
   ```

2. **Attempts per question.** Each question starts with a guess of the model's success rate from its complexity (`src/training/budget.py`), updated with every group of answers. The guess sets 8, 16 or 32 attempts, so that the group is likely to hold both right and wrong answers. Questions the model always solves, or never does, are retired.

3. **Reward** (`src/training/reward.py`): 1.0 when the result equals the gold result as a set of rows (the official BIRD rule), 0.1 when the query runs but returns something else, 0 for errors, timeouts and answers without SQL.

4. **Update.** The advantage is the reward minus the group mean, divided by the group standard deviation. The loss is DAPO's: every answer token counts the same, the probability ratio is clipped to [0.8, 1.28], there is no KL penalty, and answers cut off at the length limit are left out.

   ```bash
   python scripts/train_grpo_omni.py --model <OmniSQL-7B> --data-root data/omnisql
   ```

   It checks 300 BIRD dev questions every 25 rounds, keeps the best adapter in `adapter_best/`, saves a resumable state every 10 rounds and stops before `time_budget_hours`. `--resume-from <earlier output folder>` continues a stopped run.

   First run (Kaggle, RTX PRO 6000): 250 rounds in 5.2 hours, stopped early after the 300-question dev check peaked at round 150 (0.610 → 0.627). On all 1,534 BIRD dev questions, official metric:

   | | OmniSQL-7B | + GRPO adapter |
   |---|---|---|
   | Greedy | 64.34 | 65.45 (+1.1, McNemar p = 0.027; +1.0 on the 1,234 questions not used for checkpoint choice, p = 0.073) |
   | Vote over 8 samples | 66.69 (earlier session) | 67.34 (+1.9 over GRPO greedy, p = 0.009) |

   With 8 samples, at least one is right on 76.7% of questions (75.7% before GRPO), so choosing among samples, not generating them, is where most points are lost.

5. **Score it** like any other run: `run_baseline.py --lora <output>/adapter_best --chat-template ...`, then `evaluate.py --metric bird`, optionally with `--n 8` and `vote.py`.

### 13. Answer picking: the model judges its own samples

With 8 samples, a right one exists on about 77% of BIRD dev questions, but the majority is right on only about 67%. `scripts/select_answers.py` lets the same model choose instead: for each question whose samples return different results, it shows the model the most common different queries, each with a preview of what it returns, and asks for the correct query, one of them or a corrected one (`src/evaluation/select.py`).

```bash
python scripts/select_answers.py --preds outputs/preds/grpo_n8.json \
  --test-file outputs/data/bird_dev.json --data-root data/omnisql \
  --model <OmniSQL-7B> --lora <adapter> --groups-file dev_groups.json \
  --choose-on dev300_used_for_choice --out outputs/preds/grpo_select.json
```

It scores several rules: plain majority; always the model's pick; the pick only when the largest group has at most t of the 8 samples; and the same with the model's own corrected query allowed. The rule that does best on the `--choose-on` group is written to `--out`, so the other groups give a fair estimate. Score the output with `evaluate.py` and compare it with the vote using `compare_runs.py`.

   First result (OmniSQL-7B + GRPO adapter, 8 samples, BIRD dev): the untrained model is a worse judge than the vote. Of 605 questions with disagreeing samples, its query matched the majority on 359 and switched on 217, and the switches were mostly wrong: always taking its pick scores 61.7% against 67.3% for the majority, and even restricting it to questions where the largest group has at most 3 of 8 samples scores 66.6%. Closing the gap to the 76.6% ceiling needs a trained picker.

### GGUF conversion

1. Merge the SFT LoRA adapter into the Qwen2.5-Coder-7B base model.
2. Convert the merged Hugging Face checkpoint to GGUF.
3. Quantize the GGUF file to Q4_K_M with `llama.cpp`.
4. Load the 4.4 GB model with `llama.cpp` on an EC2 `t3.xlarge` instance.
5. Put the FastAPI proxy in front for validation, timeouts, logging, health checks and CloudWatch metrics.

This repo contains the training and evaluation pipeline. The EC2 setup, the proxy configuration and the monitoring setup are not in it yet, so I have not written deployment commands here that I could not point to. Until those files are added, the production stack cannot be rebuilt from this repo alone.

## Limitations

- Execution match checks that two queries return the same result on one database state. It does not prove they are logically equivalent on every possible state.
- The test databases come from the BIRD and Spider training sources, so these scores should not be compared directly with official leaderboard results.
- The table gives one score per model and no confidence intervals. On 1,600 questions, a score near 68% has a sampling error of roughly 2.3 points (95% level), so the 1.8-point gain from GRPO is a small one.
- The deployed GGUF is the SFT model, not the higher-scoring GRPO checkpoint.
- Latency was measured on single requests. Concurrent performance has not been measured.
- Quantization cost little accuracy overall, but individual queries can still change after conversion.
- Generated SQL can be wrong. Keep execution read-only, validate statements, and review queries before using them on important data.
- BIRD and Spider have their own data licenses and terms. Check them before redistributing dataset files.

## Repository structure

```
.
├── configs/
│   ├── grpo.yaml             # GRPO, reward and early-stopping settings
│   └── sft.yaml              # SFT and LoRA settings
├── scripts/
│   ├── analyze_errors.py     # Sort failures into linking and other errors
│   ├── build_grpo_pool.py    # Sample SFT rollouts, keep mixed-result prompts
│   ├── budget_report.py      # Success by query complexity, GRPO attempt plan
│   ├── compare_runs.py       # Paired comparison of two runs
│   ├── evaluate.py           # Score saved predictions by SQL execution
│   ├── make_grpo_pool.py     # GRPO questions: BIRD train plus complex SynSQL
│   ├── make_oracle_split.py  # Test file with the schema cut to the gold SQL
│   ├── make_scrambled_dev.py # BIRD dev with renamed columns
│   ├── make_description_dev.py # BIRD dev with column descriptions
│   ├── prepare_data.py       # Load, filter and split BIRD and Spider
│   ├── prepare_bird_dev.py   # Official BIRD dev set in this repo's format
│   ├── select_answers.py     # The model picks among its own sampled queries
│   ├── run_baseline.py       # Generate predictions with vLLM
│   ├── train_grpo.py         # Launch GRPO from a YAML config
│   ├── train_grpo_omni.py    # GRPO with DAPO settings on OmniSQL-7B
│   ├── train_sft.py          # Launch SFT from a YAML config
│   └── vote.py               # Self-consistency: majority vote over samples
├── src/
│   ├── analysis/             # Schema parsing, oracle prompts, error analysis
│   ├── data/                 # Dataset loading, filtering and database splits
│   ├── evaluation/           # Prediction generation and score aggregation
│   ├── execution/            # Read-only execution, timeouts, result matching
│   └── training/             # SFT and GRPO implementations
├── tests/                    # Tests for the analysis code (pytest)
├── pyproject.toml
└── requirements.txt
```

Large datasets, model weights, predictions, SQLite databases and training outputs are excluded through `.gitignore`.

## References

- [Qwen2.5-Coder-7B](https://huggingface.co/Qwen/Qwen2.5-Coder-7B)
- [BIRD benchmark](https://bird-bench.github.io/)
- [Spider benchmark](https://yale-lily.github.io/spider)
- [OmniSQL](https://github.com/RUCKBReasoning/OmniSQL)
- [Unsloth](https://github.com/unslothai/unsloth)
- [TRL](https://huggingface.co/docs/trl/)
- [vLLM](https://docs.vllm.ai/)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [MLflow](https://mlflow.org/)
