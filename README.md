# Text-to-SQL with SFT, GRPO, and CPU deployment

This project fine-tunes Qwen2.5-Coder-7B to translate natural-language questions into SQL. It starts with supervised fine-tuning (SFT), builds a harder training pool from prompts where the SFT model is inconsistent, and then applies Group Relative Policy Optimization (GRPO) with rewards based on SQL execution.

The best model reached **68.4% execution accuracy**, up from **50.6%** for the base model. A 4-bit GGUF build of the SFT model retained **99% of the SFT model's accuracy** while reducing its size from about 15 GB to 4.4 GB. That quantized model now runs behind a monitored FastAPI endpoint on an AWS EC2 CPU instance.

[Open the browser demo](https://dlounce.github.io/Text-To-SQL-demo/)

## Results

### Held-out execution accuracy

All four models were scored with the same execution-match pipeline on 1,600 questions from 21 held-out databases. No test database appears in the training or validation splits.

| Model | Overall EX | BIRD EX | Spider EX | Model size |
| --- | ---: | ---: | ---: | ---: |
| Base Qwen2.5-Coder-7B | 50.6% | 38.1% | 67.1% | ~15 GB |
| SFT | 66.6% | 53.1% | 84.3% | ~15 GB |
| SFT + GRPO | **68.4%** | **55.1%** | **85.9%** | ~15 GB |
| SFT GGUF Q4_K_M | 66.0% | 52.8% | 83.5% | **4.4 GB** |

The GGUF model lost 0.6 percentage points relative to SFT, retaining about 99% of its execution accuracy while cutting model size by 3.4x. The GRPO model produced the highest accuracy, but the SFT model was used for the current GGUF deployment.

These figures are project results, not official BIRD or Spider leaderboard scores. The examples come from the source training sets, then pass through an execution filter and a database-level split created by this repository.

### Inference latency

The deployed GGUF model runs with `llama.cpp` on an AWS EC2 `t3.xlarge` instance.

| Prompt and output mode | Single-request latency |
| --- | ---: |
| Full reasoning, matching the raw benchmark generation format | ~422 seconds per query |
| SQL-only production prompt | ~12 seconds per query |

Both measurements use the same quantized model on CPU. The difference comes mainly from output length. Without a direct instruction to return only SQL, the model writes a long step-by-step analysis before the query. The production prompt suppresses that reasoning and asks for SQL alone.

The 12-second figure is a single-request measurement. It is not a sustained-throughput or concurrent-load claim, and performance on a burstable EC2 instance can change with CPU-credit availability.

## How the project works

```mermaid
flowchart TD
    A["OmniSQL-formatted BIRD and Spider data"] --> B["Execute and filter gold queries"]
    B --> C["Split by database"]
    C --> D["Supervised fine-tuning"]
    D --> E["Sample eight answers per training prompt"]
    E --> F["Keep mixed-success prompts"]
    F --> G["GRPO with execution rewards"]
    G --> H["Held-out execution evaluation"]
```

The split happens at the database level rather than the question level. This prevents a schema from appearing in both training and evaluation, which would make the final score easier without measuring generalization to an unseen database.

### Production path

```mermaid
flowchart LR
    A["Client"] --> B["FastAPI proxy"]
    B --> C["llama.cpp server"]
    C --> D["4.4 GB GGUF model"]
    B --> E["CloudWatch logs and metrics"]
```

The FastAPI proxy validates input, applies a hard request timeout, emits structured JSON logs, and exposes a health check that tests the serving path. The proxy sends accepted requests to `llama.cpp`, which loads the merged and Q4_K_M-quantized SFT model.

The endpoint was checked with both internal and external generation requests. The public address is not fixed in this README because the EC2 instance can be stopped when it is not being used.

## Evaluation method

The main metric is execution accuracy. A prediction counts as correct when its result matches the result of the gold SQL query on the same SQLite database.

The evaluator handles a few details that can otherwise distort text-to-SQL scores:

- Each database connection sets SQLite to query-only mode.
- A progress handler stops a query that runs longer than 15 seconds.
- Row order matters when the gold query contains `ORDER BY`.
- Without `ORDER BY`, results are compared as multisets, so row order is ignored but duplicate counts are preserved.
- A prediction that returns more rows than the gold query is marked wrong.
- SQL is extracted from a fenced `sql` block when the model returns one. Otherwise, the full stripped response is treated as the query.
- Accuracy is reported overall and separately for BIRD and Spider.

Before splitting the data, the preparation script executes every gold query. It removes examples whose gold SQL fails, times out, or returns no rows. Missing database files are also recorded in the filter statistics.

## Data layout

The loader expects the OmniSQL-formatted BIRD and Spider files alongside the original dataset files and SQLite databases. Place them under `data/omnisql` with this layout:

```text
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

The OmniSQL rows provide `input_seq` and `output_seq`. The loader joins them by index with the original BIRD and Spider files to recover `db_id` and the gold SQL. It also checks that each source question appears in the corresponding OmniSQL prompt, catching index misalignment before training.

One easy mistake is to point the BIRD loader at the development databases. This project uses the BIRD **training** split as its source, then creates its own database-disjoint train, validation, and test partitions.

## Training

### Supervised fine-tuning

SFT trains a rank-16 LoRA adapter on Qwen2.5-Coder-7B. The adapter covers the attention projections and the MLP projections:

```text
q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
```

The run uses completion-only loss, a maximum sequence length of 10,240 tokens, two epochs, and a learning rate of `1e-4`. The effective batch size is 16 from a per-device batch size of 8 and two gradient-accumulation steps. The code saves both the LoRA adapter and a merged 16-bit checkpoint.

The full configuration is in [`configs/sft.yaml`](configs/sft.yaml).

### Building the GRPO pool

Not every SFT training example is equally useful for reinforcement learning. The pool builder samples eight completions for each prompt at temperature 1.0 and executes each query. It then keeps prompts where the SFT model gets at least one completion right and at least one wrong.

That rule removes prompts that are already solved consistently and prompts that produce no successful sample. GRPO therefore trains on cases where the model has enough signal to improve but has not yet become reliable.

### GRPO rewards

Each completion receives one of three rewards:

| Outcome | Reward |
| --- | ---: |
| Result matches the gold query | 1.0 |
| SQL executes but returns the wrong result, times out, or returns too many rows | 0.1 |
| SQL fails to execute | 0.0 |

Training uses eight generations per prompt, temperature 1.0, one epoch, and `beta: 0.0`. A fixed 150-example development set is evaluated every 50 steps. Training stops after two checks without improvement, while the best and latest adapters are saved separately.

The GRPO configuration lives in [`configs/grpo.yaml`](configs/grpo.yaml).

#### Reproducibility note

The reported GRPO run starts from the merged SFT checkpoint and attaches the saved SFT adapter again as the trainable adapter. The SFT update is therefore present twice at initialization. This is unusual, but it is the exact setup that produced the 68.4% result, so the repository keeps and documents it instead of silently changing the recipe.

## Experiment tracking and monitoring

MLflow stores the four benchmark runs—base, SFT, SFT + GRPO, and GGUF—with their overall, BIRD, and Spider execution scores. From the directory containing the local `mlruns` store, open the comparison UI with:

```bash
mlflow ui
```

The deployed endpoint sends structured logs to Amazon CloudWatch through an IAM role scoped to the EC2 instance. Three custom metrics are recorded from real requests:

- Request count
- Error count
- Request latency

The CloudWatch dashboard combines these application metrics with EC2 CPU utilization. This makes model failures and slow requests visible without logging into the server.

## Repository structure

```text
.
├── configs/
│   ├── grpo.yaml             # GRPO, reward, and early-stopping settings
│   └── sft.yaml              # SFT and LoRA settings
├── scripts/
│   ├── build_grpo_pool.py    # Sample SFT rollouts and keep mixed-success prompts
│   ├── evaluate.py           # Score saved predictions by SQL execution
│   ├── prepare_data.py       # Load, filter, and split BIRD and Spider
│   ├── run_baseline.py       # Generate predictions with vLLM
│   ├── train_grpo.py         # Launch GRPO from a YAML config
│   └── train_sft.py          # Launch SFT from a YAML config
├── src/
│   ├── data/                 # Dataset loading, filtering, and database splits
│   ├── evaluation/           # Prediction generation and score aggregation
│   ├── execution/            # Read-only execution, timeouts, and result matching
│   └── training/             # SFT and GRPO implementations
├── pyproject.toml
└── requirements.txt
```

Large datasets, model weights, predictions, SQLite databases, and training outputs are excluded through `.gitignore`.

## Setup

### Requirements

- Python 3.10 or newer
- Linux for the current timeout and training setup
- A CUDA-capable NVIDIA GPU for vLLM generation and practical training
- The OmniSQL-formatted BIRD and Spider data, plus their original SQLite databases

GRPO runs vLLM beside the trainer in colocate mode and is more demanding than SFT. Check the sequence lengths and `gpu_memory_utilization` values in the YAML files before starting on a smaller GPU.

### Install

```bash
git clone https://github.com/dLounce/Text-to-SQL.git
cd Text-to-SQL

python -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Run the training and evaluation pipeline

Run all commands from the repository root.

### 1. Prepare the data

```bash
python scripts/prepare_data.py \
  --data-root data/omnisql
```

This writes the database-disjoint splits, SFT files, and the fixed GRPO development subset under `outputs/data`.

### 2. Generate and score the base-model predictions

```bash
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

```bash
python scripts/train_sft.py \
  --config configs/sft.yaml
```

The default config writes the adapter to `outputs/sft/adapter` and the merged 16-bit model to `outputs/sft/merged`.

### 4. Evaluate the merged SFT model

```bash
python scripts/run_baseline.py \
  --model outputs/sft/merged \
  --test-file outputs/data/test.json \
  --out outputs/preds/sft.json

python scripts/evaluate.py \
  --preds outputs/preds/sft.json \
  --data-root data/omnisql \
  --out outputs/results/sft.json
```

### 5. Build the GRPO training pool

First sample eight completions per training prompt:

```bash
python scripts/build_grpo_pool.py \
  --stage generate \
  --model outputs/sft/merged \
  --train-file outputs/data/train.json \
  --data-root data/omnisql
```

Then execute the sampled SQL and bucket each prompt by its number of correct completions:

```bash
python scripts/build_grpo_pool.py \
  --stage bucket \
  --model outputs/sft/merged \
  --train-file outputs/data/train.json \
  --data-root data/omnisql
```

Generation resumes from the existing JSONL file when interrupted. The bucket stage writes `outputs/data/grpo_pool.json` by default.

### 6. Train with GRPO

```bash
python scripts/train_grpo.py \
  --config configs/grpo.yaml
```

The best and latest adapters are written to `outputs/grpo/lora_best` and `outputs/grpo/lora_last`. To resume a later run, point `init_adapter` at the adapter you want to continue from and set `step_offset` so the development history keeps its original step numbering.

## GGUF conversion and deployment

The deployed model follows this path:

1. Merge the SFT LoRA adapter into the Qwen2.5-Coder-7B base model.
2. Convert the merged Hugging Face checkpoint to GGUF.
3. Quantize the GGUF file to Q4_K_M with `llama.cpp`.
4. Load the 4.4 GB model with `llama.cpp` on an EC2 `t3.xlarge` instance.
5. Put a FastAPI proxy in front of the inference server for validation, timeouts, logging, health checks, and CloudWatch metrics.

The attached repository snapshot contains the training and evaluation pipeline. The EC2 provisioning files, proxy configuration, and monitoring setup are not yet included here, so this README does not present guessed deployment commands. Those files should be added before claiming that the production stack is reproducible from the repository alone.

## Compute notes

Full-reasoning generation on the CPU instance was too slow for the complete benchmark, with a projected runtime of roughly one week. Moving generation to a rented RTX 4090 completed the run in 48 minutes, about 40 times faster in the measured workflow. The CPU instance remains useful for a low-traffic demonstration because the SQL-only prompt brings individual requests down to about 12 seconds.

This split kept the experiment inexpensive: use a GPU for the short, parallel generation job, then use the smaller CPU deployment for occasional inference instead of leaving a GPU server running.

## Limitations

- Execution match tests whether two queries return the same result on one database state. It does not prove that the queries are logically equivalent for every possible state.
- The benchmark uses held-out databases drawn from the BIRD and Spider training sources. It should not be compared directly with official leaderboard results.
- The current GGUF deployment uses the SFT model, not the higher-scoring GRPO checkpoint.
- The latency numbers come from single requests. Concurrent performance has not been established.
- Quantization reduced model size with little aggregate accuracy loss, but individual queries can still change after conversion.
- Generated SQL can be wrong. Keep execution read-only, validate statements, and review queries before using them with important data.
- BIRD and Spider have their own data licenses and terms. Review them before redistributing dataset files.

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
