#!/usr/bin/env bash
# Run the full oracle-schema experiment for one model:
#   normal test set, oracle tables, oracle columns -> paired comparisons
#   and an error breakdown of the normal run.
# Generation is skipped for any run whose predictions already exist,
# so the script can be restarted after an interruption.
#
# Usage: bash scripts/run_oracle_experiment.sh [model_path] [name]
#   defaults: outputs/sft/merged sft
set -euo pipefail

MODEL="${1:-outputs/sft/merged}"
NAME="${2:-sft}"
DATA_ROOT="${DATA_ROOT:-data/omnisql}"
TEST="${TEST:-outputs/data/test.json}"
# CHAT_TEMPLATE=1 for instruct-style models such as OmniSQL;
# METRIC=bird for the official BIRD rule (results compared as sets).
GEN_FLAGS=""; [ "${CHAT_TEMPLATE:-0}" = "1" ] && GEN_FLAGS="--chat-template"
METRIC="${METRIC:-strict}"

mkdir -p outputs/data outputs/preds outputs/results

for level in tables columns; do
  out="outputs/data/test_oracle_${level}.json"
  [ -f "$out" ] || python scripts/make_oracle_split.py \
    --test-file "$TEST" --level "$level" --out "$out"
done

run() {  # run <suffix> <test file>
  local tag="${NAME}$1" test="$2"
  if [ ! -f "outputs/preds/${tag}.json" ]; then
    python scripts/run_baseline.py --model "$MODEL" \
      --test-file "$test" --out "outputs/preds/${tag}.json" $GEN_FLAGS
  fi
  if [ ! -f "outputs/results/${tag}.json" ]; then
    python scripts/evaluate.py --preds "outputs/preds/${tag}.json" \
      --data-root "$DATA_ROOT" --out "outputs/results/${tag}.json" --metric "$METRIC"
  fi
}

run "" "$TEST"
run "_oracle_tables" outputs/data/test_oracle_tables.json
run "_oracle_columns" outputs/data/test_oracle_columns.json

for level in tables columns; do
  echo "=== ${NAME}: normal vs oracle ${level}"
  python scripts/compare_runs.py --test-file "$TEST" \
    --a "outputs/results/${NAME}.json" \
    --b "outputs/results/${NAME}_oracle_${level}.json" \
    --out "outputs/results/${NAME}_vs_oracle_${level}.json"
done

echo "=== ${NAME}: error breakdown of the normal run"
python scripts/analyze_errors.py --test-file "$TEST" \
  --preds "outputs/preds/${NAME}.json" --results "outputs/results/${NAME}.json" \
  --data-root "$DATA_ROOT" --out "outputs/results/${NAME}_errors.json"
