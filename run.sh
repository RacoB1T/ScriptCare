#!/usr/bin/env bash
#
# Multi-Agent Clinical Reasoning System — run.sh
# Usage: ./run.sh <task> [model] [base_url] [api_key] [--disable-fact-event-memory] [--model NAME] [--base-url URL] [--api-key KEY]
#
# Tasks:
#   ds      — Discharge Summary generation + evaluation
#   ap      — Assessment & Plan generation + evaluation (3 method variants)
#   ehrshot — EHRSHOT disease prediction across 5 tasks + evaluation
#
# Flags:
#   --model NAME               LLM model name
#   --base-url URL             API endpoint URL
#   --api-key KEY              API key
#   --disable-fact-event-memory  disable fact/event memory (enabled by default)
#   --memory-dir DIR           memory persistence directory (default: ./memory_outputs)
#   --force-reindex            rebuild fact/event memory index from scratch
#   --workers=N           number of parallel workers (default: 10)
#   --day-workers=N        number of parallel workers for days within a patient (default: 1)
#   --limit=N, -n N       limit number of patients to process (default: all)
#
# Environment variables (fallback if not passed as arguments):
#   LOCAL_LLM_MODEL       — default model name
#   LOCAL_LLM_BASE_URL    — default API base URL
#   LOCAL_LLM_API_KEY     — API key
#   OPENAI_API_KEY        — API key (alternative, lower priority)

set -e

# Separate positional args from flags
POSITIONAL=()
ENABLE_FACT_EVENT_MEMORY="--enable-fact-event-memory"
MEMORY_DIR="./memory_outputs"
FORCE_REINDEX=""
WORKERS=""
DAY_WORKERS=""
METHOD=""
LIMIT=""
MODEL_ARG=""
BASE_URL_ARG=""
API_KEY_ARG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --method)
      shift
      METHOD="$1"
      ;;
    --method=*) METHOD="${1#*=}" ;;
    --enable-fact-event-memory) ENABLE_FACT_EVENT_MEMORY="--enable-fact-event-memory" ;;
    --disable-fact-event-memory) ENABLE_FACT_EVENT_MEMORY="" ;;
    --model)
      shift
      MODEL_ARG="$1"
      ;;
    --model=*) MODEL_ARG="${1#*=}" ;;
    --base-url)
      shift
      BASE_URL_ARG="$1"
      ;;
    --base-url=*) BASE_URL_ARG="${1#*=}" ;;
    --api-key)
      shift
      API_KEY_ARG="$1"
      ;;
    --api-key=*) API_KEY_ARG="${1#*=}" ;;
    --force-reindex) FORCE_REINDEX="--force-reindex" ;;
    --memory-dir)
      shift
      MEMORY_DIR="$1"
      ;;
    --memory-dir=*) MEMORY_DIR="${1#*=}" ;;
    --workers)
      shift
      WORKERS="$1"
      ;;
    --workers=*) WORKERS="${1#*=}" ;;
    --day-workers)
      shift
      DAY_WORKERS="$1"
      ;;
    --day-workers=*) DAY_WORKERS="${1#*=}" ;;
    --limit)
      shift
      LIMIT="$1"
      ;;
    --limit=*) LIMIT="${1#*=}" ;;
    -n)
      shift
      LIMIT="$1"
      ;;
    *) POSITIONAL+=("$1") ;;
  esac
  shift
done

TASK="${POSITIONAL[0]:-}"
MODEL_NAME="${MODEL_ARG:-${POSITIONAL[1]:-${LOCAL_LLM_MODEL:-qwen3.5-397b-a17b}}}"
BASE_URL="${BASE_URL_ARG:-${POSITIONAL[2]:-${LOCAL_LLM_BASE_URL:-}}}"
API_KEY="${API_KEY_ARG:-${POSITIONAL[3]:-${LOCAL_LLM_API_KEY:-${OPENAI_API_KEY:-}}}}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "$TASK" ]]; then
  echo "Usage: $0 <task> [model] [base_url] [api_key] [flags]"
  echo "  task:       ds | ap | ehrshot"
  echo "  model:      default from \$LOCAL_LLM_MODEL"
  echo "  base_url:   default from \$LOCAL_LLM_BASE_URL"
  echo "  api_key:    default from \$LOCAL_LLM_API_KEY"
  echo "  --model NAME:          LLM model name"
  echo "  --base-url URL:        API endpoint URL"
  echo "  --api-key KEY:         API key"
  echo "  --disable-fact-event-memory: disable fact/event memory (enabled by default)"
  echo "  --memory-dir DIR:      memory persistence directory (default: ./memory_outputs)"
  echo "  --workers=N:           number of parallel workers (default: 10)"
  echo "  --method=N:            AP only — run a single method (-1, 1, or 2) instead of all three"
  exit 1
fi

# Build common Python arguments
PY_ARGS="--model \"$MODEL_NAME\" --base-url \"$BASE_URL\""
if [[ -n "$API_KEY" ]]; then
  PY_ARGS="$PY_ARGS --api-key \"$API_KEY\""
fi
if [[ -n "$ENABLE_FACT_EVENT_MEMORY" ]]; then
  PY_ARGS="$PY_ARGS --enable-fact-event-memory --memory-dir \"$MEMORY_DIR\""
fi
if [[ -n "$FORCE_REINDEX" ]]; then
  PY_ARGS="$PY_ARGS --force-reindex"
fi
if [[ -n "$WORKERS" ]]; then
  PY_ARGS="$PY_ARGS --workers $WORKERS"
fi
if [[ -n "$DAY_WORKERS" ]]; then
  PY_ARGS="$PY_ARGS --day-workers $DAY_WORKERS"
fi
if [[ -n "$LIMIT" ]]; then
  PY_ARGS="$PY_ARGS --limit $LIMIT"
fi

case "$TASK" in
  ds)
    echo "=== Multi-Agent DS Generation ==="
    eval python "$SCRIPT_DIR/modeling/multi_agent_ds.py" \
      $PY_ARGS \
      --inputdir "$SCRIPT_DIR/data/DS/input"

    # Find the latest run directory
    RUN_DIR=$(ls -dt "$SCRIPT_DIR/results/runs/"*_${MODEL_NAME}_ds 2>/dev/null | head -1)
    if [[ -z "$RUN_DIR" ]]; then
      echo "Error: No run directory found"
      exit 1
    fi
    echo "Run dir: $RUN_DIR"

    # Evaluate
    echo ""
    echo "=== Evaluation ==="
    python "$SCRIPT_DIR/evaluation/evaluate_ds.py" \
      --gen_dir "$RUN_DIR/final" \
      --gt_dir "$SCRIPT_DIR/data/DS/gold" \
      --score-dir "$RUN_DIR/scores"

    # Write summary.json
    echo ""
    echo "=== Summary ==="
    python -c "
import json, os
run_dir = '$RUN_DIR'
scores_dir = os.path.join(run_dir, 'scores')

# Read existing summary (contains cost info from Python pipeline)
summary_path = os.path.join(run_dir, 'summary.json')
if os.path.exists(summary_path):
    with open(summary_path) as fh:
        summary = json.load(fh)
else:
    summary = {}

summary['run_dir'] = run_dir
summary['task'] = 'ds'

for f in ['rouge_l.json', 'sapbert.json', 'total.json']:
    path = os.path.join(scores_dir, f)
    if os.path.exists(path):
        with open(path) as fh:
            summary[f.replace('.json', '')] = json.load(fh)

with open(summary_path, 'w') as fh:
    json.dump(summary, fh, indent=2, ensure_ascii=False)
print(f'Summary written to: {summary_path}')

# Print total scores
total = summary.get('total', {})
for metric, data in total.items():
    print(f'{metric}: {data[\"mean\"]*100:.2f}')

# Print cost (tokens + time)
cost = summary.get('cost', {})
if cost:
    ctotal = cost.get('total', {})
    cavg = cost.get('per_patient_avg', {})
    if ctotal:
        print(f'')
        print(f'=== Cost ===')
        print(f'Prompt tokens:     {ctotal.get(\"prompt_tokens\", 0):,}')
        print(f'Completion tokens: {ctotal.get(\"completion_tokens\", 0):,}')
        print(f'Total tokens:      {ctotal.get(\"total_tokens\", 0):,}')
        print(f'API calls:         {ctotal.get(\"calls\", 0)}')
        print(f'Total elapsed:     {ctotal.get(\"elapsed\", 0):.1f}s')
        if cavg:
            print(f'Avg elapsed/pt:    {cavg.get(\"elapsed\", 0):.1f}s')"
    ;;

  ap)
    echo "=== Multi-Agent AP Generation ==="

    TS=$(date +"%Y%m%d_%H%M%S")
    RUN_NAME="${TS}_${MODEL_NAME}_ap"
    RUN_DIR="$SCRIPT_DIR/results/runs/$RUN_NAME"

    echo "Run dir: $RUN_DIR"

    if [[ -n "$METHOD" ]]; then
      AP_METHODS=($METHOD)
    else
      AP_METHODS=(-1 1 2)
    fi
    for m in "${AP_METHODS[@]}"; do
      echo ""
      echo "--- Method $m ---"
      eval python "$SCRIPT_DIR/modeling/multi_agent_ap.py" \
        $PY_ARGS \
        --method $m \
        --inputdir "$SCRIPT_DIR/data/AP/input" \
        --run-name "$RUN_NAME"
    done

    # Evaluate all methods
    echo ""
    echo "=== Evaluation ==="
    python "$SCRIPT_DIR/evaluation/evaluate_ap.py" \
      --gen_dir "$RUN_DIR/final" \
      --gt_dir "$SCRIPT_DIR/data/AP/gold" \
      --score-dir "$RUN_DIR/scores"

    # Write summary.json
    echo ""
    echo "=== Summary ==="
    python -c "
import json, os
run_dir = '$RUN_DIR'
scores_dir = os.path.join(run_dir, 'scores')

# Read existing summary (contains cost info from Python pipeline)
summary_path = os.path.join(run_dir, 'summary.json')
if os.path.exists(summary_path):
    with open(summary_path) as fh:
        summary = json.load(fh)
else:
    summary = {}

summary['run_dir'] = run_dir
summary['task'] = 'ap'

for f in ['rouge_l.json', 'sapbert.json', 'total.json']:
    path = os.path.join(scores_dir, f)
    if os.path.exists(path):
        with open(path) as fh:
            summary[f.replace('.json', '')] = json.load(fh)

with open(summary_path, 'w') as fh:
    json.dump(summary, fh, indent=2, ensure_ascii=False)
print(f'Summary written to: {summary_path}')

total = summary.get('total', {})
for metric, data in total.items():
    print(f'{metric}: {data[\"mean\"]*100:.2f}')

# Print cost (tokens + time)
cost = summary.get('cost', {})
if cost:
    ctotal = cost.get('total', {})
    cavg = cost.get('per_patient_avg', {})
    if ctotal:
        print(f'')
        print(f'=== Cost ===')
        print(f'Prompt tokens:     {ctotal.get(\"prompt_tokens\", 0):,}')
        print(f'Completion tokens: {ctotal.get(\"completion_tokens\", 0):,}')
        print(f'Total tokens:      {ctotal.get(\"total_tokens\", 0):,}')
        print(f'API calls:         {ctotal.get(\"calls\", 0)}')
        print(f'Total elapsed:     {ctotal.get(\"elapsed\", 0):.1f}s')
        if cavg:
            print(f'Avg elapsed/pt:    {cavg.get(\"elapsed\", 0):.1f}s')"
    ;;

  ehrshot)
    echo "=== Multi-Agent EHRSHOT Prediction (v2 JSON Pipeline) ==="

    TS=$(date +"%Y%m%d_%H%M%S")
    RUN_NAME="${TS}_${MODEL_NAME}_ehrshot"
    RUN_DIR="$SCRIPT_DIR/results/runs/$RUN_NAME"

    echo "Run name: $RUN_NAME"

    eval python "$SCRIPT_DIR/modeling/multi_agent_ehrshot.py" \
      $PY_ARGS \
      --input_dir "$SCRIPT_DIR/data/ehrshot/input_new" \
      --gold_dir "$SCRIPT_DIR/data/ehrshot/gold_new" \
      --max_events 100 \
      --run-name "$RUN_NAME"

    # Evaluate
    echo ""
    echo "=== Evaluation ==="
    python "$SCRIPT_DIR/evaluation/evaluate_ehrshot.py" \
      --predictions "$RUN_DIR/final/all_predictions.json" \
      --output_dir "$RUN_DIR/scores"

    # Write summary.json
    echo ""
    echo "=== Summary ==="
    python -c "
import json, os
run_dir = '$RUN_DIR'
scores_dir = os.path.join(run_dir, 'scores')

# Read existing summary (contains cost info from Python pipeline)
summary_path = os.path.join(run_dir, 'summary.json')
if os.path.exists(summary_path):
    with open(summary_path) as fh:
        summary = json.load(fh)
else:
    summary = {}

summary['run_dir'] = run_dir
summary['task'] = 'ehrshot'
summary['pipeline_version'] = 2

# Load per-task and overall scores
for f in ['ehrshot_per_task.json', 'ehrshot_overall.json']:
    path = os.path.join(scores_dir, f)
    if os.path.exists(path):
        with open(path) as fh:
            key = f.replace('.json', '').replace('ehrshot_', '')
            summary[key] = json.load(fh)

with open(summary_path, 'w') as fh:
    json.dump(summary, fh, indent=2, ensure_ascii=False)
print(f'Summary written to: {summary_path}')

# Print per-task AUROC and AUPRC (primary), plus accuracy and F1
per_task = summary.get('per_task', {})
if per_task:
    for task, metrics in per_task.items():
        auroc = metrics.get('auroc', 0)
        auprc = metrics.get('auprc', 0)
        acc = metrics.get('accuracy', 0)
        f1 = metrics.get('f1')
        f1_str = f'{f1:.4f}' if f1 is not None else 'N/A'
        n = metrics.get('num_samples', '?')
        print(f'{task}: auroc={auroc:.4f} auprc={auprc:.4f} acc={acc:.4f} f1={f1_str} (n={n})')
else:
    print('No per-task scores available')

overall = summary.get('overall', {})
if overall:
    f1_ov = overall.get('f1')
    f1_ov_str = f'{f1_ov:.4f}' if f1_ov is not None else 'N/A'
    print(f'overall: auroc={overall.get(\"auroc\", 0):.4f} auprc={overall.get(\"auprc\", 0):.4f} acc={overall.get(\"accuracy\", 0):.4f} f1={f1_ov_str}')

# Print cost (tokens + time)
cost = summary.get('cost', {})
if cost:
    ctotal = cost.get('total', {})
    cavg = cost.get('per_patient_avg', {})
    if ctotal:
        print(f'')
        print(f'=== Cost ===')
        print(f'Prompt tokens:     {ctotal.get(\"prompt_tokens\", 0):,}')
        print(f'Completion tokens: {ctotal.get(\"completion_tokens\", 0):,}')
        print(f'Total tokens:      {ctotal.get(\"total_tokens\", 0):,}')
        print(f'API calls:         {ctotal.get(\"calls\", 0)}')
        print(f'Total elapsed:     {ctotal.get(\"elapsed\", 0):.1f}s')
        if cavg:
            print(f'Avg elapsed/pt:    {cavg.get(\"elapsed\", 0):.1f}s')"
    ;;

  *)
    echo "Error: Unknown task '$TASK'. Valid options: ds, ap, ehrshot"
    exit 1
    ;;
esac
