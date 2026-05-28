#!/usr/bin/env bash
#
# Multi-Agent Clinical Reasoning System — evaluate.sh
# Usage: ./evaluate.sh <task> <run_dir>
#
# If run_dir is provided, evaluates that specific run and saves scores to its scores/ dir.
# Otherwise uses the latest run directory.

TASK=$1
RUN_DIR=$2
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "$TASK" ]]; then
  echo "Usage: $0 <task> [run_dir]"
  echo "  task: ds | ap | ehrshot"
  echo "  run_dir (optional): path to a specific run directory"
  exit 1
fi

case "$TASK" in
  ds)
    if [[ -z "$RUN_DIR" ]]; then
      RUN_DIR=$(ls -dt "$SCRIPT_DIR/results/runs/"*_ds 2>/dev/null | head -1)
    fi
    if [[ -z "$RUN_DIR" || ! -d "$RUN_DIR" ]]; then
      echo "Error: No DS run directory found"
      exit 1
    fi
    echo "Evaluating DS run: $RUN_DIR"
    mkdir -p "$RUN_DIR/scores"
    python "$SCRIPT_DIR/evaluation/evaluate_ds.py" \
      --gen_dir "$RUN_DIR/final" \
      --gt_dir "$SCRIPT_DIR/data/DS/gold" \
      --score-dir "$RUN_DIR/scores"

    # Update summary.json
    python -c "
import json, os
run_dir = '$RUN_DIR'
scores_dir = os.path.join(run_dir, 'scores')
summary_path = os.path.join(run_dir, 'summary.json')
summary = {}
if os.path.exists(summary_path):
    with open(summary_path) as f: summary = json.load(f)
summary['run_dir'] = run_dir
summary['task'] = 'ds'
for f in ['rouge_l.json', 'sapbert.json', 'total.json']:
    path = os.path.join(scores_dir, f)
    if os.path.exists(path):
        with open(path) as fh: summary[f.replace('.json', '')] = json.load(fh)
with open(summary_path, 'w') as fh:
    json.dump(summary, fh, indent=2, ensure_ascii=False)
print(f'Summary updated: {summary_path}')
"
    ;;

  ap)
    if [[ -z "$RUN_DIR" ]]; then
      RUN_DIR=$(ls -dt "$SCRIPT_DIR/results/runs/"*_ap 2>/dev/null | head -1)
    fi
    if [[ -z "$RUN_DIR" || ! -d "$RUN_DIR" ]]; then
      echo "Error: No AP run directory found"
      exit 1
    fi
    echo "Evaluating AP run: $RUN_DIR"
    mkdir -p "$RUN_DIR/scores"
    python "$SCRIPT_DIR/evaluation/evaluate_ap.py" \
      --gen_dir "$RUN_DIR/final" \
      --gt_dir "$SCRIPT_DIR/data/AP/gold" \
      --score-dir "$RUN_DIR/scores"

    # Update summary.json
    python -c "
import json, os
run_dir = '$RUN_DIR'
scores_dir = os.path.join(run_dir, 'scores')
summary_path = os.path.join(run_dir, 'summary.json')
summary = {}
if os.path.exists(summary_path):
    with open(summary_path) as f: summary = json.load(f)
summary['run_dir'] = run_dir
summary['task'] = 'ap'
for f in ['rouge_l.json', 'sapbert.json', 'total.json']:
    path = os.path.join(scores_dir, f)
    if os.path.exists(path):
        with open(path) as fh: summary[f.replace('.json', '')] = json.load(fh)
with open(summary_path, 'w') as fh:
    json.dump(summary, fh, indent=2, ensure_ascii=False)
print(f'Summary updated: {summary_path}')
"
    ;;

  ehrshot)
    if [[ -z "$RUN_DIR" ]]; then
      RUN_DIR=$(ls -dt "$SCRIPT_DIR/results/runs/"*_ehrshot 2>/dev/null | head -1)
    fi
    if [[ -z "$RUN_DIR" || ! -d "$RUN_DIR" ]]; then
      echo "Error: No EHRSHOT run directory found"
      exit 1
    fi
    echo "Evaluating EHRSHOT run: $RUN_DIR"
    mkdir -p "$RUN_DIR/scores"
    python "$SCRIPT_DIR/evaluation/evaluate_ehrshot.py" \
      --predictions "$RUN_DIR/final/all_predictions.json" \
      --output_dir "$RUN_DIR/scores"

    # Update summary.json
    python -c "
import json, os
run_dir = '$RUN_DIR'
scores_dir = os.path.join(run_dir, 'scores')
summary_path = os.path.join(run_dir, 'summary.json')
summary = {}
if os.path.exists(summary_path):
    with open(summary_path) as f: summary = json.load(f)
summary['run_dir'] = run_dir
summary['task'] = 'ehrshot'
for f in ['ehrshot_per_task.json', 'ehrshot_overall.json']:
    path = os.path.join(scores_dir, f)
    if os.path.exists(path):
        with open(path) as fh:
            key = f.replace('.json', '').replace('ehrshot_', '')
            summary[key] = json.load(fh)
with open(summary_path, 'w') as fh:
    json.dump(summary, fh, indent=2, ensure_ascii=False)
print(f'Summary updated: {summary_path}')

per_task = summary.get('per_task', {})
for task, metrics in per_task.items():
    auroc = metrics.get('auroc', 0)
    auprc = metrics.get('auprc', 0)
    acc = metrics.get('accuracy', 0)
    f1 = metrics.get('f1')
    if isinstance(acc, dict):
        acc_str = f'{acc[\"mean\"]:.4f}±{acc[\"std\"]:.4f}' if acc.get(\"mean\") is not None else 'N/A'
    else:
        acc_str = f'{acc:.4f}'
    if isinstance(f1, dict):
        f1_str = f'{f1[\"mean\"]:.4f}±{f1[\"std\"]:.4f}' if f1.get(\"mean\") is not None else 'N/A'
    elif f1 is not None:
        f1_str = f'{f1:.4f}'
    else:
        f1_str = 'N/A'
    print(f'{task}: auroc={auroc:.4f} auprc={auprc:.4f} acc={acc_str} f1={f1_str}')
"
    ;;

  pdsqi9)
    # Usage: ./evaluate.sh pdsqi9 <ds|ap> <run_dir>
    SUBTASK=$2
    RUN_DIR=$3
    if [[ -z "$SUBTASK" ]]; then
      echo "Usage: $0 pdsqi9 <ds|ap> <run_dir>"
      echo "  ds|ap: subtask type"
      echo "  run_dir: path to a specific run directory"
      exit 1
    fi
    if [[ -z "$RUN_DIR" ]]; then
      echo "Error: run_dir required for pdsqi9"
      exit 1
    fi

    case "$SUBTASK" in
      ds)
        GEN_DIR="$RUN_DIR/final"
        INPUT_DIR="$SCRIPT_DIR/data/DS/input"
        ;;
      ap)
        GEN_DIR="$RUN_DIR/final/method-1"
        INPUT_DIR="$SCRIPT_DIR/data/AP/input"
        ;;
      *)
        echo "Error: Unknown pdsqi9 subtask '$SUBTASK'. Valid: ds, ap"
        exit 1
        ;;
    esac

    if [[ ! -d "$GEN_DIR" ]]; then
      echo "Error: Generated directory not found: $GEN_DIR"
      exit 1
    fi

    echo "=== PDSQI-9 Evaluation ==="
    echo "  Subtask: $SUBTASK"
    echo "  Run dir: $RUN_DIR"
    echo "  Gen dir: $GEN_DIR"
    echo ""

    mkdir -p "$RUN_DIR/scores"

    python "$SCRIPT_DIR/evaluation/evaluate_pdsqi9.py" \
      --task "$SUBTASK" \
      --gen-dir "$GEN_DIR" \
      --input-dir "$INPUT_DIR" \
      --score-dir "$RUN_DIR/scores" \
      --save-raw \
      --workers 10

    # Update summary.json with pdsqi9 results
    python -c "
import json, os
run_dir = '$RUN_DIR'
scores_dir = os.path.join(run_dir, 'scores')
summary_path = os.path.join(run_dir, 'summary.json')
summary = {}
if os.path.exists(summary_path):
    with open(summary_path) as f:
        summary = json.load(f)
summary['run_dir'] = run_dir
summary['task'] = summary.get('task', '$SUBTASK')
for f in ['pdsqi9_total.json', 'pdsqi9_per_file.json']:
    path = os.path.join(scores_dir, f)
    if os.path.exists(path):
        with open(path) as fh:
            key = f.replace('.json', '').replace('pdsqi9_', 'pdsqi9_')
            summary[f.replace('.json', '')] = json.load(fh)
with open(summary_path, 'w') as fh:
    json.dump(summary, fh, indent=2, ensure_ascii=False)
print(f'Summary updated: {summary_path}')
"
    echo ""
    echo "PDSQI-9 evaluation complete."
    ;;

  *)
    echo "Error: Unknown task '$TASK'. Valid options: ds, ap, ehrshot, pdsqi9"
    exit 1
    ;;
esac
