#!/usr/bin/env bash
#
# Data extraction pipeline — extract.sh
# Usage: ./extract.sh [--sample-size N] [--data-dir DIR]
#
# 1. Filters MIMIC-III to target cohort (age >= 65, LOS > 3d, alive)
# 2. Builds DS patient timelines (last 24h before discharge)
# 3. Builds AP patient timelines (full stay, grouped by ICU day)
# 4. Splits each task: 1/10 → data/memory/<task>/ (fact/event memory index)
#                      9/10 → data/<task>/input/   (inference)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAMPLE_SIZE=2000
DATA_DIR="data/MIMIC-III"
SEED=42

while [ $# -gt 0 ]; do
  case "$1" in
    --sample-size)
      shift
      SAMPLE_SIZE="$1"
      ;;
    --sample-size=*) SAMPLE_SIZE="${1#*=}" ;;
    --data-dir)
      shift
      DATA_DIR="$1"
      ;;
    --data-dir=*) DATA_DIR="${1#*=}" ;;
    --seed)
      shift
      SEED="$1"
      ;;
    --seed=*) SEED="${1#*=}" ;;
    *)
      echo "Unknown option: $1"
      echo "Usage: $0 [--sample-size N] [--data-dir DIR] [--seed N]"
      exit 1
      ;;
  esac
  shift
done

echo "=== Step 1/4: Target Population ==="
python "$SCRIPT_DIR/extract/get_target_population.py" \
  --sample_size "$SAMPLE_SIZE" \
  --data_dir "$DATA_DIR"

echo ""
echo "=== Step 2/4: DS Chronologies ==="
DS_ALL_DIR="$SCRIPT_DIR/data/DS/all"
DS_INPUT_DIR="$SCRIPT_DIR/data/DS/input"
DS_MEMORY_DIR="$SCRIPT_DIR/data/memory/DS"
DS_GOLD_DIR="$SCRIPT_DIR/data/DS/gold"

mkdir -p "$DS_ALL_DIR" "$DS_GOLD_DIR"

python "$SCRIPT_DIR/extract/get_chronologies_DS.py" \
  --data_dir "$DATA_DIR" \
  --output_dir "$DS_ALL_DIR" \
  --gold_dir "$DS_GOLD_DIR"

echo ""
echo "=== Step 3/4: AP Chronologies ==="
AP_ALL_DIR="$SCRIPT_DIR/data/AP/all"
AP_INPUT_DIR="$SCRIPT_DIR/data/AP/input"
AP_MEMORY_DIR="$SCRIPT_DIR/data/memory/AP"
AP_GOLD_DIR="$SCRIPT_DIR/data/AP/gold"

mkdir -p "$AP_ALL_DIR" "$AP_GOLD_DIR"

python "$SCRIPT_DIR/extract/get_chronologies_AP.py" \
  --data_dir "$DATA_DIR" \
  --output_dir "$AP_ALL_DIR" \
  --gold_dir "$AP_GOLD_DIR"

echo ""
echo "=== Step 4/4: Split into memory (1/10) and input (9/10) ==="

split_data() {
  local all_dir="$1"
  local memory_dir="$2"
  local input_dir="$3"
  local task_name="$4"

  mkdir -p "$memory_dir" "$input_dir"

  # Collect all CSV files
  mapfile -t files < <(ls "$all_dir"/*.csv 2>/dev/null)
  local total="${#files[@]}"

  if [ "$total" -eq 0 ]; then
    echo "  [$task_name] No CSV files found in $all_dir"
    return
  fi

  # Deterministic shuffle with seed
  local shuffled
  shuffled=$(for f in "${files[@]}"; do echo "$f"; done | shuf --random-source=<(python -c "import random; random.seed($SEED); [print(random.random()) for _ in range($total)]"))

  local mem_count=$(( (total + 9) / 10 ))  # ceil(total/10), at least 1
  if [ "$mem_count" -lt 1 ]; then
    mem_count=1
  fi

  local i=0
  while IFS= read -r f; do
    if [ "$i" -lt "$mem_count" ]; then
      cp "$f" "$memory_dir/"
    else
      cp "$f" "$input_dir/"
    fi
    i=$((i + 1))
  done <<< "$shuffled"

  echo "  [$task_name] $total patients: $mem_count → memory, $((total - mem_count)) → input"
}

split_data "$DS_ALL_DIR" "$DS_MEMORY_DIR" "$DS_INPUT_DIR" "DS"
split_data "$AP_ALL_DIR" "$AP_MEMORY_DIR" "$AP_INPUT_DIR" "AP"

echo ""
echo "=== Done ==="
echo "DS:  input=$(ls "$DS_INPUT_DIR"/*.csv 2>/dev/null | wc -l)  memory=$(ls "$DS_MEMORY_DIR"/*.csv 2>/dev/null | wc -l)  gold=$(ls "$DS_GOLD_DIR"/*.txt 2>/dev/null | wc -l)"
echo "AP:  input=$(ls "$AP_INPUT_DIR"/*.csv 2>/dev/null | wc -l)  memory=$(ls "$AP_MEMORY_DIR"/*.csv 2>/dev/null | wc -l)  gold=$(ls "$AP_GOLD_DIR"/*.csv 2>/dev/null | wc -l)"
echo ""
echo "Memory dirs:  $DS_MEMORY_DIR / $AP_MEMORY_DIR"
echo "Input dirs:   $DS_INPUT_DIR / $AP_INPUT_DIR"
