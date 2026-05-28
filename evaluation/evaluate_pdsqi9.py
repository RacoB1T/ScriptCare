"""
PDSQI-9 LLM-as-a-Judge Evaluation Script

Evaluates generated clinical summaries using the PDSQI-9 rubric via an LLM judge.
Supports DS (Discharge Summary) and AP (Assessment & Plan) tasks.

Usage:
    python evaluation/evaluate_pdsqi9.py \
        --task ds \
        --gen-dir results/runs/20260514_225428_deepseek-v4-flash_ds/final \
        --input-dir data/DS/input \
        --score-dir results/runs/20260514_225428_deepseek-v4-flash_ds/scores

    python evaluation/evaluate_pdsqi9.py \
        --task ap \
        --gen-dir results/runs/20260515_120433_deepseek-v4-flash_ap/final/method-1 \
        --input-dir data/AP/input \
        --score-dir results/runs/20260515_120433_deepseek-v4-flash_ap/scores
"""

import argparse
import json
import os
import re
import sys
import time
import pandas as pd
import numpy as np
from tqdm import tqdm
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROMPT_TEMPLATE_PATH = os.path.join(SCRIPT_DIR, "pdsqi9_prompt_template.txt")

with open(PROMPT_TEMPLATE_PATH, "r") as f:
    PROMPT_TEMPLATE = f.read()

PDSQI9_DIMENSIONS = [
    "citation", "accurate", "thorough", "useful", "organized",
    "comprehensible", "succinct", "abstraction", "synthesized",
    "voice_summ", "voice_note",
]

MAX_NOTES_CHARS = 12000
MAX_SUMMARY_CHARS = 8000

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def read_file_text(file_path):
    with open(file_path, "r") as f:
        return f.read()


def read_csv_text(file_path):
    """Read a CSV and concatenate all TEXT column values."""
    df = pd.read_csv(file_path)
    if "TEXT" not in df.columns:
        return ""
    texts = df["TEXT"].astype(str).tolist()
    return "\n\n".join(texts)


def collect_ds_pairs(gen_dir, input_dir):
    """Match gensummary_{id}.txt with 24_both_{id}.csv."""
    pairs = []
    pattern = re.compile(r"gensummary_(\d+)\.txt$")

    for filename in sorted(os.listdir(gen_dir)):
        m = pattern.match(filename)
        if not m:
            continue
        rec_id = m.group(1)
        gen_path = os.path.join(gen_dir, filename)
        input_path = os.path.join(input_dir, f"24_both_{rec_id}.csv")
        if not os.path.exists(input_path):
            print(f"  [WARN] Missing input file for {rec_id}", flush=True)
            continue
        pairs.append((rec_id, gen_path, input_path))
    return pairs


def collect_ap_pairs(gen_dir, input_dir):
    """Match genpns_{id}.csv with input_{id}.csv."""
    pairs = []
    pattern = re.compile(r"genpns_(\d+)\.csv$")

    for filename in sorted(os.listdir(gen_dir)):
        m = pattern.match(filename)
        if not m:
            continue
        rec_id = m.group(1)
        gen_path = os.path.join(gen_dir, filename)
        input_path = os.path.join(input_dir, f"input_{rec_id}.csv")
        if not os.path.exists(input_path):
            print(f"  [WARN] Missing input file for {rec_id}", flush=True)
            continue
        pairs.append((rec_id, gen_path, input_path))
    return pairs


def build_prompt(source_notes, generated_summary, target_specialty):
    notes = source_notes[:MAX_NOTES_CHARS]
    summary = generated_summary[:MAX_SUMMARY_CHARS]
    prompt = PROMPT_TEMPLATE
    prompt = prompt.replace("{notes}", notes)
    prompt = prompt.replace("{summary_to_evaluate}", summary)
    prompt = prompt.replace("{target_specialty}", target_specialty)
    return prompt


# ---------------------------------------------------------------------------
# JSON extraction (robust against markdown fences, think tags, etc.)
# ---------------------------------------------------------------------------


def extract_json_from_response(text):
    """Extract a JSON object from the LLM response text."""
    # Remove <｜end▁of▁thinking｜> = text.strip()

    # Remove <｜end▁of▁thinking｜> = text.strip()
    text_to_remove = ["<think>", "</think>", "```json", "```"]
    for token in text_to_remove:
        text = text.replace(token, "")

    # Try to find JSON object via brace matching
    brace_start = text.find("{")
    if brace_start == -1:
        return None

    depth = 0
    for i in range(brace_start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                json_str = text[brace_start : i + 1]
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    return None
    return None


# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------


def create_client(base_url, api_key):
    return OpenAI(base_url=base_url, api_key=api_key)


def extract_json_from_llm_response(response_msg):
    """Extract JSON from LLM response, checking content first then reasoning_content."""
    # Try the main content field first
    raw = (response_msg.content or "").strip()
    scores = extract_json_from_response(raw)
    if scores is not None:
        return scores, raw

    # DeepSeek V4 puts output in reasoning_content when thinking mode is active
    reasoning = getattr(response_msg, "reasoning_content", None) or ""
    if reasoning:
        scores = extract_json_from_response(reasoning)
        if scores is not None:
            return scores, reasoning

    return None, raw or reasoning


def score_one_summary(client, model, prompt, max_retries=3):
    """Send prompt to LLM, return parsed PDSQI-9 scores dict or None."""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": prompt},
                ],
                temperature=0.01,
                max_tokens=4096,
            )
            scores, raw = extract_json_from_llm_response(response.choices[0].message)
            if scores is not None:
                return scores, raw
            print(f"  [WARN] Could not parse JSON (attempt {attempt+1}), retrying...", flush=True)
        except Exception as e:
            print(f"  [ERROR] API call failed (attempt {attempt+1}): {e}", flush=True)
            if attempt < max_retries - 1:
                time.sleep(3)
    return None, None


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def aggregate_scores(all_per_file):
    """Compute per-dimension mean and std across all files."""
    totals = {dim: [] for dim in PDSQI9_DIMENSIONS}
    for rec_id, scores in all_per_file.items():
        for dim in PDSQI9_DIMENSIONS:
            val = scores.get(dim)
            if val is not None:
                totals[dim].append(val)

    result = {}
    for dim in PDSQI9_DIMENSIONS:
        vals = totals[dim]
        if vals:
            result[dim] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "count": len(vals),
            }
        else:
            result[dim] = {"mean": None, "std": None, "count": 0}
    return result


# ---------------------------------------------------------------------------
# Parallel scoring worker
# ---------------------------------------------------------------------------


_print_lock = threading.Lock()


def _tsprint(*args, **kwargs):
    with _print_lock:
        print(*args, **kwargs, flush=True)


def process_one(rec_id, gen_path, input_path, target_specialty, client, model,
                task_type, save_raw):
    """Load data, build prompt, score, return (rec_id, scores_dict, raw_response_or_None)."""
    try:
        if task_type == "ds":
            source_notes = read_csv_text(input_path)
            generated = read_file_text(gen_path)
        else:
            source_notes = read_csv_text(input_path)
            generated = read_csv_text(gen_path)

        prompt = build_prompt(source_notes, generated, target_specialty)
        scores, raw = score_one_summary(client, model, prompt)

        if scores is None:
            return rec_id, None, None

        if save_raw:
            return rec_id, scores, raw
        return rec_id, scores, None
    except Exception as e:
        _tsprint(f"  [ERROR] {rec_id}: {e}")
        return rec_id, None, None


def preload_pairs(pairs, target_specialty, task_type):
    """Pre-build prompts for progress estimation. Returns list of prompt dicts."""
    # Just validate and count — actual loading happens in process_one
    return pairs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="PDSQI-9 LLM-as-a-Judge evaluation for clinical summaries."
    )
    parser.add_argument("--task", type=str, required=True, choices=["ds", "ap"])
    parser.add_argument("--gen-dir", type=str, required=True,
                        help="Directory with generated summaries.")
    parser.add_argument("--input-dir", type=str, required=True,
                        help="Directory with source clinical notes.")
    parser.add_argument("--score-dir", type=str, required=True,
                        help="Directory to save PDSQI-9 score JSONs.")
    parser.add_argument("--model", type=str, default="deepseek-v4-flash")
    parser.add_argument("--base-url", type=str, default="https://api.deepseek.com")
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--target-specialty", type=str, default=None,
                        help="Target clinician specialty (default: general medicine for DS, critical care for AP).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit to first N patients (for testing).")
    parser.add_argument("--save-raw", action="store_true",
                        help="Save raw LLM responses for audit.")
    parser.add_argument("--workers", type=int, default=10,
                        help="Number of parallel workers (default: 10).")
    args = parser.parse_args()

    # Resolve target specialty
    if args.target_specialty:
        target_specialty = args.target_specialty
    elif args.task == "ds":
        target_specialty = "general medicine"
    else:
        target_specialty = "critical care"

    # Collect file pairs
    if args.task == "ds":
        pairs = collect_ds_pairs(args.gen_dir, args.input_dir)
    else:
        pairs = collect_ap_pairs(args.gen_dir, args.input_dir)

    if args.limit:
        pairs = pairs[: args.limit]

    print(f"Task: {args.task}")
    print(f"Target specialty: {target_specialty}")
    print(f"Matched pairs: {len(pairs)}")
    print(f"Model: {args.model}")
    print(f"Base URL: {args.base_url}")
    print(f"Workers: {args.workers}")
    print()

    if not pairs:
        print("[ERROR] No file pairs found.")
        sys.exit(1)

    client = create_client(args.base_url, args.api_key)

    per_file = {}
    raw_responses = {}
    failed = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {}
        for rec_id, gen_path, input_path in pairs:
            future = executor.submit(
                process_one, rec_id, gen_path, input_path,
                target_specialty, client, args.model, args.task, args.save_raw
            )
            futures[future] = rec_id

        with tqdm(total=len(futures), desc="PDSQI-9 scoring") as pbar:
            for future in as_completed(futures):
                rec_id = futures[future]
                try:
                    rec_id_out, scores, raw = future.result()
                except Exception as e:
                    _tsprint(f"  [ERROR] {rec_id}: {e}")
                    scores = None
                    raw = None
                    rec_id_out = rec_id

                if scores is None:
                    failed.append(rec_id_out)
                    per_file[rec_id_out] = {dim: None for dim in PDSQI9_DIMENSIONS}
                else:
                    per_file[rec_id_out] = scores

                if raw:
                    raw_responses[rec_id_out] = raw

                pbar.update(1)

    # Aggregate
    total_scores = aggregate_scores(per_file)

    # Print summary
    print("\n=== PDSQI-9 Scores ===")
    print(f"Successfully scored: {len(pairs) - len(failed)} / {len(pairs)}")
    if failed:
        print(f"Failed IDs: {failed}")
    print()
    for dim in PDSQI9_DIMENSIONS:
        info = total_scores[dim]
        if info["mean"] is not None:
            print(f"  {dim:20s}: {info['mean']:.2f} ± {info['std']:.2f}  (n={info['count']})")
        else:
            print(f"  {dim:20s}: N/A")

    # Save scores
    os.makedirs(args.score_dir, exist_ok=True)

    per_file_path = os.path.join(args.score_dir, "pdsqi9_per_file.json")
    with open(per_file_path, "w") as f:
        json.dump(per_file, f, indent=2, ensure_ascii=False)

    total_path = os.path.join(args.score_dir, "pdsqi9_total.json")
    with open(total_path, "w") as f:
        json.dump(total_scores, f, indent=2, ensure_ascii=False)

    print(f"\nScores saved to: {args.score_dir}")
    print(f"  - {per_file_path}")
    print(f"  - {total_path}")

    if args.save_raw and raw_responses:
        raw_path = os.path.join(args.score_dir, "pdsqi9_raw_responses.json")
        with open(raw_path, "w") as f:
            json.dump(raw_responses, f, indent=2, ensure_ascii=False)
        print(f"  - {raw_path}")


if __name__ == "__main__":
    main()
