"""
LLM-as-a-Judge evaluation for 6 clinical summary quality metrics.

Evaluates generated discharge summaries against source notes and reference (gold) summaries
on: Overall Accuracy, Hallucination, Omission, Readability, Clinical Relevance, Specificity.

Usage:
    python evaluation/evaluate_med_metrics.py \
        --gen-dir results/runs/20260514_231820_deepseek-v4-flash_ds_dg/final \
        --input-dir data/DS/input \
        --gt-dir data/DS/gold \
        --score-dir results/runs/20260514_231820_deepseek-v4-flash_ds_dg/scores
"""

import argparse
import json
import os
import re
import sys
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROMPT_TEMPLATE_PATH = os.path.join(SCRIPT_DIR, "med_metrics_prompt.txt")

with open(PROMPT_TEMPLATE_PATH, "r") as f:
    PROMPT_TEMPLATE = f.read()

METRICS = [
    "overall_accuracy",
    "hallucination",
    "omission",
    "readability",
    "clinical_relevance",
    "specificity",
]

MAX_NOTES_CHARS = 12000
MAX_SUMMARY_CHARS = 8000
MAX_REFERENCE_CHARS = 12000


def read_file_text(file_path):
    with open(file_path, "r") as f:
        return f.read()


def read_csv_text(file_path):
    df = pd.read_csv(file_path)
    if "TEXT" not in df.columns:
        return ""
    texts = df["TEXT"].astype(str).tolist()
    return "\n\n".join(texts)


def collect_pairs(gen_dir, input_dir, gt_dir):
    pattern = re.compile(r"gensummary_(\d+)\.txt$")
    pairs = []

    for filename in sorted(os.listdir(gen_dir)):
        m = pattern.match(filename)
        if not m:
            continue
        rec_id = m.group(1)
        gen_path = os.path.join(gen_dir, filename)
        input_path = os.path.join(input_dir, f"24_both_{rec_id}.csv")
        gt_path = os.path.join(gt_dir, f"gtsummary_{rec_id}.txt")

        if not os.path.exists(input_path):
            print(f"  [WARN] Missing input for {rec_id}", flush=True)
            continue
        if not os.path.exists(gt_path):
            print(f"  [WARN] Missing gold for {rec_id}", flush=True)
            continue

        pairs.append((rec_id, gen_path, input_path, gt_path))
    return pairs


def build_prompt(source_notes, generated_summary, reference_summary):
    notes = source_notes[:MAX_NOTES_CHARS]
    summary = generated_summary[:MAX_SUMMARY_CHARS]
    reference = reference_summary[:MAX_REFERENCE_CHARS]
    prompt = PROMPT_TEMPLATE
    prompt = prompt.replace("{notes}", notes)
    prompt = prompt.replace("{summary_to_evaluate}", summary)
    prompt = prompt.replace("{reference_summary}", reference)
    return prompt


def extract_json_from_response(text):
    text_to_remove = ["<think>", "</think>", "```json", "```"]
    for token in text_to_remove:
        text = text.replace(token, "")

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


def create_client(base_url, api_key):
    return OpenAI(base_url=base_url, api_key=api_key)


def extract_json_from_llm_response(response_msg):
    raw = (response_msg.content or "").strip()
    scores = extract_json_from_response(raw)
    if scores is not None:
        return scores, raw

    reasoning = getattr(response_msg, "reasoning_content", None) or ""
    if reasoning:
        scores = extract_json_from_response(reasoning)
        if scores is not None:
            return scores, reasoning

    return None, raw or reasoning


def score_one_summary(client, model, prompt, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.01,
                max_tokens=8192,
                extra_body={"enable_thinking": False},
            )
            scores, raw = extract_json_from_llm_response(response.choices[0].message)
            if scores is not None:
                valid = True
                for m in METRICS:
                    v = scores.get(m)
                    if not isinstance(v, (int, float)) or v < 1 or v > 5:
                        valid = False
                        break
                if valid:
                    return scores, raw
            print(f"  [WARN] Invalid JSON (attempt {attempt+1}), retrying...", flush=True)
        except Exception as e:
            print(f"  [ERROR] API call failed (attempt {attempt+1}): {e}", flush=True)
            if attempt < max_retries - 1:
                time.sleep(3)
    return None, None


def aggregate_scores(all_per_file):
    totals = {m: [] for m in METRICS}
    for rec_id, scores in all_per_file.items():
        for m in METRICS:
            val = scores.get(m)
            if val is not None:
                totals[m].append(val)

    result = {}
    for m in METRICS:
        vals = totals[m]
        if vals:
            result[m] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "count": len(vals),
            }
        else:
            result[m] = {"mean": None, "std": None, "count": 0}
    return result


_print_lock = threading.Lock()


def _tsprint(*args, **kwargs):
    with _print_lock:
        print(*args, **kwargs, flush=True)


def process_one(rec_id, gen_path, input_path, gt_path, client, model, save_raw):
    try:
        source_notes = read_csv_text(input_path)
        generated = read_file_text(gen_path)
        reference = read_file_text(gt_path)

        prompt = build_prompt(source_notes, generated, reference)
        scores, raw = score_one_summary(client, model, prompt)

        if scores is None:
            return rec_id, None, None

        if save_raw:
            return rec_id, scores, raw
        return rec_id, scores, None
    except Exception as e:
        _tsprint(f"  [ERROR] {rec_id}: {e}")
        return rec_id, None, None


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate clinical summaries on 6 quality metrics via LLM judge."
    )
    parser.add_argument("--gen-dir", type=str, required=True,
                        help="Directory with generated summaries (gensummary_*.txt).")
    parser.add_argument("--input-dir", type=str, required=True,
                        help="Directory with source clinical notes (24_both_*.csv).")
    parser.add_argument("--gt-dir", type=str, required=True,
                        help="Directory with gold reference summaries (gtsummary_*.txt).")
    parser.add_argument("--score-dir", type=str, required=True,
                        help="Directory to save score JSONs.")
    parser.add_argument("--model", type=str, default="deepseek-v4-flash")
    parser.add_argument("--base-url", type=str, default="https://api.deepseek.com")
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit to first N patients (for testing).")
    parser.add_argument("--save-raw", action="store_true",
                        help="Save raw LLM responses for audit.")
    parser.add_argument("--workers", type=int, default=10,
                        help="Number of parallel workers (default: 10).")
    args = parser.parse_args()

    pairs = collect_pairs(args.gen_dir, args.input_dir, args.gt_dir)

    if args.limit:
        pairs = pairs[: args.limit]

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
        for rec_id, gen_path, input_path, gt_path in pairs:
            future = executor.submit(
                process_one, rec_id, gen_path, input_path, gt_path,
                client, args.model, args.save_raw
            )
            futures[future] = rec_id

        with tqdm(total=len(futures), desc="Scoring 6 metrics") as pbar:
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
                    per_file[rec_id_out] = {m: None for m in METRICS}
                else:
                    per_file[rec_id_out] = scores

                if raw:
                    raw_responses[rec_id_out] = raw

                pbar.update(1)

    total_scores = aggregate_scores(per_file)

    print("\n=== Clinical Summary Quality Metrics ===")
    n_success = len(pairs) - len(failed)
    print(f"Successfully scored: {n_success} / {len(pairs)}")
    if failed:
        print(f"Failed IDs: {failed}")
    print()

    metric_labels = {
        "overall_accuracy": "OVERALL ACCURACY",
        "hallucination": "HALLUCINATION (higher=less)",
        "omission": "OMISSION (higher=less)",
        "readability": "READABILITY",
        "clinical_relevance": "CLINICAL RELEVANCE",
        "specificity": "SPECIFICITY",
    }

    for m in METRICS:
        info = total_scores[m]
        label = metric_labels.get(m, m)
        if info["mean"] is not None:
            print(f"  {label:40s}: {info['mean']:.2f} +/- {info['std']:.2f}  (n={info['count']})")
        else:
            print(f"  {label:40s}: N/A")

    # Save
    os.makedirs(args.score_dir, exist_ok=True)

    per_file_path = os.path.join(args.score_dir, "med_metrics_per_file.json")
    with open(per_file_path, "w") as f:
        json.dump(per_file, f, indent=2, ensure_ascii=False)

    total_path = os.path.join(args.score_dir, "med_metrics_total.json")
    with open(total_path, "w") as f:
        json.dump(total_scores, f, indent=2, ensure_ascii=False)

    print(f"\nScores saved to: {args.score_dir}")
    print(f"  - {per_file_path}")
    print(f"  - {total_path}")

    if args.save_raw and raw_responses:
        raw_path = os.path.join(args.score_dir, "med_metrics_raw_responses.json")
        with open(raw_path, "w") as f:
            json.dump(raw_responses, f, indent=2, ensure_ascii=False)
        print(f"  - {raw_path}")


if __name__ == "__main__":
    main()
