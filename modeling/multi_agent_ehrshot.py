#!/usr/bin/env python3
"""
Multi-Agent EHRSHOT Prediction Pipeline.

Runs the 5-agent cognitive architecture (Forager → Script Builder →
Fast Reasoner → Verifier → Output Generator) on EHRSHOT disease prediction tasks.

Usage:
    python multi_agent_ehrshot.py \
        --input_dir /home/qluai/lzy/med/data/ehrshot/input \
        --gold_dir /home/qluai/lzy/med/data/ehrshot/gold \
        --tasks celiac,acute_mi \
        --max_patients 10 \
        --max_events 100 \
        --skip_forager
"""

import argparse
import json
import os
import sys
import time
import logging
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from coordinator import Coordinator, build_fact_event_memory
from parallel_engine import parallel_process
from results_manager import RunResults
from ehrshot_utils import (
    TASK_CONFIG,
    EHRShotPatientSummaryBuilder,
    load_gold_labels,
    parse_prediction_from_json,
    ensure_prediction_record,
)
from ehrshot_schemas import parse_json_safe
from local_llm_client import reset_usage, get_usage

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_patient_ids(input_dir: str) -> List[int]:
    """Return sorted list of patient IDs from input directory."""
    ids = []
    for fname in os.listdir(input_dir):
        if fname.endswith(".csv"):
            try:
                ids.append(int(fname.replace(".csv", "")))
            except ValueError:
                pass
    return sorted(ids)


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-Agent EHRSHOT Prediction Pipeline")
    parser.add_argument("--input_dir", type=str, default="/home/qluai/lzy/med/data/ehrshot/input")
    parser.add_argument("--gold_dir", type=str, default="/home/qluai/lzy/med/data/ehrshot/gold")
    parser.add_argument("--gold_input_dir", type=str, default="data/memory/ehrshot",
                        help="Directory for fact/event memory EHR data (default: data/memory/ehrshot). ")
    parser.add_argument("--tasks", type=str, default="celiac,acute_mi,hyperlipidemia,hypertension,lupus,pancreatic_cancer",
                        help="Comma-separated task keys")
    parser.add_argument("--max_patients", type=int, default=200)
    parser.add_argument("--limit", "-n", type=int, default=None,
                        help="limit number of patients (overrides --max_patients)")
    parser.add_argument("--max_events", type=int, default=100,
                        help="Max events to include in EHR summary (-1 for all)")
    parser.add_argument("--skip_forager", action="store_true",
                        help="Skip Forager and pass raw EHR directly to Script Builder")
    parser.add_argument("--skip_script", action="store_true",
                        help="Skip Script Builder and pass forager output directly")
    parser.add_argument("--skip_fast_reasoner", action="store_true",
                        help="Skip Fast Reasoner and pass empty candidates to Verifier")
    parser.add_argument("--skip_verifier", action="store_true",
                        help="Skip Verifier and pass System 1 output directly to Output Generator")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--base-url", "--base_url", dest="base_url", type=str, default=None)
    parser.add_argument("--api-key", "--api_key", dest="api_key", type=str, default=None)
    parser.add_argument("--run-name", "--run_name", dest="run_name", type=str, default=None)
    parser.add_argument("--use-legacy", action="store_true",
                        help="Use legacy text-based pipeline instead of v2 JSON pipeline")
    # Fact/Event memory
    parser.add_argument("--enable-fact-event-memory", action="store_true",
                        help="extract facts and events from training data and inject retrieved examples into downstream agents")
    parser.add_argument("--gold-max-pairs", type=int, default=500,
                        help="maximum number of gold pairs to index (default: 500)")
    parser.add_argument("--memory-dir", type=str, default="./memory_outputs",
                        help="directory for memory persistence (default: ./memory_outputs)")
    parser.add_argument("--memory-embedding", type=str,
                        default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
                        help="embedding model for memory (default: SapBERT)")
    parser.add_argument("--force-reindex", action="store_true",
                        help="rebuild gold memory index from scratch")
    parser.add_argument("--gold-score-threshold", type=float, default=0.3,
                        help="cosine similarity threshold for gold retrieval (default: 0.3)")
    parser.add_argument(
        "--workers", type=int, default=10,
        help="number of parallel workers for disease-patient processing (default: 10)")
    parser.add_argument(
        "--enable-cot",
        action="store_true",
        help="enable Chain-of-Thought reasoning for all agents",
    )
    parser.add_argument(
        "--approach",
        type=str,
        default=None,
        help="approach label for run directory naming (e.g., cot, dg, rag)",
    )
    return parser.parse_args()


def _format_ehrshot_gold_text(task_key: str, task_info: dict, label: int) -> str:
    """Format a binary gold label as structured gold text for ClinicalMemory.

    Uses TASK_CONFIG disease metadata to create a rich few-shot reference
    that includes risk factors, symptoms, labs, and medications.
    """
    prediction_str = "POSITIVE (1)" if label == 1 else "NEGATIVE (0)"
    return (
        f"Disease: {task_info['name']}\n"
        f"Ground Truth Prediction: {prediction_str}\n"
        f"Description: {task_info['description']}\n"
        f"Base Rate: {task_info.get('base_rate', 'unknown')}\n"
        f"Key Risk Factors: {', '.join(task_info.get('key_risk_factors', []))}\n"
        f"Key Symptoms: {', '.join(task_info.get('key_symptoms', []))}\n"
        f"Key Labs: {', '.join(task_info.get('key_labs', []))}\n"
        f"Key Medications: {', '.join(task_info.get('key_medications', []))}\n"
    )


def main():
    args = parse_args()

    # Reset global usage counter and record start time
    reset_usage()
    t_start = time.time()

    task_keys = [t.strip() for t in args.tasks.split(",") if t.strip() in TASK_CONFIG]
    if not task_keys:
        logger.error("No valid tasks specified. Available: %s", list(TASK_CONFIG.keys()))
        sys.exit(1)

    patient_ids = load_patient_ids(args.input_dir)
    max_n = args.limit if args.limit is not None else args.max_patients
    patient_ids = patient_ids[: min(max_n, len(patient_ids))]
    logger.info("Loaded %d patients from %s (using %d)", len(patient_ids), args.input_dir, len(patient_ids))

    # --- Load gold labels for all tasks ---
    gold = {}
    for tk in task_keys:
        gold[tk] = load_gold_labels(args.gold_dir, tk)
        logger.info("Gold %s: %d labels for %d patients", tk, len(gold[tk]), gold[tk]["patient_id"].nunique())

    # --- Build patient summaries ---
    logger.info("Building EHR summaries (max_events=%d)...", args.max_events)
    summary_builder = EHRShotPatientSummaryBuilder(
        input_dir=args.input_dir,
        patient_ids=patient_ids,
        max_events=args.max_events,
    )

    # --- Fact/Event memory (extract facts & events from training set) ---
    fact_event_memory = None
    if args.enable_fact_event_memory:
        memory_docs = []
        memory_input_dir = args.gold_input_dir or args.input_dir
        memory_patient_ids = load_patient_ids(memory_input_dir)
        print(f"Building fact/event memory for {len(task_keys)} diseases "
              f"from {len(memory_patient_ids)} patients in {memory_input_dir}...")

        memory_summary_builder = EHRShotPatientSummaryBuilder(
            input_dir=memory_input_dir,
            patient_ids=memory_patient_ids,
            max_events=args.max_events,
        )

        for tk in task_keys:
            gdf = gold[tk]
            tk_rows = gdf[gdf["patient_id"].isin(memory_patient_ids)].copy()

            for _, row in tqdm(tk_rows.iterrows(), desc=f"  {tk}", total=len(tk_rows)):
                pid = int(row["patient_id"])
                pred_time = str(row["prediction_time"])

                ehr_text = memory_summary_builder.build_summary(pid, pred_time)
                if not ehr_text or ehr_text.startswith("No EHR"):
                    continue

                # Chunk into 10-line windows
                lines = ehr_text.strip().split("\n")
                for i in range(0, len(lines), 10):
                    chunk = "\n".join(lines[i:i + 10]).strip()
                    if chunk:
                        memory_docs.append(chunk)
                        if len(memory_docs) >= args.gold_max_pairs:
                            break
                if len(memory_docs) >= args.gold_max_pairs:
                    break
            if len(memory_docs) >= args.gold_max_pairs:
                break

        print(f"Building fact/event memory from {len(memory_docs)} chunks "
              f"across {len(task_keys)} diseases")
        fact_event_memory = build_fact_event_memory(
            docs=memory_docs,
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key or "",
            memory_dir=args.memory_dir,
            embedding_model_name=args.memory_embedding,
            force_reindex=args.force_reindex,
        )

    # --- Initialize Coordinator ---
    coordinator = Coordinator(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        fact_event_memory=fact_event_memory,
        enable_thinking=args.enable_cot,
    )

    # --- Initialize Results ---
    model_name = args.model or os.environ.get("LOCAL_LLM_MODEL", "default")
    run_name = args.run_name or f"ehrshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_results = RunResults(
        base_dir=".",
        model=model_name,
        task="ehrshot",
        run_name=run_name,
        approach=args.approach,
    )

    # --- Flatten nested task/patient loop into flat list ---
    task_items = []
    for task_key in task_keys:
        gdf = gold[task_key]
        task_rows = gdf[gdf["patient_id"].isin(patient_ids)].copy()
        task_rows = task_rows.sort_values(["patient_id", "prediction_time"]).reset_index(drop=True)

        missing_ids = set(patient_ids) - set(task_rows["patient_id"])
        if missing_ids:
            logger.warning("  %d patients in input but NOT in gold for task '%s': %s",
                           len(missing_ids), task_key, sorted(missing_ids)[:5])

        logger.info("TASK: %s (%s) — %d rows",
                     task_key, TASK_CONFIG[task_key]["name"], len(task_rows))
        for _, row in task_rows.iterrows():
            item_id = f"{task_key}/{int(row['patient_id'])}/{row['prediction_time']}"
            task_items.append((item_id, {
                "task_key": task_key,
                "patient_id": int(row["patient_id"]),
                "prediction_time": str(row["prediction_time"]),
                "label": int(row["value"]),
            }))

    # --- Parallel processing ---
    def process_one_ehrshot_row(item_id: str, data: dict) -> dict:
        task_key = data["task_key"]
        pid = data["patient_id"]
        pred_time = data["prediction_time"]
        label = data["label"]
        task = f"ehrshot_{task_key}"

        start_t = time.time()

        if args.use_legacy:
            ehr_text = summary_builder.build_summary(pid, pred_time)
            result = coordinator.run_pipeline(
                raw_ehr=ehr_text,
                task=task,
                run_results=run_results,
                patient_id=f"{task_key}/{pid}/{pred_time}",
                skip_forager=args.skip_forager,
                skip_script=args.skip_script,
                skip_fast_reasoner=args.skip_fast_reasoner,
                skip_verifier=args.skip_verifier,
            )
            elapsed = time.time() - start_t

            final_output = result.get("final_output", "")
            pred_record = None
            try:
                pred_record = json.loads(final_output)
            except json.JSONDecodeError:
                cleaned = final_output.strip()
                if cleaned.startswith("```"):
                    lines = cleaned.split("\n")
                    cleaned = "\n".join(
                        lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
                try:
                    pred_record = json.loads(cleaned)
                except json.JSONDecodeError:
                    pred_text = final_output.lower()
                    extracted_pred = (
                        1 if "yes" in pred_text
                        else (0 if "no" in pred_text else None))
                    pred_record = {
                        "prediction": extracted_pred,
                        "confidence": 0.5,
                        "reasoning": "Failed to parse JSON",
                        "parse_error": True,
                    }
            event_count = ehr_text.count("\n- ")
            pipeline_version = 1
        else:
            events_df = summary_builder.patient_events.get(pid)
            if events_df is None or events_df.empty:
                elapsed = time.time() - start_t
                pred_record = {
                    "prediction": None,
                    "confidence": 0.5,
                    "reasoning": "No EHR events available",
                    "parse_error": True,
                }
                event_count = 0
            else:
                result = coordinator.run_ehrshot_pipeline_v2(
                    patient_id=pid,
                    prediction_time=pred_time,
                    events_df=events_df,
                    disease_key=task_key,
                    run_results=run_results,
                    max_events=args.max_events,
                    skip_forager=args.skip_forager,
                    skip_script=args.skip_script,
                    skip_fast_reasoner=args.skip_fast_reasoner,
                    skip_verifier=args.skip_verifier,
                )
                elapsed = time.time() - start_t

                final_output = result.get("final_output", "{}")
                f_dict, parse_err = parse_json_safe(final_output)
                if f_dict:
                    pred_record = ensure_prediction_record(f_dict)
                else:
                    pred_record = {
                        "prediction": result.get("final_prediction"),
                        "confidence": 0.5,
                        "reasoning": f"Parse error: {parse_err}",
                        "parse_error": True,
                    }
                event_count = result.get("timeline_json", "").count('"time"')
            pipeline_version = 2

        pred_record["patient_id"] = pid
        pred_record["prediction_time"] = pred_time
        pred_record["task"] = task_key
        pred_record["label"] = label
        pred_record["pipeline_elapsed_sec"] = round(elapsed, 1)
        pred_record["ehr_event_count"] = event_count
        pred_record["pipeline_version"] = pipeline_version
        return pred_record

    results = parallel_process(
        task_items,
        process_one_ehrshot_row,
        max_workers=args.workers,
        desc="Multi-Agent EHRSHOT",
        unit="pred",
    )

    all_predictions = [v for v in results.values() if v is not None]
    total_calls = len(all_predictions)

    # --- Save all predictions ---
    preds_path = run_results.save_final_json("all_predictions.json", all_predictions)
    logger.info("Saved %d predictions to %s", len(all_predictions), preds_path)

    # --- Quick summary ---
    for task_key in task_keys:
        task_preds = [p for p in all_predictions if p["task"] == task_key]
        valid = [p for p in task_preds if p.get("prediction") is not None]
        correct = [p for p in valid if p["prediction"] == p["label"]]
        acc = len(correct) / len(valid) if valid else 0
        logger.info("Task %s: %d/%d valid, acc=%.4f",
                     task_key, len(valid), len(task_preds), acc)

    # --- Write summary ---
    total_usage = get_usage()
    total_elapsed = time.time() - t_start
    summary = {
        "run_name": run_name,
        "tasks": task_keys,
        "num_patients": len(patient_ids),
        "total_predictions": len(all_predictions),
        "pipeline_version": 1 if args.use_legacy else 2,
        "workers": args.workers,
        "timestamp": datetime.now().isoformat(),
        "fact_event_memory_enabled": args.enable_fact_event_memory,
        "cost": {
            "total": {
                "prompt_tokens": total_usage["prompt_tokens"],
                "completion_tokens": total_usage["completion_tokens"],
                "total_tokens": total_usage["total_tokens"],
                "calls": total_usage["calls"],
                "elapsed": round(total_elapsed, 1),
            },
        },
    }
    run_results.write_summary(summary)
    logger.info("Run complete. Summary: %s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
