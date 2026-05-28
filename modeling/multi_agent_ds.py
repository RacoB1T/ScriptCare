"""Multi-Agent Discharge Summary Generation.

Uses the 5-agent cognitive architecture (Forager → Script Builder →
Fast Reasoner → Verifier → Output Generator) to generate discharge summaries
from a 24-hour window of ICU data.

When --enable-fact-event-memory is set, facts and events from training data
are indexed and retrieved examples are injected into downstream agent stages.
"""

import argparse
import functools
import os
import re
import threading
import time

from tqdm import tqdm

import logging

from local_llm_client import DEFAULT_BASE_URL, DEFAULT_MODEL, get_usage, reset_usage
from multi_agent_utils import df2chron_str, load_ds_patient
from coordinator import Coordinator, build_fact_event_memory
from parallel_engine import parallel_process
from results_manager import RunResults

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-Agent Discharge Summary Generation using cognitive architecture"
    )
    parser.add_argument(
        "--model", type=str, default=DEFAULT_MODEL, help="model name"
    )
    parser.add_argument(
        "--inputdir",
        type=str,
        default="data/DS/input_test",
        help="input directory",
    )
    parser.add_argument(
        "--outputdir",
        type=str,
        default=None,
        help="directory for final outputs (default: inside run directory)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=DEFAULT_BASE_URL,
        help="OpenAI-compatible local endpoint base URL",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="custom run name (default: auto-generated timestamp)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for the LLM service (default: $LOCAL_LLM_API_KEY or $OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--no-save-intermediates",
        action="store_true",
        help="skip saving intermediate agent outputs",
    )
    parser.add_argument(
        "--skip-forager",
        action="store_true",
        help="skip the Forager agent and use raw EHR directly",
    )
    parser.add_argument(
        "--skip-script",
        action="store_true",
        help="skip the Script Builder agent and pass forager output directly",
    )
    parser.add_argument(
        "--skip-fast-reasoner",
        action="store_true",
        help="skip the Fast Reasoner agent and pass empty candidates to Verifier",
    )
    parser.add_argument(
        "--skip-verifier",
        action="store_true",
        help="skip the Verifier agent and pass System 1 output directly to Output Generator",
    )
    # Fact/Event memory
    parser.add_argument(
        "--enable-fact-event-memory",
        action="store_true",
        help="extract facts and events from training data and inject retrieved examples into downstream agents",
    )
    parser.add_argument(
        "--gold-dir",
        type=str,
        default="data/DS/gold",
        help="directory containing gold standard summaries (default: data/DS/gold)",
    )
    parser.add_argument(
        "--gold-input-dir",
        type=str,
        default="data/memory/DS",
        help="directory containing training input EHRs for gold pairing (default: data/DS/input)",
    )
    parser.add_argument(
        "--gold-max-pairs",
        type=int,
        default=500,
        help="maximum number of gold pairs to index (default: 500)",
    )
    parser.add_argument(
        "--memory-dir",
        type=str,
        default="./memory_outputs",
        help="directory for memory persistence (default: ./memory_outputs)",
    )
    parser.add_argument(
        "--memory-embedding",
        type=str,
        default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
        help="embedding model for memory (default: SapBERT)",
    )
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="rebuild gold memory index from scratch",
    )
    parser.add_argument(
        "--gold-score-threshold",
        type=float,
        default=0.3,
        help="cosine similarity threshold for gold retrieval (default: 0.3)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=10,
        help="number of parallel workers for patient processing (default: 10)",
    )
    parser.add_argument(
        "--limit",
        "-n",
        type=int,
        default=None,
        help="limit number of patients to process (default: all)",
    )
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
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    input_folder = args.inputdir
    model_selection = args.model
    base_url = args.base_url

    # Create timestamped run directory
    run_results = RunResults(
        base_dir=".",
        model=model_selection,
        task="ds",
        run_name=args.run_name,
        approach=args.approach,
    )
    output_folder = args.outputdir or run_results.final_dir

    print(f"Run: {run_results.run_name}")
    print(f"Run dir: {run_results.run_dir}")

    # --- Phase 0: Fact/Event memory (extract facts & events from training set) ---
    fact_event_memory = None
    if args.enable_fact_event_memory:
        memory_docs = []
        gold_input_files = sorted(
            f for f in os.listdir(args.gold_input_dir) if f.endswith(".csv"))
        print(f"Loading training data from {len(gold_input_files)} patients...")

        for filename in tqdm(gold_input_files, desc="Loading training data"):
            chronology = load_ds_patient(os.path.join(args.gold_input_dir, filename))
            input_text = df2chron_str(chronology)

            # Chunk input into 10-line windows
            lines = input_text.strip().split("\n")
            for i in range(0, len(lines), 10):
                chunk = "\n".join(lines[i:i + 10]).strip()
                if chunk:
                    memory_docs.append(chunk)
                    if len(memory_docs) >= args.gold_max_pairs:
                        break
            if len(memory_docs) >= args.gold_max_pairs:
                break

        print(f"Building fact/event memory from {len(memory_docs)} chunks "
              f"({len(gold_input_files)} patients)")
        fact_event_memory = build_fact_event_memory(
            docs=memory_docs,
            model=model_selection,
            base_url=base_url,
            api_key=args.api_key or "",
            memory_dir=args.memory_dir,
            embedding_model_name=args.memory_embedding,
            force_reindex=args.force_reindex,
        )

    coordinator = Coordinator(
        model=model_selection,
        base_url=base_url,
        api_key=args.api_key,
        fact_event_memory=fact_event_memory,
        enable_thinking=args.enable_cot,
    )

    save_im = not args.no_save_intermediates

    total_cost_accum = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0, "elapsed": 0.0}
    cost_lock = threading.Lock()

    def process_one_patient(admission_id: str, filepath: str) -> bool:
        """Process a single DS patient. Returns True on success."""
        nonlocal total_cost_accum

        reset_usage()
        chronology = load_ds_patient(filepath)
        chronology_str = df2chron_str(chronology)

        if save_im:
            run_results.save_input(admission_id, chronology_str)

        t_start = time.time()
        pipeline_output = coordinator.run_pipeline(
            raw_ehr=chronology_str,
            task="ds",
            run_results=run_results if save_im else None,
            patient_id=admission_id,
            skip_forager=args.skip_forager,
            skip_script=args.skip_script,
            skip_fast_reasoner=args.skip_fast_reasoner,
            skip_verifier=args.skip_verifier,
        )
        patient_elapsed = time.time() - t_start

        # Accumulate costs
        patient_cost = pipeline_output.get("costs", {})
        patient_total = patient_cost.get("total", {})
        with cost_lock:
            for k in total_cost_accum:
                total_cost_accum[k] += patient_total.get(k, 0)

        ds_text = pipeline_output["final_output"]

        _has_p1 = bool(re.search(r"Part 1:\s*Diagnosis", ds_text))
        _has_p2 = bool(re.search(r"Part 2:\s*Hospital Course", ds_text))
        _has_p3 = bool(re.search(r"Part 3:\s*Discharge", ds_text))
        if len(ds_text.strip()) < 200 or not (_has_p1 and _has_p2 and _has_p3):
            logger.warning(
                "Patient %s: multi-agent output failed quality check "
                "(len=%d, p1=%s, p2=%s, p3=%s)",
                admission_id, len(ds_text), _has_p1, _has_p2, _has_p3,
            )

        run_results.save_final(admission_id, ds_text, ext="txt")

        if output_folder != run_results.final_dir:
            os.makedirs(output_folder, exist_ok=True)
            with open(f"{output_folder}/gensummary_{admission_id}.txt", "w") as f:
                f.write(ds_text)

        return True

    # Build item list
    patient_items = []
    for filename in sorted(os.listdir(input_folder)):
        if not filename.endswith(".csv"):
            continue
        admission_id = os.path.splitext(filename)[0].rsplit("_", 1)[-1]
        patient_items.append((admission_id, os.path.join(input_folder, filename)))

    if args.limit is not None:
        patient_items = patient_items[: args.limit]

    results = parallel_process(
        patient_items,
        process_one_patient,
        max_workers=args.workers,
        desc="DS patients",
        unit="patient",
    )

    # Write run metadata
    patients_processed = sum(1 for v in results.values() if v)
    avg_cost = {
        k: round(v / patients_processed, 2) if patients_processed else 0
        for k, v in total_cost_accum.items()
    }
    run_results.write_summary({
        "model": model_selection,
        "task": "ds",
        "input_dir": input_folder,
        "patients_processed": patients_processed,
        "workers": args.workers,
        "fact_event_memory_enabled": args.enable_fact_event_memory,
        "cost": {
            "total": total_cost_accum,
            "per_patient_avg": avg_cost,
        },
    })

    print(f"Done. Results saved to: {run_results.run_dir}")


if __name__ == "__main__":
    main()
