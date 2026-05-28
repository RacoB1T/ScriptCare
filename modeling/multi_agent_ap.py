"""Multi-Agent Assessment & Plan Generation.

Full 5-agent cognitive pipeline (Forager → Script Builder → Fast Reasoner →
Verifier → Output Generator) runs on every non-first note day.
Each patient is limited to at most 5 note days.

Supports three method variants:
  method -1: No prior progress note context
  method  1: Only the most recent progress note as context
  method  2: All prior progress notes as cumulative context
"""

import argparse
import os
import threading
import time
import pandas as pd
from tqdm import tqdm

from local_llm_client import DEFAULT_BASE_URL, DEFAULT_MODEL, chat_completion, reset_usage
from multi_agent_utils import df2chron_str, load_ap_patient, build_daily_ehr
from coordinator import Coordinator, build_fact_event_memory
from parallel_engine import parallel_process, run_day_tasks
from results_manager import RunResults


AP_SIMPLE_SYSTEM = """You are an experienced ICU clinician tasked with reviewing the following
EHR data and generating concise Assessment and Plan sections of a clinical
progress note. Use professional and medically appropriate language to provide
a summary of the patient's current status and the recommended course of action.

Assessment:
The Assessment should include a brief description of both passive and active
diagnoses. Clearly state why the patient is admitted to the hospital and
describe the active problem for the day, along with any relevant comorbidities
the patient has.

Plan:
The Plan should be organized into multiple subsections, each corresponding to
a specific medical problem. Provide a detailed treatment plan for each problem,
outlining proposed or ongoing interventions, medications, and care strategies."""


def simple_generate_ap(
    ehr_str: str,
    model: str,
    base_url: str,
    api_key: str = "",
    enable_thinking: bool = False,
) -> str:
    """Generate a single AP note using a simple one-shot prompt (no agent pipeline)."""
    user_prompt = (
        "EHR Data:\n\n" + ehr_str + "\n\n"
        "Based on the EHR data above, write today's Assessment and Plan."
    )
    try:
        result = chat_completion(
            user_prompt,
            model=model,
            base_url=base_url,
            system_prompt=AP_SIMPLE_SYSTEM,
            max_tokens=4000,
            temperature=0.2,
            timeout=300,
            api_key=api_key,
            enable_thinking=enable_thinking,
        )
        return result if result and result.strip() else ""
    except Exception:
        import logging
        logging.getLogger(__name__).exception("simple_generate_ap failed")
        return ""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-Agent AP Generation using cognitive architecture"
    )
    parser.add_argument(
        "--inputdir", type=str, default="data/AP/input", help="input directory"
    )
    parser.add_argument(
        "--method", type=int, default=-1, help="AP generation method (-1, 1, or 2)"
    )
    parser.add_argument(
        "--setting",
        type=str,
        default="gt",
        help="Experimental setting: 'gt' uses ground-truth prior notes, "
        "'gen' uses generated prior notes",
    )
    parser.add_argument(
        "--model", type=str, default=DEFAULT_MODEL, help="model name"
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
        default="data/AP/gold",
        help="directory containing gold standard AP notes (default: data/AP/gold)",
    )
    parser.add_argument(
        "--gold-input-dir",
        type=str,
        default="data/memory/AP",
        help="directory containing training input EHRs for gold pairing (default: data/AP/input)",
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
        "--day-workers",
        type=int,
        default=1,
        help="number of parallel workers for day-level processing within a "
        "patient (default: 1 = sequential). Only effective for method=-1 "
        "or setting=gt (no dependency between days).",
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
    method = args.method
    setting = args.setting
    model_selection = args.model
    base_url = args.base_url

    # Create timestamped run directory
    run_results = RunResults(
        base_dir=".",
        model=model_selection,
        task="ap",
        method=method,
        run_name=args.run_name,
        approach=args.approach,
    )
    print(f"Run: {run_results.run_name}")
    print(f"Run dir: {run_results.run_dir}")

    # --- Phase 0: Fact/Event memory (extract facts & events from training set) ---
    fact_event_memory = None
    if args.enable_fact_event_memory:
        memory_docs = []
        gold_input_files = sorted(
            f for f in os.listdir(args.gold_input_dir) if f.endswith(".csv"))
        print(f"Loading AP training data from {len(gold_input_files)} patients...")

        for filename in tqdm(gold_input_files, desc="Loading training data"):
            pid = os.path.splitext(filename)[0].split("_", 1)[-1]
            gold_path = os.path.join(args.gold_dir, f"gt_{pid}.csv")
            if not os.path.exists(gold_path):
                continue

            input_df = load_ap_patient(os.path.join(args.gold_input_dir, filename))
            gold_df = pd.read_csv(gold_path)
            input_day_groups = {day: group for day, group in input_df.groupby("DAY")}

            for _, gold_row in gold_df.iterrows():
                day = int(gold_row["DAY"])

                if day not in input_day_groups:
                    continue
                day_df = input_day_groups[day]
                structured = day_df[day_df["IS_NOTE"] == 0]
                if structured.empty:
                    continue
                ehr_str = df2chron_str(structured)

                # Chunk into 10-line windows
                lines = ehr_str.strip().split("\n")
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
    api_key = args.api_key or ""

    total_cost_accum = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0, "elapsed": 0.0}
    cost_lock = threading.Lock()

    def process_one_patient(admission_id: str, filepath: str) -> int:
        """Process one AP patient. Returns number of days generated."""
        df = load_ap_patient(filepath)
        day_groups = {day: group for day, group in df.groupby("DAY")}

        note_days = sorted(
            day for day, day_df in day_groups.items()
            if len(day_df[day_df["IS_NOTE"] == 1]) != 0
        )
        if not note_days:
            return 0

        # Limit to at most 5 note days per patient
        if len(note_days) > 5:
            note_days = note_days[-5:]

        first_day = note_days[0]
        can_parallel = (setting == "gt") or (method == -1)

        # --- Phase 1: Precompute day contexts (previous_pn for each day) ---
        day_contexts = {}  # day -> previous_pn
        prev_pn = ""
        for day in sorted(note_days):
            day_df = day_groups[day]
            day_contexts[day] = prev_pn
            if setting == "gt" or day == first_day:
                next_prev = day_df[day_df["IS_NOTE"] == 1].iloc[-1]["TEXT"]
            else:
                next_prev = ""
            if method == 1:
                prev_pn = next_prev
            elif method == 2:
                prev_pn += next_prev + "\n"

        # Save first-day input (no pipeline for first day)
        if save_im:
            first_ehr = build_daily_ehr(day_groups[first_day], "")
            run_results.save_input(admission_id, first_ehr, day=first_day)

        non_first_days = [d for d in note_days if d != first_day]
        day_results = {}  # day -> ap_text

        if can_parallel and args.day_workers > 1 and non_first_days:
            # --- Parallel path: run pipeline on all non-first days at once ---
            def _run_pipeline(day: str, _unused) -> dict:
                day_df = day_groups[int(day)]
                ehr_str = build_daily_ehr(day_df, day_contexts[int(day)])
                if save_im:
                    run_results.save_input(admission_id, ehr_str, day=int(day))
                reset_usage()
                pipeline_output = coordinator.run_pipeline(
                    raw_ehr=ehr_str,
                    task="ap",
                    run_results=run_results if save_im else None,
                    patient_id=admission_id,
                    day=int(day),
                    skip_forager=args.skip_forager,
                    skip_script=args.skip_script,
                    skip_fast_reasoner=args.skip_fast_reasoner,
                    skip_verifier=args.skip_verifier,
                )
                return {
                    "ap_text": pipeline_output["final_output"],
                    "cost": pipeline_output.get("costs", {}).get("total", {}),
                }

            raw = run_day_tasks(
                [(str(d), None) for d in non_first_days],
                _run_pipeline,
                max_workers=args.day_workers,
            )
            for day in non_first_days:
                r = raw.get(str(day))
                if r and r.get("ap_text"):
                    day_results[day] = r["ap_text"]
                if r:
                    with cost_lock:
                        for k in total_cost_accum:
                            total_cost_accum[k] += r["cost"].get(k, 0)
        else:
            # --- Sequential path (original logic) ---
            previous_pn = ""
            for day, day_df in sorted(day_groups.items()):
                if day not in note_days:
                    continue

                ehr_str = build_daily_ehr(day_df, previous_pn)

                if save_im:
                    run_results.save_input(admission_id, ehr_str, day=day)

                if day == first_day:
                    if setting == "gt" or setting == "gen":
                        next_prev = day_df[day_df["IS_NOTE"] == 1].iloc[-1]["TEXT"]
                else:
                    reset_usage()

                    pipeline_output = coordinator.run_pipeline(
                        raw_ehr=ehr_str,
                        task="ap",
                        run_results=run_results if save_im else None,
                        patient_id=admission_id,
                        day=day,
                        skip_forager=args.skip_forager,
                        skip_script=args.skip_script,
                        skip_fast_reasoner=args.skip_fast_reasoner,
                        skip_verifier=args.skip_verifier,
                    )

                    ap_text = pipeline_output["final_output"]

                    patient_cost = pipeline_output.get("costs", {})
                    patient_total = patient_cost.get("total", {})
                    with cost_lock:
                        for k in total_cost_accum:
                            total_cost_accum[k] += patient_total.get(k, 0)

                    if ap_text:
                        day_results[day] = ap_text

                    if setting == "gt":
                        next_prev = day_df[day_df["IS_NOTE"] == 1].iloc[-1]["TEXT"]
                    elif setting == "gen":
                        next_prev = ap_text

                if method == 1:
                    previous_pn = next_prev
                elif method == 2:
                    previous_pn += next_prev + "\n"

        # Collect results in day order
        days_out = []
        gen_pns = []
        for day in sorted(note_days):
            if day in day_results:
                days_out.append(day)
                gen_pns.append(day_results[day])

        if days_out:
            output_df = pd.DataFrame(zip(days_out, gen_pns), columns=["DAY", "TEXT"])
            run_results.save_final(admission_id, output_df, ext="csv")

        return len(days_out)

    patient_items = []
    for filename in sorted(os.listdir(input_folder)):
        if not filename.endswith(".csv"):
            continue
        admission_id = filename.split(".")[0].split("_")[1]
        patient_items.append((admission_id, os.path.join(input_folder, filename)))

    if args.limit is not None:
        patient_items = patient_items[: args.limit]

    results = parallel_process(
        patient_items,
        process_one_patient,
        max_workers=args.workers,
        desc="AP patients",
        unit="patient",
    )

    total_days_generated = sum(v for v in results.values() if v is not None)
    patients_processed = sum(1 for v in results.values() if v is not None)

    # Write run metadata
    avg_cost = {
        k: round(v / patients_processed, 2) if patients_processed else 0
        for k, v in total_cost_accum.items()
    }
    run_results.write_summary({
        "model": model_selection,
        "task": "ap",
        "method": method,
        "setting": setting,
        "input_dir": input_folder,
        "patients_processed": patients_processed,
        "total_days_generated": total_days_generated,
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
