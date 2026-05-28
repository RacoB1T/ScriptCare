"""Lightweight rule-based coordinator for the multi-agent clinical reasoning pipeline.

Orchestrates the flow:
  AP: Forager → Script Builder → Fast Reasoner → Verifier → Output Generator
  DS: Forager → Script Builder → System1 (Fast Reasoner) → System2 (Verifier)
      → Output Generator (3-part discharge summary)
  EHRSHOT (v2): EHR Encoder → Forager → Script Builder → Fast Reasoner (S1)
                → Verifier (S2) → Output Generator

When fact/event memory is enabled, relevant clinical facts and events from
similar cases are retrieved and injected into downstream agents as context.
"""

import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from agent_forager import ForagerAgent
from agent_script_builder import ScriptBuilderAgent
from agent_fast_reasoner import FastReasonerAgent
from agent_verifier import VerifierAgent
from agent_output_generator import OutputGeneratorAgent
from layer1_ehr_encoder import EHRShotEncoder
from ehrshot_code_mappings import CodeLookup
from ehrshot_schemas import (
    parse_json_safe,
    validate_patient_timeline,
    validate_evidence_set,
    validate_illness_script,
    validate_system1_output,
    validate_verification_output,
    validate_final_output,
)

from anchor_mem import (
    ClinicalMemory,
    ClinicalMemoryConfig,
    MedLLMAdapter,
    MedEmbeddingModel,
)

logger = logging.getLogger(__name__)


class Coordinator:
    """Rule-based pipeline orchestrator for the multi-agent clinical reasoning system.

    AP: Forager → Script Builder → Fast Reasoner → Verifier → Output Generator
    DS: Forager → Script Builder → System1 (Fast Reasoner) → System2 (Verifier)
        → Output Generator (synthesizes 3-part discharge summary)
    """

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        fact_event_memory: Optional[ClinicalMemory] = None,
        enable_thinking: bool = False,
    ):
        self.forager = ForagerAgent(model=model, base_url=base_url, api_key=api_key, enable_thinking=enable_thinking)
        self.script_builder = ScriptBuilderAgent(model=model, base_url=base_url, api_key=api_key, enable_thinking=enable_thinking)
        self.fast_reasoner = FastReasonerAgent(model=model, base_url=base_url, api_key=api_key, enable_thinking=enable_thinking)
        self.verifier = VerifierAgent(model=model, base_url=base_url, api_key=api_key, enable_thinking=enable_thinking)
        self.output_generator = OutputGeneratorAgent(model=model, base_url=base_url, api_key=api_key, enable_thinking=enable_thinking)
        self.ehr_encoder = EHRShotEncoder(CodeLookup())

        self._fact_event_memory = fact_event_memory
        self.enable_thinking = enable_thinking

        self._model = model
        self._base_url = base_url
        self._api_key = api_key

    # ---- Fact/Event memory helpers ----

    def _get_fact_event_context(
        self, query: str, top_k: int = 5
    ) -> Tuple[List[str], List[str]]:
        """Dual retrieval: return (facts, events) relevant to the query."""
        if not self._fact_event_memory:
            return [], []
        try:
            results = self._fact_event_memory.retrieve([query], top_k=top_k)
            if not results:
                return [], []
            sol = results[0]
            facts = getattr(sol, 'topk_facts', []) or []
            events = getattr(sol, 'topk_events', []) or []
            return facts, events
        except Exception:
            logger.exception("Fact/event retrieval failed")
            return [], []

    def _format_fact_event_block(
        self,
        facts: List[str],
        events: List[str],
        label: str = "RETRIEVED CLINICAL MEMORY",
    ) -> str:
        """Format retrieved facts and events as a prompt block."""
        if not facts and not events:
            return ""
        parts = [f"\n\n=== {label} ==="]
        if facts:
            parts.append("\n[Clinical Facts from Similar Cases]")
            for i, fact in enumerate(facts):
                parts.append(f"\nFact {i+1}: {fact}")
        if events:
            parts.append("\n[Clinical Events / Patterns from Similar Cases]")
            for i, event in enumerate(events):
                parts.append(f"\nEvent {i+1}: {event}")
        return "\n".join(parts)

    @staticmethod
    def _build_ehrshot_chron_str(
        events_df: "pd.DataFrame", max_events: int = -1
    ) -> str:
        """Build a simple chronology string from EHRSHOT events dataframe."""
        df = events_df.sort_values("start").reset_index(drop=True)
        if max_events > 0 and len(df) > max_events:
            df = df.iloc[-max_events:]

        lines = []
        for _, row in df.iterrows():
            event_time = row["start"]
            if hasattr(event_time, "strftime"):
                event_time = event_time.strftime("%Y-%m-%d %H:%M:%S")
            code = str(row["code"])
            value = row.get("value")
            unit = row.get("unit")
            if pd.isna(value) or str(value).strip() in ("", "nan"):
                lines.append(f"{event_time} | {code}")
            elif pd.isna(unit) or str(unit).strip() in ("", "nan"):
                lines.append(f"{event_time} | {code} | value={value}")
            else:
                lines.append(f"{event_time} | {code} | value={value} {unit}")
        return "\n".join(lines)

    # ---- Cost tracking ----

    @staticmethod
    def _snapshot_cost() -> Dict[str, int]:
        """Take a snapshot of accumulated token usage and reset."""
        from local_llm_client import reset_usage
        usage, elapsed = reset_usage()
        usage["elapsed"] = round(elapsed, 3)
        return usage

    # ---- Safe agent call with retry ----

    def _safe_agent_call(
        self, agent_name: str, fn, min_length: int = 50, track_cost: bool = False, **kwargs
    ) -> Tuple[str, Dict]:
        """Call an agent and retry once if output is too short or empty.

        Returns (output, cost_dict) where cost_dict is empty unless track_cost=True.
        """
        try:
            result = fn(**kwargs)
        except Exception:
            logger.exception("%s failed on first attempt", agent_name)
            result = ""

        if result and len(result.strip()) >= min_length:
            if track_cost:
                return result, self._snapshot_cost()
            return result, {}

        logger.warning(
            "%s returned short/empty output (%d chars), retrying...",
            agent_name, len(result) if result else 0,
        )

        try:
            retry = fn(**kwargs)
            if retry and len(retry.strip()) >= min_length:
                logger.info("%s succeeded on retry", agent_name)
                if track_cost:
                    return retry, self._snapshot_cost()
                return retry, {}
            logger.warning(
                "%s failed on retry (%d chars)",
                agent_name, len(retry) if retry else 0,
            )
        except Exception:
            logger.exception("%s failed on retry", agent_name)

        cost = self._snapshot_cost() if track_cost else {}
        return result or "", cost

    # ---- Pipeline methods ----

    def run_pipeline(
        self,
        raw_ehr: str,
        task: str = "ap",
        run_results: Any = None,
        patient_id: str = "",
        day: Optional[int] = None,
        skip_forager: bool = False,
        skip_script: bool = False,
        skip_fast_reasoner: bool = False,
        skip_verifier: bool = False,
    ) -> Dict[str, Any]:
        """Run the full 5-agent pipeline on raw EHR data.

        Args:
            raw_ehr: Raw chronological EHR string to process.
            task: "ap" for Assessment & Plan, "ds" for Discharge Summary.
            run_results: Optional RunResults instance for saving intermediates.
            patient_id: Patient identifier (used when saving intermediates).
            day: Optional day number (used for AP per-day intermediates).
            skip_forager: If True, skip Forager and use raw EHR directly.
            skip_script: If True, skip Script Builder and pass forager output directly.
            skip_fast_reasoner: If True, skip Fast Reasoner and pass empty candidates.
            skip_verifier: If True, skip Verifier and pass System 1 output directly.

        Returns:
            Dict with keys: forager_output, script, candidates,
            verifier_output, output_generator_output, final_output, costs.
        """
        if not raw_ehr or not raw_ehr.strip():
            logger.warning("Empty EHR input, returning empty result")
            return {
                "forager_output": "", "script": "", "candidates": "",
                "verifier_output": "", "output_generator_output": "", "final_output": "",
                "costs": {},
            }

        # Retrieve fact/event memory context for downstream agents
        mem_facts: List[str] = []
        mem_events: List[str] = []
        if self._fact_event_memory is not None:
            raw_ehr_snippet = raw_ehr[:1500]
            if task.startswith("ehrshot_"):
                disease_key = task.replace("ehrshot_", "").replace("_", " ")
                task_query = (
                    f"What clinical evidence supports or refutes a diagnosis of {disease_key}? "
                    f"Consider relevant risk factors, characteristic symptoms, lab findings, and treatments."
                )
            else:
                task_query = {
                    "ds": "What clinical events are most relevant for discharge planning and follow-up?",
                    "ap": "What evidence from clinical timeline is relevant for today's assessment and plan?",
                }.get(task, "What clinical events are relevant for this patient?")
            query = f"{task_query}\n\nPatient data:\n{raw_ehr_snippet}"
            mem_facts, mem_events = self._get_fact_event_context(query, top_k=5)
            if mem_facts or mem_events:
                logger.info(
                    "Retrieved %d facts, %d events for downstream agents",
                    len(mem_facts), len(mem_events))

        if mem_facts or mem_events:
            context_block = self._format_fact_event_block(mem_facts, mem_events)
        else:
            context_block = ""

        # Per-stage cost tracking
        from local_llm_client import reset_usage
        stage_costs: Dict[str, Dict] = {}
        reset_usage()  # clear any prior usage

        # Step 1: Forager — evidence selection with retrieved clinical memory
        # Retrieved facts/events help Forager identify patterns and prioritize
        # high-value evidence items based on similar cases.
        t0 = time.time()
        if skip_forager:
            forager_output = raw_ehr
            stage_costs["forager"] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0, "elapsed": 0}
        else:
            forager_raw_ehr = (
                raw_ehr + "\n\n=== RETRIEVED CLINICAL MEMORY ===\n"
                "The following facts and events from similar patient cases are provided "
                "as supplementary context. Use them to identify common clinical patterns "
                "and prioritize evidence with strong information scent. Do NOT extract "
                "evidence items directly from this section — only use the current "
                "patient's EHR data above for evidence extraction.\n"
                + context_block
            ) if context_block else raw_ehr

            forager_output, _ = self._safe_agent_call(
                "Forager", self.forager.process,
                min_length=100,
                raw_ehr=forager_raw_ehr, task=task,
            )
            if not forager_output:
                logger.warning("Forager returned empty output, using raw EHR as fallback")
                forager_output = raw_ehr
        stage_costs["forager"] = self._snapshot_cost()

        if run_results and patient_id:
            run_results.save_intermediate(
                patient_id, "01_forager_output.txt", forager_output, day=day
            )

        # Step 2: Script Builder — structured illness script
        if skip_script:
            script = forager_output
            stage_costs["script_builder"] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0, "elapsed": 0}
            logger.info("Script Builder skipped, using forager output directly")
        else:
            script, _ = self._safe_agent_call(
                "ScriptBuilder", self.script_builder.process,
                min_length=50,
                forager_output=forager_output, task=task,
            )
            stage_costs["script_builder"] = self._snapshot_cost()
            if not script:
                logger.warning("Script Builder returned empty output")
                return {
                    "forager_output": forager_output, "script": "", "candidates": "",
                    "verifier_output": "", "output_generator_output": "", "final_output": "",
                    "costs": stage_costs,
                }

        if run_results and patient_id:
            run_results.save_intermediate(
                patient_id, "02_script_builder_output.txt", script, day=day
            )

        # Step 3: Fast Reasoner — candidate generation
        if skip_fast_reasoner:
            candidates = ""
            stage_costs["fast_reasoner"] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0, "elapsed": 0}
            logger.info("Fast Reasoner skipped")
        else:
            candidates, _ = self._safe_agent_call(
                "FastReasoner", self.fast_reasoner.process,
                min_length=50,
                patient_script=script, task=task,
            )
            stage_costs["fast_reasoner"] = self._snapshot_cost()
            if not candidates:
                logger.warning("Fast Reasoner returned empty output")
                return {
                    "forager_output": forager_output, "script": script, "candidates": "",
                    "verifier_output": "", "output_generator_output": "", "final_output": "",
                    "costs": stage_costs,
                }

        if run_results and patient_id:
            run_results.save_intermediate(
                patient_id, "03_fast_reasoner_output.txt", candidates, day=day
            )

        # Step 4: Verifier (System2) — analytical verification
        # Retrieved clinical memory helps Verifier check hypothesis consistency
        # against similar cases' clinical patterns, evidence timelines, and outcomes.
        if skip_verifier:
            # Wrap System 1 output as verification report for downstream compatibility
            if candidates:
                result = (
                    "=== VERIFICATION REPORT (Verifier Skipped) ===\n"
                    "The following output comes directly from the Fast Reasoner "
                    "without analytical verification.\n\n"
                    + candidates
                )
            else:
                result = (
                    "=== VERIFICATION REPORT (Verifier & Fast Reasoner Skipped) ===\n"
                    "No candidates or verification available.\n"
                )
            stage_costs["verifier"] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0, "elapsed": 0}
            logger.info("Verifier skipped, using System 1 output directly")
        else:
            # Inject retrieved context as reference material
            verifier_raw_ehr = raw_ehr + context_block if context_block else raw_ehr

            result, _ = self._safe_agent_call(
                "Verifier", self.verifier.process,
                min_length=100,
                patient_script=script,
                candidates=candidates,
                original_evidence=forager_output,
                raw_ehr=verifier_raw_ehr,
                task=task,
            )
        stage_costs["verifier"] = self._snapshot_cost()

        if run_results and patient_id:
            run_results.save_intermediate(
                patient_id, "04_verifier_output.txt", result, day=day
            )

        # Step 5: Output Generator — synthesize final clinical text
        # Inject retrieved context as reference material
        og_raw_ehr = raw_ehr + context_block if context_block else raw_ehr

        final_text, _ = self._safe_agent_call(
            "OutputGenerator", self.output_generator.process,
            min_length=200,
            verification_report=result,
            patient_script=script,
            original_evidence=forager_output,
            raw_ehr=og_raw_ehr,
            task=task,
        )
        stage_costs["output_generator"] = self._snapshot_cost()

        if run_results and patient_id:
            run_results.save_intermediate(
                patient_id, "05_output_generator_output.txt", final_text, day=day
            )

        # Compute totals
        total_cost = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0, "elapsed": 0.0}
        for stage, c in stage_costs.items():
            for k in total_cost:
                total_cost[k] += c.get(k, 0)

        return {
            "forager_output": forager_output,
            "script": script,
            "candidates": candidates,
            "verifier_output": result,
            "output_generator_output": final_text,
            "final_output": final_text,
            "costs": {
                "stages": stage_costs,
                "total": total_cost,
            },
        }

    def run_ehrshot_pipeline_v2(
        self,
        patient_id: int,
        prediction_time: str,
        events_df: "pd.DataFrame",
        disease_key: str,
        run_results: Any = None,
        max_events: int = -1,
        skip_forager: bool = False,
        skip_script: bool = False,
        skip_fast_reasoner: bool = False,
        skip_verifier: bool = False,
    ) -> Dict[str, Any]:
        """Run the 6-layer EHRSHOT v2 pipeline.

        Flow: EHR Encoder → Forager → Script Builder → Fast Reasoner (S1)
              → Verifier (S2) → Output Generator

        Gold memory is supported via disease-specific queries and synthetic gold text.
        """
        result = {
            "timeline_json": "",
            "evidence_json": "",
            "script_json": "",
            "system1_json": "",
            "verification_json": "",
            "final_output": "",
            "final_prediction": None,
        }
        pid_str = f"{disease_key}/{patient_id}/{prediction_time}"

        # Layer 1: Deterministic EHR Encoding
        self.ehr_encoder.max_events = max_events
        timeline_json = self.ehr_encoder.process(
            patient_id, prediction_time, events_df, disease_key
        )
        ok, msg = validate_patient_timeline(json.loads(timeline_json))
        if not ok:
            logger.warning("PatientTimeline validation: %s", msg)
        result["timeline_json"] = timeline_json
        if run_results:
            run_results.save_intermediate(pid_str, "01_timeline.json", timeline_json)

        # Retrieve fact/event memory context for downstream agents
        from ehrshot_utils import TASK_CONFIG
        mem_facts_v2: List[str] = []
        mem_events_v2: List[str] = []
        if self._fact_event_memory is not None:
            task_info = TASK_CONFIG.get(disease_key, {})
            disease_name = task_info.get("name", disease_key)
            query = (
                f"What clinical evidence supports or refutes a diagnosis of {disease_name}? "
                f"Risk factors: {', '.join(task_info.get('key_risk_factors', [])[:3])}. "
                f"Symptoms: {', '.join(task_info.get('key_symptoms', [])[:3])}."
            )
            mem_facts_v2, mem_events_v2 = self._get_fact_event_context(query, top_k=5)
            if mem_facts_v2 or mem_events_v2:
                logger.info(
                    "Retrieved %d facts, %d events for v2 agents",
                    len(mem_facts_v2), len(mem_events_v2))

        if mem_facts_v2 or mem_events_v2:
            memory_context_v2 = self._format_fact_event_block(mem_facts_v2, mem_events_v2)
        else:
            memory_context_v2 = ""

        # Layer 2: Forager — evidence selection with retrieved clinical memory
        if skip_forager:
            evidence_json = json.dumps({
                "target_disease": disease_key,
                "supporting_evidence": [],
                "refuting_evidence": [],
                "ambiguous_evidence": [],
                "missing_evidence": [],
                "overall_assessment": "Forager skipped — using raw timeline",
            })
        else:
            evidence_json = self.forager.process_ehrshot_v2(
                timeline_json, disease_key, memory_context=memory_context_v2)
        if not evidence_json:
            result["final_prediction"] = None
            return result
        ev_dict, parse_err = parse_json_safe(evidence_json)
        if ev_dict:
            ok, msg = validate_evidence_set(ev_dict)
            if not ok:
                logger.warning("EvidenceSet validation: %s", msg)
        else:
            logger.warning("EvidenceSet parse error: %s", parse_err)
        result["evidence_json"] = evidence_json
        if run_results:
            run_results.save_intermediate(pid_str, "02_evidence_set.json", evidence_json)

        # Layer 3: Script Builder
        if skip_script:
            script_json = json.dumps({
                "target_disease": disease_key,
                "predisposing_conditions": [],
                "clinical_manifestations": [],
                "diagnostic_evidence": [],
                "treatment_evidence": [],
                "temporal_pattern": "unknown",
                "script_match_score": 0.0,
                "preliminary_label": None,
                "_script_builder_skipped": True,
            })
            logger.info("Script Builder skipped for EHRSHOT v2")
        else:
            script_json = self.script_builder.process_ehrshot_v2(evidence_json, disease_key)
            if not script_json:
                result["final_prediction"] = None
                return result
        sc_dict, parse_err = parse_json_safe(script_json)
        if sc_dict:
            ok, msg = validate_illness_script(sc_dict)
            if not ok:
                logger.warning("IllnessScript validation: %s", msg)
        else:
            logger.warning("IllnessScript parse error: %s", parse_err)
        result["script_json"] = script_json
        if run_results:
            run_results.save_intermediate(pid_str, "03_illness_script.json", script_json)

        # Layer 4a: Fast Reasoner (System 1)
        if skip_fast_reasoner:
            system1_json = json.dumps({
                "prediction": 0,
                "confidence": 0.5,
                "dominant_pattern": "Fast Reasoner skipped",
                "key_cues": [],
                "_fast_reasoner_skipped": True,
            })
            logger.info("Fast Reasoner skipped for EHRSHOT v2")
        else:
            system1_json = self.fast_reasoner.process_ehrshot_v2(script_json, disease_key)
            if not system1_json:
                result["final_prediction"] = None
                return result
        s1_dict, parse_err = parse_json_safe(system1_json)
        if s1_dict:
            ok, msg = validate_system1_output(s1_dict)
            if not ok:
                logger.warning("System1Output validation: %s", msg)
        else:
            logger.warning("System1 parse error: %s", parse_err)
        result["system1_json"] = system1_json
        if run_results:
            run_results.save_intermediate(pid_str, "04_system1_output.json", system1_json)

        # Layer 4b: Verifier (System 2) — with retrieved clinical memory
        # Memory helps Verifier check prediction consistency against similar cases
        if skip_verifier:
            # Map System1Output fields to VerificationOutput-compatible format
            s1_prediction = s1_dict.get("prediction", 0) if s1_dict else 0
            s1_confidence = s1_dict.get("confidence", 0.5) if s1_dict else 0.5
            s1_pattern = s1_dict.get("dominant_pattern", "") if s1_dict else ""
            verification_json = json.dumps({
                "verification_checks": [
                    {"check": "Verifier skipped", "passed": True,
                     "note": "System 1 output used directly without analytical verification"}
                ],
                "verified_prediction": s1_prediction,
                "verified_confidence": s1_confidence,
                "final_rationale": (
                    f"Verifier skipped. System 1 dominant pattern: {s1_pattern}"
                    if s1_pattern else "Verifier skipped. No System 1 pattern available."
                ),
                "_verifier_skipped": True,
            })
            logger.info("Verifier skipped for EHRSHOT v2, using System 1 output directly")
        else:
            verification_json = self.verifier.process_ehrshot_v2(
                script_json, system1_json, evidence_json, disease_key,
                gold_block=memory_context_v2,
            )
            if not verification_json:
                result["final_prediction"] = None
                return result
        v_dict, parse_err = parse_json_safe(verification_json)
        if v_dict:
            ok, msg = validate_verification_output(v_dict)
            if not ok:
                logger.warning("VerificationOutput validation: %s", msg)
        else:
            logger.warning("Verification parse error: %s", parse_err)
        result["verification_json"] = verification_json
        if run_results:
            run_results.save_intermediate(pid_str, "05_verification_output.json", verification_json)

        # Layer 5: Output Generator
        final_output = self.output_generator.process_ehrshot_v2(
            verification_json, disease_key, gold_block=memory_context_v2,
        )
        if not final_output:
            result["final_prediction"] = None
            return result
        f_dict, parse_err = parse_json_safe(final_output)
        if f_dict:
            ok, msg = validate_final_output(f_dict)
            if not ok:
                logger.warning("FinalOutput validation: %s", msg)
            result["final_prediction"] = f_dict.get("prediction")
        else:
            logger.warning("FinalOutput parse error: %s", parse_err)
            result["final_prediction"] = None
        result["final_output"] = final_output
        if run_results:
            run_results.save_intermediate(pid_str, "06_final_output.json", final_output)

        return result


def build_fact_event_memory(
    docs: list,
    model: str,
    base_url: str,
    api_key: str = "",
    memory_dir: str = "./memory_outputs",
    embedding_model_name: str = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
    force_reindex: bool = False,
    fact_sim_threshold: float = 0.85,
    related_fact_top_k: int = 3,
    linking_top_k: int = 5,
) -> ClinicalMemory:
    """Build a ClinicalMemory index through the full fact→event pipeline.

    Call once before the patient loop; the returned memory instance is passed
    to Coordinator via the ``fact_event_memory`` parameter. Retrieval during
    inference returns relevant clinical facts and events via dual retrieval.

    Args:
        docs: List of EHR text chunks to index.
        model: LLM model name.
        base_url: LLM endpoint URL.
        api_key: Optional API key.
        memory_dir: Persistence directory for embedding stores.
        embedding_model_name: SapBERT model name or path.
        force_reindex: If True, discard cached facts and re-extract.
        fact_sim_threshold: Cosine similarity threshold for fact grouping.
        related_fact_top_k: Max related facts per group.
        linking_top_k: Top-K facts/events at retrieval.

    Returns:
        Indexed ClinicalMemory instance ready for dual retrieval.
    """
    config = ClinicalMemoryConfig(
        enabled=True,
        enable_gold_memory=False,
        save_dir=memory_dir,
        embedding_model_name=embedding_model_name,
        force_index_from_scratch=force_reindex,
        force_fact_extraction_from_scratch=force_reindex,
        fact_sim_threshold=fact_sim_threshold,
        related_fact_top_k=related_fact_top_k,
        linking_top_k=linking_top_k,
    )
    adapter = MedLLMAdapter(
        model=model,
        base_url=base_url,
        api_key=api_key,
    )
    embed_model = MedEmbeddingModel(
        model_name=embedding_model_name,
        batch_size=config.embedding_batch_size,
    )
    memory = ClinicalMemory(
        llm_adapter=adapter,
        embedding_model=embed_model,
        config=config,
    )
    memory.index(docs)
    memory.prepare_retrieval_objects()
    logger.info(
        "Fact/event memory built: %d docs → %d facts, %d events",
        len(docs),
        len(memory.fact_node_keys),
        len(memory.event_node_keys),
    )
    return memory
