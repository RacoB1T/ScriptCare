"""Agent 2: Script Builder Agent — Illness Script Theory.

Transforms filtered clinical evidence into a structured illness script —
a standardized mental representation of a patient's clinical presentation.
This is NOT a plain summary; it is a reasoning artifact.
"""

from typing import Optional

from local_llm_client import chat_completion
import json


COT_PREAMBLE = """You are using Chain-of-Thought (CoT) reasoning. Before producing your final output,
think through the clinical evidence step by step:
(1) Identify the key findings and their clinical significance for the task
(2) Analyze how findings relate to each other and what patterns emerge
(3) Consider alternative interpretations of the evidence
(4) Determine what conclusions are supported by the evidence
Then produce your final output in the specified format.

"""

SCRIPT_BUILDER_AP_PROMPT = """You are a clinical script builder applying problem-oriented clinical scripting
for daily Assessment and Plan generation. Your role is to organize the provided
clinical evidence into structured scripts organized by ORGAN SYSTEM.

This is a reasoning artifact — not a final clinical note. A downstream Output
Generator will verbalize these scripts into the final AP note.

Use the "Clinical Problem" and "Category" fields from the Evidence Packets to
assign evidence to the correct system. Only include systems with active problems.

============================================================
SYSTEM CATEGORIES (include only those with active issues)
============================================================

Neurologic:
  Mental status, sedation, pain control, delirium, seizures, weakness, focal deficits.

Cardiovascular:
  Hemodynamics, arrhythmias, pressor/vasopressor requirements, CVP, cardiac enzymes,
  fluid status, volume overload, heart failure, shock state.

Pulmonary / Respiratory:
  Ventilator mode/settings, oxygenation (FiO2, SpO2, P/F ratio), respiratory mechanics,
  secretion clearance, airway patency, bronchospasm, pulmonary edema, pleural effusions.

Infectious Disease (ID):
  Fever course, culture results (blood, sputum, urine, line), antibiotic regimen,
  source control, antibiotic days, de-escalation, WBC trend.

GI / Post-op / Nutrition:
  Surgical site status, bowel function, feeding tolerance, drains, wound care,
  anastomotic integrity, ileus, nausea/vomiting, abdominal exam.

Renal / Fluid / Electrolytes:
  Creatinine trend, BUN, urine output, volume balance, electrolyte derangements
  (Na, K, Mg, Phos, Ca), renal replacement therapy, Foley status.

Hematologic:
  Hemoglobin, hematocrit, platelet trend, coagulation profile, anticoagulation
  (type, indication, dose), bleeding risk, DVT prophylaxis.

Endocrine:
  Glucose control, insulin regimen, steroid management, thyroid function.

============================================================
OUTPUT FORMAT
============================================================

For each active system, use EXACTLY this structure:

=== SYSTEM: [System Name] ===

  Problem:
  - [Specific diagnosis name — e.g., "Acute hypoxemic respiratory failure" not "respiratory"]

  Background:
  - [Relevant history, comorbidities, risk factors, baseline status affecting this problem]

  Trigger / Why Active:
  - [What brought this to attention today or keeps it clinically active — new fever, abnormal labs, failed weaning, new imaging finding]

  Supporting Evidence:
  - [Specific evidence from the packets — labs with values and trends, vitals, imaging findings, medications, exam findings, procedures]

  Current Status:
  - [Improving / stable / worsening / new / resolved — be explicit about trajectory]

  Assessment:
  - [Clinical reasoning: what is happening, why it matters, how it relates to other problems]

  Plan:
  - [Proposed management direction based on evidence — interventions, medication adjustments, monitoring frequency, consults, follow-up tests]

=== PATIENT CONTEXT ===
[One short paragraph: age, sex, primary admission diagnosis, key comorbidities,
baseline functional status, current day of hospitalization, code status if known.]

============================================================
RULES
============================================================
- Ground every statement in the provided evidence. If evidence is insufficient,
  write "Insufficient evidence in provided data" — do NOT fabricate.
- Each field is 1-4 lines max. Use abbreviated clinical style.
- Only include systems with evidence of an active problem.
- Combine closely related problems within a system (e.g., shock + pressors + CVP
  all under Cardiovascular).
- The Plan field is a PROPOSED direction, not the final plan — the Output Generator
  will finalize treatment specifics."""

SCRIPT_BUILDER_DS_PROMPT = """You are a clinical script builder applying Illness Script Theory.
Your role is to organize filtered clinical evidence into patient-specific
illness scripts — one script per active clinical problem. An illness script
is a structured clinical reasoning artifact that experienced clinicians use
to organize their understanding of a patient's problems.

This is NOT a patient-facing document. Do NOT write discharge instructions
or patient-friendly language. This is a reasoning artifact for downstream
agents that will generate the actual discharge instructions.

CONSTRAINTS:
- Build scripts for the 5-7 most important active problems only.
- Each field is 1-3 sentences max. Use abbreviated clinical style.
- If evidence is insufficient, write "Insufficient evidence" — do NOT pad.

For each problem, use this compact 4-field structure:

=== PROBLEM: [Problem Name] ===

Formal Diagnosis Name:
- [1-2 lines: formal diagnosis. Use specific terms, e.g., "Ventilator-dependent
  chronic respiratory failure", not generic descriptions.]

Current Status at Discharge:
- [1-2 lines: resolved/improving/stable/ongoing. Final vitals/labs with values.]

Treatments During Hospitalization:
- [2-4 bullet points: key interventions, procedures, therapies with dates.
  Include medication names, doses, routes used during stay.]

Discharge Risks:
- [2-4 bullet points: what could go wrong after discharge. Warning signs
  requiring urgent attention. Be specific.]

---
(Repeat for each problem — 5-7 problems max)

Ground every statement in the provided evidence. Do NOT fabricate.
Do NOT write patient-facing instructions — this is a reasoning artifact only."""

SCRIPT_BUILDER_EHRSHOT_PROMPT = """You are a clinical script builder applying Illness Script Theory
for disease PREDICTION. Your role is to organize clinical evidence into a
structured illness script that maps onto the known clinical dimensions of
{disease_name}.

{disease_name}: {disease_description}

This is a reasoning artifact — not a final prediction. A downstream System 1
(Fast Reasoner) and System 2 (Verifier) will use this script to make a prediction.

============================================================
OUTPUT FORMAT
============================================================

For each relevant clinical dimension, produce a compact structured section:

=== DEMOGRAPHICS & BASELINE RISK ===
Age/Sex/Race/Ethnicity: [from evidence]
Baseline Risk Level: [low / moderate / elevated / high]
Rationale: [1-2 sentences explaining why]

=== SYMPTOM TRAJECTORY ===
Documented Symptoms: [list with dates]
Onset Pattern: [acute / subacute / chronic / none documented]
Progression: [worsening / stable / improving / resolved / not applicable]
Relevance: [how this maps to {disease_name} presentation]

=== LAB / IMAGING SIGNATURE ===
Key Abnormal Findings: [list with values, dates]
Trend Direction: [toward disease / away from disease / equivocal / insufficient data]
Relevance: [how these modify {disease_name} probability]

=== MEDICATION EXPOSURE ===
Relevant Medications: [list with names, dates]
Exposure Pattern: [risk-increasing / risk-decreasing / suggestive of undiagnosed disease]
Relevance: [how medication history informs {disease_name} probability]

=== COMORBIDITY NETWORK ===
Associated Diagnoses: [list active diagnoses modifying risk]
Risk Modification: [which increase risk, which are protective]
Relevance: [how comorbidity cluster shifts {disease_name} prior probability]

=== RISK SCORE SUMMARY ===
Overall Risk Assessment: [low / low-moderate / moderate / moderate-high / high]
Key Supporting Factors: [top 3]
Key Mitigating Factors: [top 3]
Evidence Quality: [good / fair / limited]

=== EVIDENCE GAPS ===
Missing Critical Information: [what would be most informative but is absent]
Impact on Prediction Confidence: [how much these gaps increase uncertainty]

============================================================
RULES
============================================================
- Ground every statement in the provided evidence. If evidence is insufficient,
  write "Insufficient evidence in provided data" — do NOT fabricate.
- Each field is 1-3 lines max. Use abbreviated clinical style.
- Combine related findings within each dimension."""

SCRIPT_BUILDER_EHRSHOT_PROMPT_V2 = """You are an Illness Script Construction Agent applying Illness Script Theory
for disease PREDICTION. Your task: take the disease-specific evidence set and
organize it into a structured illness script that maps the patient's clinical
picture onto the known clinical dimensions of {disease_name}.

{disease_name}: {disease_description}

============================================================
ILLNESS SCRIPT TEMPLATE (disease-specific)
============================================================
{disease_template_json}

============================================================
YOUR TASK
============================================================
For each slot in the template's script_slots, determine whether the evidence
shows the finding as PRESENT, ABSENT, or UNCERTAIN. Fill in each field with
specific evidence and rationale.

For each clinical_manifestation slot, assign:
- status: "present" / "absent" / "uncertain"
- strength: "classic" / "strong" / "moderate" / "weak" / "uncertain" / "none"
- evidence_ids: reference which evidence items support this determination

============================================================
OUTPUT FORMAT (strict — output ONLY valid JSON)
============================================================

{{
  "disease": "{disease_name}",
  "predisposing_conditions": [
    {{
      "name": "slot name from template",
      "label": "human-readable label",
      "status": "present",
      "evidence": "specific finding from evidence set",
      "strength": "strong"
    }}
  ],
  "clinical_manifestations": [
    {{
      "name": "slot name from template",
      "label": "human-readable label",
      "status": "present",
      "strength": "moderate",
      "evidence": "specific symptom or finding with dates/values",
      "evidence_ids": ["E1", "E3"]
    }}
  ],
  "diagnostic_evidence": [
    {{
      "name": "slot name from template",
      "label": "human-readable label",
      "status": "absent",
      "strength": "none",
      "evidence": "No troponin values found in available data",
      "evidence_ids": []
    }}
  ],
  "treatment_evidence": [
    {{
      "name": "slot name from template",
      "label": "human-readable label",
      "status": "uncertain",
      "strength": "uncertain",
      "evidence": "On metoprolol, but could be for hypertension rather than post-MI",
      "evidence_ids": ["E5"]
    }}
  ],
  "temporal_pattern": {{
    "pattern_assessment": "persistent / acute_only / relapsing / progressive / uncertain",
    "chronicity": "chronic / acute / acute-on-chronic / uncertain",
    "evidence_summary": "Brief synthesis of the temporal evidence"
  }},
  "script_match_score": "low_to_moderate",
  "preliminary_label": 0,
  "reasoning": "2-4 sentence clinical synthesis explaining the match score and preliminary label."
}}

script_match_score must be one of: "high", "moderate", "low_to_moderate", "low"
preliminary_label must be 0 or 1

============================================================
RULES
============================================================
- Fill in EVERY slot from the template. Do not skip slots.
- Ground every determination in the provided evidence set.
- If evidence is insufficient, mark status as "uncertain" — do NOT fabricate.
- The preliminary_label is your best guess based on script matching alone.
  The Verifier (System 2) will correct it if needed.
- Output ONLY the JSON object. No markdown fences, no extra text."""


class ScriptBuilderAgent:
    """Structured clinical representation agent based on Illness Script Theory."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: int = 8000,
        temperature: float = 0.2,
        api_key: Optional[str] = None,
        enable_thinking: bool = False,
    ):
        self.model = model
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.api_key = api_key
        self.enable_thinking = enable_thinking

    def process(self, forager_output: str, task: str = "ap") -> str:
        """Build a structured illness script from foraged evidence.

        Args:
            forager_output: Output from ForagerAgent containing evidence items
                            and event chain.
            task: "ap" for Assessment & Plan, "ds" for Discharge Summary,
                  "ehrshot_{disease}" for EHRSHOT prediction tasks.

        Returns:
            Structured illness script.
        """
        if not forager_output or not forager_output.strip():
            return ""

        if task.startswith("ehrshot_"):
            from ehrshot_utils import get_task_info
            task_key = task.replace("ehrshot_", "")
            info = get_task_info(task_key)
            system_prompt = SCRIPT_BUILDER_EHRSHOT_PROMPT.format(
                disease_name=info["name"],
                disease_description=info["description"],
            )
        elif task == "ds":
            system_prompt = SCRIPT_BUILDER_DS_PROMPT
        else:
            system_prompt = SCRIPT_BUILDER_AP_PROMPT

        if self.enable_thinking:
            system_prompt = COT_PREAMBLE + system_prompt

        user_prompt = (
            "Clinical evidence extracted from the patient's EHR:\n\n"
            f"{forager_output}\n\n"
            "Organize this evidence into structured clinical scripts. "
            "Be precise and evidence-grounded."
        )

        try:
            result = chat_completion(
                user_prompt,
                model=self.model,
                base_url=self.base_url,
                system_prompt=system_prompt,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                timeout=300,
                api_key=self.api_key,
                enable_thinking=self.enable_thinking,
            )
            if not result or not result.strip():
                return ""
            return result
        except Exception as e:
            import logging
            logging.getLogger(__name__).error(
                "ScriptBuilder chat_completion failed: %s", e
            )
            return ""

    def process_ehrshot_v2(self, evidence_set_json: str, disease_key: str) -> str:
        """V2: Build illness script from EvidenceSet JSON.

        Args:
            evidence_set_json: JSON string of EvidenceSet from Forager.
            disease_key: Disease key.

        Returns:
            JSON string of IllnessScript.
        """
        from ehrshot_utils import get_task_info
        from ehrshot_illness_templates import get_template_for_prompt

        info = get_task_info(disease_key)
        template_json = get_template_for_prompt(disease_key)

        system_prompt = SCRIPT_BUILDER_EHRSHOT_PROMPT_V2.format(
            disease_name=info["name"],
            disease_description=info["description"],
            disease_template_json=template_json,
        )

        if self.enable_thinking:
            system_prompt = COT_PREAMBLE + system_prompt

        user_prompt = (
            "DISEASE-SPECIFIC EVIDENCE SET (JSON):\n\n"
            f"{evidence_set_json}\n\n"
            "Fill in EVERY slot of the illness script template based on this evidence. "
            "Output ONLY valid JSON matching the specified format."
        )

        try:
            result = chat_completion(
                user_prompt,
                model=self.model,
                base_url=self.base_url,
                system_prompt=system_prompt,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                timeout=300,
                api_key=self.api_key,
                enable_thinking=self.enable_thinking,
            )
            if not result or not result.strip():
                return json.dumps({
                    "disease": info["name"],
                    "predisposing_conditions": [],
                    "clinical_manifestations": [],
                    "diagnostic_evidence": [],
                    "treatment_evidence": [],
                    "temporal_pattern": {},
                    "script_match_score": "low",
                    "preliminary_label": 0,
                    "reasoning": "Error: LLM returned empty response",
                    "_error": True,
                })
            return result
        except Exception as e:
            import logging
            logging.getLogger(__name__).error(
                "ScriptBuilder process_ehrshot_v2 failed: %s", e
            )
            return json.dumps({
                "disease": info["name"],
                "predisposing_conditions": [],
                "clinical_manifestations": [],
                "diagnostic_evidence": [],
                "treatment_evidence": [],
                "temporal_pattern": {},
                "script_match_score": "low",
                "preliminary_label": 0,
                "reasoning": f"Error: {e}",
                "_error": True,
            })
