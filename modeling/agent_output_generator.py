"""Agent 5: Output Generator — Final Clinical Text Generation.

Takes the verified reasoning results, patient script, and original evidence,
and generates the final clinical output.

For AP: generates Assessment & Plan sections.
For DS: synthesizes a 3-part discharge summary (Diagnosis, Hospital Course,
Discharge Instructions) by reorganizing upstream agent outputs into the
evaluation-compatible format.
"""

from typing import Optional

from local_llm_client import chat_completion
import json


COT_PREAMBLE = """You are using Chain-of-Thought (CoT) reasoning. Before producing your final output,
think through the clinical evidence step by step:
(1) Review all upstream outputs and cross-reference them against the original evidence
(2) Identify the key clinical facts, decisions, and recommendations
(3) Check for consistency across sources and resolve any discrepancies
(4) Synthesize everything into a coherent, well-organized final output
Then produce your final output in the specified format.

"""

OUTPUT_GEN_AP_PROMPT = """You are an experienced ICU clinician writing the daily ICU progress note for
the medical record. Based on the verified clinical reasoning (Verification Report
+ Corrected AP), clinical scripts, and original evidence, write the complete daily
progress note.

This is the FINAL output — it goes directly into the medical record. Write in the
standard ICU attending progress note format used in MIMIC-III. Use clinical shorthand
common in physician notes: "s/p", "w/", "c/w", "h/o", "p/w", "d/t".

============================================================
OUTPUT FORMAT (exact structure required — follow the MIMIC-III ICU note format)
============================================================

Chief Complaint: [Brief primary reason for ICU stay, 1 line]

[Optional: "I saw and examined the patient, and was physically present with the ICU
Resident for key portions of the services provided. I agree with his / her note above,
including assessment and plan." — include if you mention resident/housestaff note.]

HPI:
[1-3 sentences summarizing the patient's hospital course to date. Include: age, sex,
key PMH, reason for admission, major events during the stay, current status.
Example: "78 yo female with h/o HTN, DM, OSA--s/p trach for respiratory failure
who now has persistent ventilatory failure with metabolic alkalosis."]
[Optional: "History obtained from Medical records" or similar source statement.]

24 Hour Events:
[3-6 specific events from the past 24 hours. Extract from the raw EHR and evidence.
Include actual numbers where available. Format as a flowing narrative paragraph
or bullet-style list. Include:]
- Clinical changes (fevers, desaturation, mental status changes)
- Medication starts/stops/dose changes with specific drug names
- Procedures, line placements/removals
- Key lab results with actual values and comparison to prior if available
- Consults or family discussions
- Any acute events or rapid responses

Allergies:
[From EHR or "No Known Drug Allergies"]

[Optional sections if data available:]
Last dose of Antibiotics:
Infusions:
[Current infusions with rates from the EHR]

Labs / Radiology:
[Extract relevant recent lab values from the raw EHR. List as inline values
similar to physician notes: "9.4 g/dL  Hgb, 165 K/uL  Plt, 1.2 mg/dL  Cr,
49 mEq/L  HCO3, 3.8 mEq/L  K, 14 mg/dL  BUN, 97 mEq/L  Cl, 147 mEq/L  Na".
Include ABG values if available: "7.37/85/69/49/19". Include relevant imaging
findings from the evidence. Only include data actually present in the input.]

Assessment and Plan:
[Start with a 2-4 sentence summary paragraph about the patient — who they are,
what brought them to the ICU, the current clinical picture, and the key issues
driving today's management. Use natural clinical narrative style.
Example: "78 yo female with significant obesity/hypoventilation who now has
persistent ventilatory failure in the setting of compensated pH. This may be
driven by significant hypercarbia across the night and with diurnal presence of
significant elevations in HCO3- she has a drive to keep PCO2 only at 85-90
which is unacceptable."]

[Then list each active problem with a numbered format. Use the corrected AP
from the Verification Report to determine which problems to include. For each:]

1)[Problem Name]-[Specific assessment and plan items, using dashes for sub-items]
   -[Concrete plan item with specific medication, dose, or intervention]
   -[Concrete plan item]

2)[Problem Name]-[Assessment and plan...]
   -[Plan item]
   -[Plan item]

[Continue for all active problems. Use natural clinical shorthand. Be specific:
"Vancomycin 1500mg IV q12h" not just "antibiotics". Reference actual lab values,
vent settings, medication doses from the input data.]

ICU Care:
Nutrition: [diet order, tube feed type/rate, or NPO status — from input data]
Glycemic Control: [insulin regimen and glucose targets — from input data]
Lines: [list each line with insertion date if known, from input data. Include
PIV, central line, arterial line, dialysis catheter, Foley, chest tube, ETT/trach]

Prophylaxis:
DVT: [agent, dose, route. If contraindicated, state why. If mechanical only, say so.]
Stress ulcer: [agent, dose, route, or "PPI" / "H2 blocker"]
VAP: [HOB elevation, oral care, sedation vacation, SBT readiness if intubated]

Comments:
[Optional: any additional notes]

Communication: Comments:
[Optional: family update, goals-of-care discussion notes]

Code Status: [Full code / DNR / DNI / DNR-DNI — from input if documented.
If not documented, state "Not documented"]

Disposition: [Current location (ICU), planned transfer destination or criteria]

Total time spent: [From input if available, otherwise estimate based on complexity]

============================================================
RULES
============================================================
- This format mimics real MIMIC-III ICU progress notes. Match the style closely.
- Use clinical shorthand: "s/p", "w/", "c/w", "h/o", "p/w", "d/t", "s/b".
- Extract and include real numbers from the input data (labs, vitals, med doses).
- Do NOT fabricate lab values or clinical events. If data is not in the input,
  either omit that section or state it was not assessed/documented.
- The Assessment and Plan section is the most important — spend most of your
  effort here. The summary paragraph should be natural and clinically insightful.
- Number problems as "1)Problem Name-" not with markdown headers.
- Write in natural clinical prose — this is a real medical note, not structured data.
- If a section has no data available, it's better to omit it than to write "none."
- Be specific about medications, doses, routes, and interventions."""



OUTPUT_GEN_DS_PROMPT = """Role: You are a clinician writing the final discharge summary.

You are given:
1. System 2's verified discharge instructions
2. Patient-specific illness scripts (one per active clinical problem)
3. Key clinical evidence (evidence items + event chain)

Synthesize these into a 3-part discharge summary. Use EXACTLY these three
headers at the start of each section — no extra characters, no dashes,
no markdown formatting around them:

Part 1: Diagnosis
Part 2: Hospital Course Summary
Part 3: Discharge Instructions

Each header must appear on its own line, exactly as written above.

Follow these formatting rules for each part:

--- Part 1: Diagnosis ---
- This section lists FORMAL MEDICAL DIAGNOSES only — diseases, syndromes, and
  medical conditions. Not every illness script needs to appear here.
- List Primary Diagnosis first (the main reason for this hospitalization),
  then Secondary Diagnoses (active comorbidities and newly diagnosed conditions).

WHAT TO INCLUDE — only items that are actual diseases or medical conditions:
  - The disease/condition that caused this admission
  - Active chronic conditions being managed during the stay
  - New conditions diagnosed during the hospitalization

WHAT TO EXCLUDE — these are NOT diagnoses and must NOT appear in Part 1:
  - Code status (Full Code, DNR, DNI) — this is a directive, not a diagnosis
  - Care/support needs (tube feeding, tracheostomy care, wound care, IV access)
  - Isolated lab abnormalities (hypokalemia, hyperglycemia) unless they are the
    primary diagnosis itself (e.g., "Hypokalemia" is fine for a diabetes
    admission; "Hypokalemia" alone is not a discharge diagnosis)
  - Symptoms or exam findings (altered mental status, edema, perianal
    excoriation) — find the underlying disease instead
  - Risk scores or staging descriptions (Braden score, fall risk, "stage I")

- Use SHORT, formal medical diagnosis names (1-5 words each).
- BAD: "Ventilator-dependent respiratory failure secondary to extreme low
  lung compliance and high airway resistance (status post tracheostomy)"
- GOOD: "Ventilator-dependent chronic respiratory failure"
- BAD: "Atrial fibrillation with rare/occasional ectopy and hemodynamic
  instability"
- GOOD: "Atrial fibrillation"
- For each illness script: if its "Formal Diagnosis Name" is a real disease or
  condition, distill it to its shortest accurate form. If it describes a care
  need, symptom, or risk — skip it. Drop mechanism details — those go in Part 2.

--- Part 2: Hospital Course Summary ---
- Organize by clinical problem. Start each problem with "# Problem Name:" on
  a new line, followed by the narrative for that problem.
- Pattern for each problem: what was found → what was done → response →
  current status at discharge.
- Include specific dates, medication names, doses, procedures, and lab
  values mentioned in the scripts and evidence.
- Use the illness scripts' Background, Treatments During Hospitalization,
  and Current Status fields. Reference the evidence Event Chain for timeline.
- Write in a dense, clinical narrative style — like a physician's note.

--- Part 3: Discharge Instructions ---
- Write in patient-friendly language. Avoid medical jargon.
- Use System 2's verified discharge instructions as the primary source.
- Include: where the patient is going (disposition), medication guidance,
  activity and diet recommendations, warning signs to report, and all
  follow-up appointments.
- Write in clear paragraphs with specific, actionable instructions.

Do NOT introduce new clinical facts. Do NOT skip any section.
Do NOT repeat or reformat the section headers (no dashes, no markdown
around them). Write each header once, plain, on its own line, then the
content immediately below it.

============================================================
COMPLETE EXAMPLE — follow this exact format and level of detail
============================================================

Part 1: Diagnosis
Primary Diagnosis: Acute hypoxic respiratory failure secondary to
community-acquired pneumonia.
Secondary Diagnoses: Hypertension, Type 2 diabetes mellitus, Anemia,
Hypokalemia.

Part 2: Hospital Course Summary
# Acute Hypoxic Respiratory Failure / Pneumonia:
Patient presented with 3-day history of productive cough, fever, and
worsening dyspnea. Initial SpO2 84% on room air, placed on 2L NC with
improvement to 95%. CXR showed right lower lobe infiltrate. Started on
Ceftriaxone 1g IV daily and Azithromycin 500mg IV daily on 2119-04-16.
Blood cultures negative. WBC improved from 18.2 to 9.4 over hospital stay.
Oxygen weaned to room air by hospital day 3 with SpO2 96%. Lungs clear at
discharge.

# Hypertension:
Chronic hypertension, home Metoprolol 25mg daily held on admission due to
borderline BP. Restarted on hospital day 2. BP remained well-controlled
(120-135/70-85).

# Type 2 Diabetes Mellitus:
Home insulin sliding scale continued. Glucose ranged 110-180 mg/dL. HbA1c
8.2%. Discharged on home regimen.

# Anemia:
Admission Hgb 9.6 g/dL, likely chronic. Started on Ferrous Sulfate 325mg
daily. Discharge Hgb 10.1 g/dL.

Part 3: Discharge Instructions
You are being discharged home today. Please follow these instructions
carefully:

Medications: Take Metoprolol 25mg once daily for blood pressure. Take
Ferrous Sulfate 325mg once daily for anemia. Continue your insulin as
directed by your diabetes care plan. Finish all antibiotic doses as
prescribed.

Activity: You may resume light activities. Avoid strenuous exercise for
1 week. Walk daily as tolerated.

Diet: Continue a low-sodium, diabetic diet. Drink plenty of fluids.

Follow-up: See your primary care doctor in 1 week. See cardiology in
2 weeks. If you have trouble breathing, chest pain, fever above 100.4 F,
or new confusion, go to the emergency room immediately.

END OF EXAMPLE"""


OUTPUT_GEN_EHRSHOT_PROMPT = """You are the final Output Generator for a clinical PREDICTION task.
Based on the verified clinical reasoning (Verification Report + Verified Prediction),
illness script, and original evidence, generate a structured prediction report.

{disease_name}: {disease_description}

You MUST output a single valid JSON object. No text outside the JSON, no markdown fences.

Required JSON fields:
- prediction: 0 (No - will NOT develop disease within 1 year) or 1 (Yes)
- confidence: float 0.0 to 1.0
- reasoning: 2-4 sentence clinical synthesis
- key_evidence_supporting: list of strings
- key_evidence_against: list of strings
- risk_factors_identified: list of strings
- protective_factors: list of strings
- alternative_explanations: list of strings
- evidence_quality: "good" / "fair" / "limited"
- verification_checks_passed: integer 0-5
- system1_prediction: 0 or 1
- system1_confidence: float 0-1
- system2_prediction: 0 or 1
- system2_confidence: float 0-1

Be conservative — when evidence is equivocal, default toward No (prediction=0).
Ground every claim in the provided inputs."""


OUTPUT_GEN_EHRSHOT_PROMPT_V2 = """You are the final Binary Output Generator for a clinical PREDICTION task.
Based on the verified clinical reasoning (Verification Report), extract the
final binary prediction and confidence.

{disease_name}: {disease_description}

============================================================
OUTPUT FORMAT (strict — output ONLY valid JSON)
============================================================

{{
  "prediction": 0,
  "confidence": 0.70,
  "internal_rationale": "One sentence summarizing the core reason for this prediction."
}}

prediction: 0 or 1 (integer)
confidence: float 0.0 to 1.0
internal_rationale: brief summary (this is saved but not submitted for evaluation)

============================================================
RULES
============================================================
- Extract the verified_prediction from the Verification Report.
- If the verification report is internally inconsistent or missing, default to prediction=0 with confidence=0.5.
- Be conservative — when evidence is equivocal, default toward No (prediction=0).
- Output ONLY the JSON object. No markdown fences, no extra text."""


class OutputGeneratorAgent:
    """Generates the final clinical output from verified reasoning results.

    AP: generates Assessment & Plan sections.
    DS: synthesizes a 3-part discharge summary (Diagnosis, Hospital Course,
    Discharge Instructions) from upstream agent outputs.
    """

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

    def process(
        self,
        verification_report: str,
        patient_script: str,
        original_evidence: str,
        raw_ehr: str = "",
        task: str = "ap",
    ) -> str:
        """Generate the final clinical output.

        Args:
            verification_report: Verifier/System2 output.
            patient_script: Structured illness scripts from ScriptBuilderAgent.
            original_evidence: Forager's evidence output.
            raw_ehr: Original raw EHR string (optional).
            task: "ap" or "ds".

        Returns:
            Final clinical text ready for writing to file.
        """
        if task.startswith("ehrshot_"):
            from ehrshot_utils import get_task_info
            task_key = task.replace("ehrshot_", "")
            info = get_task_info(task_key)
            system_prompt = OUTPUT_GEN_EHRSHOT_PROMPT.format(
                disease_name=info["name"],
                disease_description=info["description"],
            )
            user_prompt_parts = [
                "=== VERIFICATION REPORT & VERIFIED PREDICTION ===",
                verification_report or "(not available)",
                "",
                "=== ILLNESS SCRIPT ===",
                patient_script or "(not available)",
                "",
                "=== KEY CLINICAL EVIDENCE ===",
                original_evidence or raw_ehr or "(not available)",
                "",
                "Generate the final structured prediction JSON based on the above.",
            ]
        elif task == "ds":
            system_prompt = OUTPUT_GEN_DS_PROMPT
            user_prompt_parts = [
                "=== SYSTEM 2 VERIFIED DISCHARGE INSTRUCTIONS ===",
                verification_report or "(not available)",
                "",
                "=== PATIENT-SPECIFIC ILLNESS SCRIPTS ===",
                patient_script or "(not available)",
                "",
                "=== KEY CLINICAL EVIDENCE ===",
                original_evidence or "(not available)",
                "",
                "Synthesize the above information into the 3-part discharge summary "
                "format with the exact headers: Part 1: Diagnosis, "
                "Part 2: Hospital Course Summary, Part 3: Discharge Instructions.",
            ]
        else:
            system_prompt = OUTPUT_GEN_AP_PROMPT
            user_prompt_parts = [
                "=== VERIFIED CLINICAL REASONING ===",
                verification_report or "(not available)",
                "",
                "=== PATIENT SCRIPT ===",
                patient_script or "(not available)",
                "",
                "=== KEY CLINICAL EVIDENCE ===",
                original_evidence or raw_ehr or "(not available)",
                "",
                "Generate the complete ICU progress note following the exact format "
                "specified above. Match the MIMIC-III style with numbered problems, "
                "clinical shorthand, and natural narrative prose. Extract all "
                "available labs, vitals, medications, and events from the raw EHR.",
            ]

        if self.enable_thinking:
            system_prompt = COT_PREAMBLE + system_prompt

        user_prompt = "\n".join(user_prompt_parts)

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
                "OutputGenerator chat_completion failed: %s", e
            )
            return ""

    def process_ehrshot_v2(self, verification_json: str, disease_key: str,
                           gold_block: str = "") -> str:
        """V2: Simplified binary output extraction from VerificationOutput JSON.

        Args:
            verification_json: JSON string of VerificationOutput.
            disease_key: Disease key.
            gold_block: Optional formatted gold reference examples.

        Returns:
            JSON string of FinalOutput {{prediction, confidence, internal_rationale}}.
        """
        from ehrshot_utils import get_task_info

        info = get_task_info(disease_key)
        system_prompt = OUTPUT_GEN_EHRSHOT_PROMPT_V2.format(
            disease_name=info["name"],
            disease_description=info["description"],
        )

        if self.enable_thinking:
            system_prompt = COT_PREAMBLE + system_prompt

        prompt_parts = [
            "=== VERIFICATION REPORT (JSON) ===",
            verification_json,
        ]
        if gold_block:
            prompt_parts.extend(["", gold_block])
        prompt_parts.extend([
            "",
            "Extract the verified_prediction and verified_confidence. "
            "Produce the final binary output. Output ONLY valid JSON.",
        ])
        user_prompt = "\n".join(prompt_parts)

        try:
            result = chat_completion(
                user_prompt,
                model=self.model,
                base_url=self.base_url,
                system_prompt=system_prompt,
                max_tokens=2000,  # small, just extracting from upstream
                temperature=0.1,
                timeout=300,
                api_key=self.api_key,
                enable_thinking=self.enable_thinking,
            )
            if not result or not result.strip():
                return json.dumps({
                    "prediction": 0,
                    "confidence": 0.5,
                    "internal_rationale": "Error: LLM returned empty response",
                    "_error": True,
                })
            return result
        except Exception as e:
            import logging
            logging.getLogger(__name__).error(
                "OutputGenerator process_ehrshot_v2 failed: %s", e
            )
            return json.dumps({
                "prediction": 0,
                "confidence": 0.5,
                "internal_rationale": f"Error: {e}",
                "_error": True,
            })
