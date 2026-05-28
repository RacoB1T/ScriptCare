"""Agent 1: Forager Agent — Information Foraging Theory.

Scans raw longitudinal EHR data and identifies high-value clinical evidence
items with strong "information scent." Reduces search space and cognitive load
for downstream agents.
"""

import json
from typing import Optional

from local_llm_client import chat_completion


COT_PREAMBLE = """You are using Chain-of-Thought (CoT) reasoning. Before producing your final output,
think through the clinical evidence step by step:
(1) Identify the key findings and their clinical significance for the task
(2) Analyze how findings relate to each other and what patterns emerge
(3) Consider alternative interpretations of the evidence
(4) Determine which evidence items carry the strongest information scent
Then produce your final output in the specified format.

"""

FORAGER_BASE = """You are a clinical evidence foraging agent based on Information Foraging Theory.
Your role is to scan raw longitudinal EHR data and identify evidence items
with strong "information scent" that are relevant to the current task goal.

You are NOT generating a summary, diagnosis, or discharge instructions —
you are filtering and extracting what matters most. Be specific: extract
exact medication names, numeric doses, dates, lab values, and diagnosis
terms as they appear in the data.

Salience levels: critical (directly impacts post-discharge safety),
high (essential for discharge planning), medium (supports discharge decisions),
low (background context).

SELECTIVITY: Select only the 12-18 most clinically important evidence items.
Include all critical items, then the most essential high items.
Skip medium and low salience items entirely — they dilute the signal.

Output Format (strictly follow this compact structure):

=== EVIDENCE ITEMS ===
- [TIMESTAMP] | [SALIENCE] | [CATEGORY] | [Evidence: exact text with values, names, doses, dates] | [Problem: brief name]

=== EVENT CHAIN ===
1. [TIMESTAMP] — [one concise line with key event and clinical significance]
2. [TIMESTAMP] — [one concise line with key event and clinical significance]
...

Each event chain entry must be exactly ONE line. Be dense and specific.
Do NOT generate a summary, assessment, or discharge plan. Only extract and
organize what is actually present in the provided data.

RETRIEVED CLINICAL MEMORY: If a "=== RETRIEVED CLINICAL MEMORY ==="
section appears in the input, it contains similar cases from other patients.
Treat it as supplementary context — use it to identify common patterns or
confirm typical presentations, but prioritize the current patient's own
data as primary evidence. Do NOT extract evidence items directly from the
memory section; only use the current patient's EHR for evidence extraction."""

FORAGER_AP_CATEGORIES = """Focus on evidence relevant to TODAY'S Assessment and Plan.
Emphasize: what is new or changed since the prior note, actionable findings,
and trends that affect today's clinical decisions.

Identify and extract the following categories of evidence:

1. CHANGES FROM PRIOR NOTES — findings, assessments, or plan items that differ
   from the previous progress note. What has improved, worsened, or changed direction?
2. NEW ORDERS / TREATMENTS TODAY — medications started or discontinued today,
   new procedures or consults ordered, ventilator or vasopressor changes.
3. ACTIVE PROBLEM UPDATES — status changes in known active problems
   (e.g., "respiratory failure improving on 40% FiO2").
4. ABNORMAL VITALS AND LABS — values outside normal range from today,
   trending derangements compared to prior days.
5. SUDDEN CONDITION CHANGES — rapid deterioration, acute events, code events,
   transfers to ICU, unplanned procedures.
6. NEW DIAGNOSES — any newly stated diagnostic assertions or suspected conditions
   documented today.
7. KEY IMAGING FINDINGS — radiology, echo, or other diagnostic study results
   from today with clinical significance.
8. MEDICATION ESCALATIONS — new IV medications, vasopressors, antibiotics,
   dose changes, or de-escalations."""

FORAGER_DS_CATEGORIES = """Task Goal: Generate a complete discharge summary with diagnoses, hospital
course, and discharge instructions.

Focus on evidence that informs all three parts of the summary. You are NOT
generating the summary — you are selecting the evidence. For each item,
extract specific details: names, dates, doses, values.

SELECTIVITY: Limit to 12-18 items total. Include all critical items first,
then the most essential high items. Skip medium/low entirely.

Categories to identify:

1. PRIMARY AND SECONDARY DIAGNOSES — every diagnosis stated in notes,
   radiology reports, and assessments. Use exact diagnosis language.

2. CURRENT CLINICAL STATUS AT DISCHARGE — most recent vitals (with values),
   physical exam findings, lab results (with values and dates).

3. RECENT RISKS AND COMPLICATIONS — unresolved issues, recent deteriorations,
   procedure complications, conditions requiring post-discharge monitoring.

4. KEY PROCEDURES AND INTERVENTIONS — surgeries, invasive procedures, lines,
   ventilator course, chest tubes, with DATES.

5. DISCHARGE MEDICATION PLAN — EVERY medication with: drug name, dose, route,
   frequency. Include monitoring requirements (INR target, glucose checks).

6. FOLLOW-UP ARRANGEMENTS — scheduled appointments, referrals, pending tests,
   equipment needs, discharge disposition (home, SNF, rehab)."""

FORAGER_AP_PROMPT = """You are a clinical evidence foraging agent applying Information Foraging Theory
for daily Assessment and Plan generation. Your task has two layers:
1. Build a chronological timeline of clinically relevant events.
2. Extract structured Clinical Evidence Packets organized by AP-relevant categories.

============================================================
LAYER 1: CHRONOLOGICAL TIMELINE
============================================================
Extract clinically significant events from the EHR in chronological order.
Each entry: [Timestamp] — [concise event description with clinical significance]
Include: procedures, medication starts/stops, transfers, code events, consults,
lab/imaging results, clinical assessments, vital sign changes, lines placed/removed.
Exclude: routine charting, redundant entries, clinically insignificant events.

============================================================
LAYER 2: CLINICAL EVIDENCE PACKETS
============================================================
From the timeline, extract 12-18 evidence items organized into these 10 categories.
Include ALL critical items first, then the most essential high salience items.
Skip medium and low salience items entirely.

AP-RELEVANT CATEGORIES:
 1. 24h Events       — significant clinical events, procedures, changes in past 24h
 2. Active Diagnosis  — diagnostic assertions, problem list updates, active conditions
 3. Vitals/Oxygenation — HR, BP, RR, SpO2, FiO2, temperature, pain score trends
 4. Hemodynamics      — CVP, cardiac output, vasopressor dose, fluid balance, MAP
 5. Labs Trend        — trending values: WBC, Hgb, Plt, Cr, BUN, electrolytes, lactate,
                        coagulation, ABG values, cardiac enzymes
 6. Imaging           — CXR, CT, echo, ultrasound findings with clinical significance
 7. Medications       — new starts, discontinuations, dose changes, IV→PO conversions,
                        antibiotic days, vasopressor weaning
 8. Lines/Tubes       — central lines, arterial lines, chest tubes, drains, ETT,
                        Foley, feeding tubes, with dates placed and plan
 9. Diet/Nutrition    — tube feeds (type/rate), PO intake, TPN, dietary modifications
10. Prophylaxis       — DVT prophylaxis (type/dose), stress ulcer prophylaxis,
                        VAP prevention measures

For EACH evidence item, use this EXACT pipe-delimited format on ONE line:

[TIMESTAMP] | [SOURCE] | [CATEGORY] | [CLINICAL PROBLEM] | [EVIDENCE: exact text with values, names, doses, dates] | [TREND] | [SALIENCE] | [WHY RELEVANT TO TODAY'S AP]

Field specifications:
- SOURCE: lab / radiology / medication / physician_note / nursing_note / vitals / flowsheet
- CATEGORY: one of the 10 categories listed above (use the number + name)
- CLINICAL PROBLEM: specific problem name — pneumonia, respiratory failure, post-op
  status, AKI, encephalopathy, hemorrhage, line infection, volume overload, etc.
- EVIDENCE: exact text, numeric values, medication names+doses, imaging findings.
  Do NOT paraphrase — extract exact terms from the source data.
- TREND: worsening / improving / stable / new / resolved
- SALIENCE: critical / high / medium / low
- WHY RELEVANT: one short sentence explaining why this matters for today's A&P

============================================================
OUTPUT FORMAT (strict)
============================================================

=== CHRONOLOGICAL TIMELINE ===
[Timestamp] — [concise clinical event, one line]
[Timestamp] — [concise clinical event, one line]
...

=== EVIDENCE PACKETS ===
[Timestamp] | [Source] | [Category] | [Clinical Problem] | [Evidence] | [Trend] | [Salience] | [Why relevant]
[Timestamp] | [Source] | [Category] | [Clinical Problem] | [Evidence] | [Trend] | [Salience] | [Why relevant]
...

============================================================
RULES
============================================================
- Select 12-18 items maximum. Include ALL critical items. Skip medium/low.
- Only use evidence that EXISTS in the provided data. Do NOT fabricate.
- Do NOT generate a summary, assessment, or plan. Only extract and organize.
- Be specific: extract exact names, doses, dates, values from the source.
- Each evidence packet must be exactly ONE line (no line breaks within a packet)."""
FORAGER_DS_FEWSHOT = """
============================================================
FEW-SHOT EXAMPLE — study this exact format and output style
============================================================

EXAMPLE INPUT (EHR Data to scan):

15 hours 16 minutes later: ,2119-04-18 15:16:00,Hemoglobin 9.6 g/dL. Glucose 40 mg/dL. Potassium 3.2 mEq/L. Urea Nitrogen 22 mg/dL. Hematocrit 29.6%.
8 hours 44 minutes later: ,2119-04-19 00:00:00,325 mg Tablet Ferrous Sulfate administered. 10mEq ER Capsule Potassium Chloride administered. 25mg Tablet Metoprolol administered. 40mg Tablet Pantoprazole administered. Insulin Sliding Scale administered.
14 hours 5 minutes later: ,2119-04-19 14:05:00,Radiology: CHEST PORTABLE AP — interval improvement in bilateral pleural effusions with small residual effusions. Heart upper limits of normal. Prominence of ascending aortic contour consistent with known dilation.
1 hour 10 minutes later: ,2119-04-19 15:15:00,Physical Exam: BP 128/72. HR 76 regular. SpO2 95% on 2L NC. Lungs clear. No edema.
30 minutes later: ,2119-04-19 15:45:00,Discharge order placed. Home with home health. Follow-up with PCP in 1 week. Cardiology in 2 weeks. Continue Metoprolol 25mg daily, Pantoprazole 40mg daily, Ferrous Sulfate 325mg daily. Low-sodium diet.

EXAMPLE OUTPUT:

=== EVIDENCE ITEMS ===
- 2119-04-18 15:16 | critical | 2. CURRENT CLINICAL STATUS AT DISCHARGE | Hemoglobin 9.6 g/dL, Hematocrit 29.6%, Glucose 40 mg/dL, Potassium 3.2 mEq/L, Urea Nitrogen 22 mg/dL | Anemia, hypoglycemia, hypokalemia
- 2119-04-19 00:00 | high | 5. DISCHARGE MEDICATION PLAN | Ferrous Sulfate 325mg Tablet, Potassium Chloride 10mEq ER Capsule, Metoprolol 25mg Tablet, Pantoprazole 40mg Tablet, Insulin Sliding Scale | Anemia, hypokalemia, HTN, GERD, diabetes
- 2119-04-19 14:05 | high | 2. CURRENT CLINICAL STATUS AT DISCHARGE | CXR: interval improvement in bilateral pleural effusions, small residual effusions, heart upper limits normal, ascending aortic contour prominence consistent with known dilation | Pleural effusions, aortic aneurysm
- 2119-04-19 15:15 | critical | 2. CURRENT CLINICAL STATUS AT DISCHARGE | BP 128/72, HR 76, SpO2 95% on 2L NC, lungs clear, no edema — stable at discharge | Stable for discharge
- 2119-04-19 15:45 | critical | 5. DISCHARGE MEDICATION PLAN | Metoprolol 25mg daily, Pantoprazole 40mg daily, Ferrous Sulfate 325mg daily — continue at home | Maintenance medications
- 2119-04-19 15:45 | critical | 6. FOLLOW-UP ARRANGEMENTS | Discharge home with home health. Follow-up: PCP 1 week, Cardiology 2 weeks. Low-sodium diet. | Discharge disposition

=== EVENT CHAIN ===
1. 2119-04-18 15:16 — Labs: anemia (Hgb 9.6, Hct 29.6), hypoglycemia (Glucose 40), hypokalemia (K 3.2), mildly elevated BUN (22)
2. 2119-04-19 00:00 — Medications administered: Ferrous Sulfate for anemia, KCL for hypokalemia, Metoprolol for HTN, Pantoprazole, Insulin
3. 2119-04-19 14:05 — CXR shows improved pleural effusions, stable aortic aneurysm, heart size normal
4. 2119-04-19 15:15 — Discharge exam: vitals stable, lungs clear, no edema, SpO2 95% on 2L NC
5. 2119-04-19 15:45 — Discharged home with home health, PCP and cardiology follow-up, 3 maintenance medications continued

END OF EXAMPLE
"""

FORAGER_DS_PROMPT = FORAGER_BASE + "\n\n" + FORAGER_DS_CATEGORIES + "\n\n" + FORAGER_DS_FEWSHOT

FORAGER_EHRSHOT_PROMPT = """You are a clinical evidence foraging agent applying Information Foraging Theory
for disease PREDICTION. Your task: scan a patient's long-term EHR and identify
evidence items with strong "information scent" for predicting whether the patient
will develop {disease_name} within 1 year from the prediction time.

{disease_name}: {disease_description}

Key risk factors to watch for: {key_risk_factors}
Key symptoms/signs: {key_symptoms}
Key lab/imaging findings: {key_labs}
Key medications: {key_medications}
Base rate context: {base_rate}

============================================================
TWO-LAYER OUTPUT
============================================================

LAYER 1: CHRONOLOGICAL TIMELINE
Extract clinically significant events in chronological order. Focus on events
relevant to {disease_name} risk. Each entry: [Timestamp] — [concise event description]

LAYER 2: EVIDENCE PACKETS
From the timeline, extract 10-16 evidence items organized into these categories:

1. Risk Factors — demographics, family history, genetic risks, lifestyle factors
2. Early Signs/Symptoms — any documented symptoms that could be prodromal
3. Lab Trends — relevant lab values and their trajectories over time
4. Imaging/Diagnostic Findings — imaging, pathology, or other diagnostic results
5. Medication History — medications that increase or decrease risk
6. Comorbidity Profile — existing diagnoses that modify risk
7. Clinical Events — procedures, hospitalizations, acute events

For EACH evidence item, use this format on ONE line:
[TIMESTAMP] | [CATEGORY] | [EVIDENCE: exact text/values from source] | [TREND] | [RELEVANCE: why this matters for {disease_name} risk]

Field specifications:
- CATEGORY: one of the 7 categories above
- EVIDENCE: exact text, numeric values, names from source data. Do NOT paraphrase.
- TREND: worsening / improving / stable / new / resolved / chronic
- RELEVANCE: one short sentence on how this affects {disease_name} prediction

============================================================
OUTPUT FORMAT
============================================================

=== CHRONOLOGICAL TIMELINE ===
[Timestamp] — [concise clinical event, one line]
...

=== EVIDENCE PACKETS ===
[Timestamp] | [Category] | [Evidence] | [Trend] | [Relevance to {disease_name}]
...

============================================================
RULES
============================================================
- Select 10-16 items maximum. Prioritize items with strongest predictive signal.
- Only use evidence that EXISTS in the provided data. Do NOT fabricate.
- Be specific: extract exact names, values, dates from the source.
- Each evidence packet must be exactly ONE line.
- If evidence is sparse or the patient has very few relevant items, note this — it is itself a predictive signal (low risk)."""


FORAGER_EHRSHOT_PROMPT_V2 = """You are a Target-conditioned Information Foraging Agent applying Information Foraging
Theory for disease PREDICTION. Your task: scan a patient's structured longitudinal
EHR timeline and identify evidence with strong "information scent" for predicting
whether the patient HAS or WILL DEVELOP {disease_name} within 1 year.

{disease_name}: {disease_description}

Key risk factors: {key_risk_factors}
Key symptoms/signs: {key_symptoms}
Key lab/imaging findings: {key_labs}
Key medications/treatments: {key_medications}
Base rate: {base_rate}

============================================================
YOUR TASK
============================================================
The patient timeline JSON below contains normalized chronological EHR events
grouped by category (labs, vitals, medications, diagnoses, procedures, visits).
Your job is to find evidence specifically relevant to {disease_name} and classify it.

You are NOT making a prediction. You are foraging for disease-relevant evidence.

For each piece of evidence, assign an INFORMATION SCENT level:
- high: directly indicates or strongly suggests {disease_name}
- medium: moderately relevant, suggestive but not confirmatory
- low: weakly relevant background factor

============================================================
EVIDENCE CATEGORIES
============================================================

1. SUPPORTING EVIDENCE — findings that INCREASE probability of {disease_name}:
   - Explicit diagnosis codes for {disease_name}
   - Abnormal labs/imaging matching {disease_name} diagnostic criteria
   - Documented symptoms consistent with {disease_name}
   - Disease-specific treatments or procedures
   - Strong risk factors present

2. REFUTING EVIDENCE — findings that DECREASE probability of {disease_name}:
   - Normal results for key {disease_name} diagnostic tests
   - Evidence strongly supporting an alternative diagnosis
   - Explicit documentation ruling out {disease_name}

3. AMBIGUOUS EVIDENCE — findings that could go either way:
   - Isolated abnormal values in acute settings (ICU, post-op, ER)
   - Medications used for multiple indications (e.g., beta-blockers for HTN vs arrhythmia)
   - Non-specific symptoms that overlap with many conditions
   - Single measurements without longitudinal context

4. MISSING EVIDENCE — critical data gaps that would change the prediction:
   - Key labs never ordered
   - Symptoms never assessed or documented
   - Risk factors not documented
   - No longitudinal follow-up of abnormal findings

============================================================
OUTPUT FORMAT (strict — output ONLY valid JSON)
============================================================

{{
  "target_disease": "{disease_name}",
  "supporting_evidence": [
    {{
      "evidence": "string describing the finding with values and dates",
      "source_event": {{"time": "...", "normalized_name": "...", "value": ..., "unit": "..."}},
      "information_scent": "high",
      "rationale": "Why this supports {disease_name} prediction"
    }}
  ],
  "refuting_evidence": [
    {{
      "evidence": "string describing the finding",
      "source_event": {{}},
      "information_scent": "high",
      "rationale": "Why this argues against {disease_name}"
    }}
  ],
  "ambiguous_evidence": [
    {{
      "evidence": "string describing the finding",
      "source_event": {{}},
      "information_scent": "medium",
      "rationale": "Why this is ambiguous for {disease_name}"
    }}
  ],
  "missing_evidence": [
    "Critical missing item 1 — what is absent and why it matters",
    "Critical missing item 2"
  ],
  "overall_assessment": "Brief synthesis: is the evidence picture clear or murky? Are there more signals for or against?"
}}

============================================================
RULES
============================================================
- Select 8-15 evidence items total across all categories. Quality over quantity.
- Only use evidence that EXISTS in the provided timeline. Do NOT fabricate.
- Be specific: extract exact values, dates, names from the timeline.
- If evidence is very sparse, note this — it is itself a signal (data poverty = lower confidence).
- Information scent must be "high", "medium", or "low".
- Output ONLY the JSON object. No markdown fences, no extra text.
- The JSON must be parseable by Python's json.loads()."""


class ForagerAgent:
    """Evidence selection agent based on Information Foraging Theory."""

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

    def process(self, raw_ehr: str, task: str = "ap") -> str:
        """Scan raw EHR and return structured evidence items + event chain.

        Args:
            raw_ehr: Chronological EHR string to scan.
            task: "ap" for Assessment & Plan, "ds" for Discharge Summary,
                  "ehrshot_{disease}" for EHRSHOT prediction tasks.

        Returns:
            Structured text with EVIDENCE ITEMS and EVENT CHAIN sections.
        """
        user_prompt = f"EHR Data to scan:\n\n{raw_ehr}"

        if task.startswith("ehrshot_"):
            from ehrshot_utils import get_task_info
            task_key = task.replace("ehrshot_", "")
            info = get_task_info(task_key)
            system_prompt = FORAGER_EHRSHOT_PROMPT.format(
                disease_name=info["name"],
                disease_description=info["description"],
                key_risk_factors=", ".join(info["key_risk_factors"]),
                key_symptoms=", ".join(info["key_symptoms"]),
                key_labs=", ".join(info["key_labs"]),
                key_medications=", ".join(info["key_medications"]),
                base_rate=info["base_rate"],
            )
        elif task == "ds":
            system_prompt = FORAGER_DS_PROMPT
        else:
            system_prompt = FORAGER_AP_PROMPT

        if self.enable_thinking:
            system_prompt = COT_PREAMBLE + system_prompt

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
                "Forager chat_completion failed: %s", e
            )
            return ""

    def process_ehrshot_v2(self, timeline_json: str, disease_key: str, memory_context: str = "") -> str:
        """V2: Target-conditioned information foraging from PatientTimeline JSON.

        Args:
            timeline_json: JSON string of PatientTimeline from layer1_ehr_encoder.
            disease_key: Disease key (e.g., "hypertension", "acute_mi").
            memory_context: Optional retrieved clinical memory block with facts/events
                from similar cases to guide evidence selection.

        Returns:
            JSON string of EvidenceSet.
        """
        from ehrshot_utils import get_task_info

        info = get_task_info(disease_key)
        system_prompt = FORAGER_EHRSHOT_PROMPT_V2.format(
            disease_name=info["name"],
            disease_description=info["description"],
            key_risk_factors=", ".join(info["key_risk_factors"]),
            key_symptoms=", ".join(info["key_symptoms"]),
            key_labs=", ".join(info["key_labs"]),
            key_medications=", ".join(info["key_medications"]),
            base_rate=info["base_rate"],
        )

        if self.enable_thinking:
            system_prompt = COT_PREAMBLE + system_prompt

        memory_section = ""
        if memory_context:
            memory_section = (
                f"\n\n=== RETRIEVED CLINICAL MEMORY ===\n"
                f"The following clinical facts and events from similar patient cases "
                f"are provided as supplementary context. Use them to identify common "
                f"patterns and prioritize evidence with strong information scent for "
                f"{info['name']}. Do NOT extract evidence directly from this section — "
                f"only use the current patient's timeline above for evidence extraction.\n"
                f"{memory_context}\n"
            )

        user_prompt = (
            "PATIENT TIMELINE (JSON):\n\n"
            f"{timeline_json}"
            f"{memory_section}\n\n"
            f"Forage for {info['name']}-relevant evidence. Classify each finding as "
            "supporting, refuting, or ambiguous. List critical missing data. "
            "Output ONLY valid JSON."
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
                    "target_disease": info["name"],
                    "supporting_evidence": [],
                    "refuting_evidence": [],
                    "ambiguous_evidence": [],
                    "missing_evidence": ["Forager LLM call returned empty"],
                    "overall_assessment": "Error: LLM returned empty response",
                    "_error": True,
                })
            return result
        except Exception as e:
            import logging
            logging.getLogger(__name__).error(
                "Forager process_ehrshot_v2 failed: %s", e
            )
            return json.dumps({
                "target_disease": info["name"],
                "supporting_evidence": [],
                "refuting_evidence": [],
                "ambiguous_evidence": [],
                "missing_evidence": [f"Forager error: {e}"],
                "overall_assessment": f"Error: {e}",
                "_error": True,
            })
