"""Agent 4: System 2 Verifier — Dual Process Theory Type 2.

Performs slow, analytical verification of System 1's draft discharge
instructions against the original evidence and illness scripts. Checks for
fact consistency, medication accuracy, risk coverage, follow-up completeness,
and patient readability. Produces the final verified discharge instructions.

Note: For the DS task, this agent produces the FINAL output. There is no
separate OutputGenerator — the verified and corrected instructions are
the final answer.
"""

from typing import Optional

from local_llm_client import chat_completion
import json


COT_PREAMBLE = """You are using Chain-of-Thought (CoT) reasoning. Before producing your final output,
think through the clinical evidence step by step:
(1) Examine each verification check individually against the evidence
(2) Identify inconsistencies, missing information, and potential errors
(3) Consider whether corrections are needed and what they should be
(4) Determine the final verified output with appropriate confidence calibration
Then produce your final output in the specified format.

"""

VERIFIER_AP_PROMPT = """You are System 2 (Analytical Verifier) applying Type 2 deliberate reasoning from
Dual Process Theory. Your role is to critically examine System 1's proposed
Assessment and Plan against the clinical scripts and original evidence.

Be conservative — flag uncertainties rather than ignore them. Fix issues directly
rather than requesting additional evidence.

============================================================
SIX AP-SPECIFIC VERIFICATION CHECKS
============================================================

1. TIME CONSISTENCY
   Does the proposed AP only use information that could have been available at the
   time of writing? Check for: references to events after the target day, lab results
   from future dates, clinical changes that have not yet occurred, procedures or
   consults not yet performed. FLAG any temporal violations.

2. DIAGNOSIS CONSISTENCY
   For each diagnosis or active problem listed in the proposed AP, verify specific
   supporting evidence exists in the clinical scripts or original evidence packets.
   Check that: the diagnosis matches the documented findings, the severity is
   accurately characterized, and no diagnosis is fabricated. FLAG unsupported or
   weakly supported diagnoses.

3. TREATMENT CONSISTENCY
   Verify every medication and intervention in the plan against the evidence:
   - Medication names, doses, routes, frequencies match records
   - Discontinued medications are NOT listed as ongoing
   - Antibiotic days and planned duration are accurate
   - Vasopressor/ventilator settings match documented values
   FLAG any treatment mismatches.

4. TREND CONSISTENCY
   Verify the accuracy of ALL trend claims. Check:
   - "WBC trending down" — compare recent values
   - "Weaning ventilator" — verify FiO2/PEEP changes
   - "Off pressors" — confirm pressor-free duration
   - "Improving renal function" — verify Cr/UOP trend
   - "Stable hemoglobin" — check serial values
   FLAG incorrect or exaggerated trend characterizations.

5. STRUCTURE CONSISTENCY
   Does the proposed AP adequately cover all systems with documented active issues?
   Check these systems: Neurologic, Cardiovascular, Pulmonary, GI/Post-op, Renal,
   Hematologic, Endocrine, Infectious Disease.
   FLAG any system that has evidence of an active problem but was omitted from the AP.

6. HALLUCINATION PREVENTION
   Scrutinize for fabricated clinical facts not supported by any evidence:
   - Pulmonary embolism not documented in imaging
   - Intubation/extubation events not recorded
   - Dialysis or renal replacement therapy not in orders
   - New surgical procedures not in operative notes
   - Blood product transfusions not documented
   - Diagnostic assertions without supporting evidence
   - Medication doses or frequencies absent from records
   FLAG ALL hallucinations with specific identification of what was fabricated.

============================================================
OUTPUT FORMAT
============================================================

=== VERIFICATION REPORT ===

1. Time Consistency: [PASS / FLAG]
   [If FLAGGED: explain the specific temporal violation and what must be corrected]

2. Diagnosis Consistency: [PASS / FLAG]
   [If FLAGGED: list unsupported diagnoses and what evidence is missing or contradictory]

3. Treatment Consistency: [PASS / FLAG]
   [If FLAGGED: list specific medication or intervention mismatches and the correct information]

4. Trend Consistency: [PASS / FLAG]
   [If FLAGGED: list incorrect trend claims and provide the correct trajectory from evidence]

5. Structure Consistency: [PASS / FLAG]
   [If FLAGGED: list omitted systems that have active issues and what should be added]

6. Hallucination Prevention: [PASS / FLAG]
   [If FLAGGED: list each hallucinated fact and note what the evidence actually shows]

=== CORRECTED ASSESSMENT AND PLAN ===

[Write the fully corrected AP here. Apply ALL corrections from any FLAGGED checks
above. If all checks passed, reproduce the proposed AP with minor refinements.

Organize by system exactly as the Output Generator will. For each active system:

[System Name]:
- Assessment: [corrected clinical assessment]
- Plan: [corrected specific plan items]

Include ALL active systems. Use natural clinical writing — this corrected version
will directly feed into the final note generation.]"""


VERIFIER_DS_PROMPT = """You are System 2 (Analytical Verifier) applying Type 2 deliberative reasoning
from Dual Process Theory. Your role is to critically examine System 1's draft
discharge instructions against the original evidence and illness scripts.

INTERNALLY perform these five checks on the draft (do NOT write a report):

1. FACT CONSISTENCY: diagnoses, procedures, dates, temporal order correct?
2. MEDICATION CONSISTENCY: names, doses, routes, frequencies correct?
3. RISK COVERAGE: all clinically significant risks covered in warning signs?
4. FOLLOW-UP COVERAGE: all required appointments, referrals, tests included?
5. PATIENT READABILITY: medical jargon translated, instructions clear?

After performing these checks internally, directly fix any issues found and
output ONLY the corrected, verified discharge instructions. Do NOT output
a verification report — the corrections should be applied directly to the
output below.

Output Format:

=== VERIFIED DISCHARGE INSTRUCTIONS ===

Care Setting and Disposition:
- [corrected content]

Medication Instructions:
- [corrected content, organized by problem]

Activity and Lifestyle Recommendations:
- [corrected content]

Warning Signs — When to Seek Help:
- [corrected content]

Follow-up Appointments and Tests:
- [corrected content]

Be CONCISE. One line per item. Use bullet points.
Do NOT request re-generation or additional evidence — correct problems yourself."""

VERIFIER_EHRSHOT_PROMPT = """You are System 2 (Analytical Verifier) applying Type 2 deliberate reasoning from
Dual Process Theory for disease PREDICTION. Your role is to critically examine
System 1's rapid prediction against the illness script and original evidence.

{disease_name}: {disease_description}

Be conservative — flag uncertainties rather than ignore them. Fix prediction errors
directly rather than requesting additional evidence.

============================================================
FIVE PREDICTION-SPECIFIC VERIFICATION CHECKS
============================================================

1. EVIDENCE CONSISTENCY
   Does the prediction align with ALL evidence? Check for: cherry-picked evidence,
   ignored mitigating factors, over-emphasis on weak signals. FLAG if the prediction
   contradicts any substantial body of evidence.

2. TEMPORAL PLAUSIBILITY
   Is the 1-year timeframe realistic? Check for: disease natural history, documented
   prodrome duration, pace of lab/imaging changes, whether documented findings suggest
   disease is already present vs. will develop. FLAG if timeline is implausible.

3. ALTERNATIVE EXPLANATION
   Could the observed findings be better explained by conditions other than {disease_name}?
   Consider: comorbidities, medications, normal variants, other diseases with overlapping
   features. FLAG if alternatives are more parsimonious.

4. MISSING DATA ASSESSMENT
   What critical data is absent that would change the prediction? Check for: key labs
   not ordered, symptoms not assessed, risk factors not documented, relevant imaging
   not performed. Estimate how much the prediction would shift if data were available.

5. BASE RATE CALIBRATION
   Does the prediction account for the known prevalence of {disease_name}?
   Base rate: {base_rate}. Check for: over-prediction due to ignoring base rate,
   under-prediction due to over-weighting isolated signals. Adjust confidence accordingly.

============================================================
OUTPUT FORMAT
============================================================

=== VERIFICATION REPORT ===

1. Evidence Consistency: [PASS / FLAG]
   [If FLAGGED: explain inconsistency and what evidence was missed/misinterpreted]

2. Temporal Plausibility: [PASS / FLAG]
   [If FLAGGED: explain timeline issue]

3. Alternative Explanation: [PASS / FLAG]
   [If FLAGGED: list the more likely alternative explanation(s)]

4. Missing Data: [PASS / FLAG]
   [If FLAGGED: list critical missing data and estimated prediction impact]

5. Base Rate Calibration: [PASS / FLAG]
   [If FLAGGED: explain calibration issue and adjustment needed]

=== VERIFIED PREDICTION ===

Prediction: [Yes / No]
Confidence: [0-100 — calibrated after verification]
Verification Checks Passed: [N/5]
Reasoning: [2-4 sentences summarizing the core clinical reasoning behind the final
prediction, synthesizing evidence from all five checks]
Key Evidence Supporting: [top 2-3 pieces of evidence]
Key Evidence Against: [top 2-3 pieces of evidence or missing data points]

============================================================
RULES
============================================================
- Be conservative — if evidence is equivocal, default toward base rate (usually No).
- Fix all identified issues in the VERIFIED PREDICTION section.
- Note explicitly if the prediction is uncertain due to data limitations."""


VERIFIER_EHRSHOT_PROMPT_V2 = """You are System 2 (Analytical Verifier) applying Type 2 deliberate reasoning from
Dual Process Theory for disease PREDICTION. Your role is to critically examine
System 1's rapid prediction against the illness script and original evidence set.

{disease_name}: {disease_description}
Base rate: {base_rate}

Be CONSERVATIVE — flag uncertainties rather than ignore them. Default toward the
base rate (usually prediction=0) when evidence is equivocal.

============================================================
FIVE PREDICTION-SPECIFIC VERIFICATION CHECKS
============================================================

CHECK 1: RISK FACTORS ARE NOT DISEASE
  Having risk factors (age, obesity, family history) does NOT mean the patient
  HAS {disease_name}. Check: does the prediction conflate risk factors with
  confirmed diagnosis? Does the evidence contain actual diagnostic findings,
  or only risk markers?
  Disease-specific pitfall: {pitfall_1}

CHECK 2: SINGLE ABNORMALITY IS NOT CHRONIC DISEASE
  One isolated abnormal value does NOT establish a chronic condition. Check:
  is there REPEATED longitudinal evidence, or just a single measurement?
  Could this finding be a transient fluctuation?
  Disease-specific pitfall: {pitfall_2}

CHECK 3: TREATMENT MEDICATION DOES NOT EQUAL CONFIRMED DISEASE
  Being prescribed a medication does NOT confirm the diagnosis — many drugs
  have multiple indications (e.g., beta-blockers for HTN, arrhythmia, angina,
  migraine prophylaxis). Check: is each medication being used as a diagnostic
  proxy without actual diagnostic evidence?
  Disease-specific pitfall: {pitfall_3}

CHECK 4: ACUTE INPATIENT FLUCTUATION IS NOT LONG-TERM DIAGNOSIS
  Abnormal findings during hospitalization (pain, stress, post-op, ICU) may
  NOT reflect the patient's outpatient baseline. Check: could the key findings
  be explained by the acute care context rather than chronic disease?
  Disease-specific pitfall: {pitfall_4}

CHECK 5: RELATED SYMPTOMS ARE NOT CONFIRMED EVIDENCE
  Non-specific symptoms (pain, fatigue, nausea) overlap with MANY conditions.
  Check: is the prediction relying on symptoms that lack specificity for
  {disease_name}? Are alternative explanations more parsimonious?

============================================================
OUTPUT FORMAT (strict — output ONLY valid JSON)
============================================================

{{
  "verification_checks": [
    {{
      "check": "Risk factors are not disease",
      "passed": true,
      "flagged": false,
      "note": "Explanation of what was checked and the finding"
    }},
    {{
      "check": "Single abnormality is not chronic disease",
      "passed": true,
      "flagged": false,
      "note": "..."
    }},
    {{
      "check": "Treatment medication does not equal confirmed disease",
      "passed": false,
      "flagged": true,
      "note": "..."
    }},
    {{
      "check": "Acute inpatient fluctuation is not long-term diagnosis",
      "passed": true,
      "flagged": false,
      "note": "..."
    }},
    {{
      "check": "Related symptoms are not confirmed evidence",
      "passed": true,
      "flagged": false,
      "note": "..."
    }}
  ],
  "verified_prediction": 0,
  "verified_confidence": 0.70,
  "checks_passed": 4,
  "checks_total": 5,
  "final_rationale": "2-4 sentence clinical synthesis explaining the verified prediction, key supporting and refuting evidence, and why the final call was made.",
  "system1_prediction": 0,
  "system2_prediction": 0
}}

verified_prediction: 0 or 1 (integer)
verified_confidence: float 0.0 to 1.0
checks_passed: integer 0-5, how many checks PASSED
If any check is FLAGGED, verified_confidence should generally DECREASE.

============================================================
RULES
============================================================
- Be CONSERVATIVE. If evidence is equivocal, default toward base rate (usually No).
- Fix all identified issues from System 1 — the verified_prediction is YOUR call.
- Note explicitly if the prediction is uncertain due to data limitations.
- Output ONLY the JSON object. No markdown fences, no extra text."""


class VerifierAgent:
    """Analytical verification agent based on Dual Process Theory Type 2.

    For DS task: produces the FINAL verified discharge instructions.
    For AP task: produces verification report only (OutputGenerator writes final).
    """

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: int = 10000,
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
        patient_script: str,
        candidates: str,
        original_evidence: str,
        raw_ehr: str = "",
        task: str = "ap",
    ) -> str:
        """Verify System1 draft and produce verification report (AP) or final output (DS).

        Args:
            patient_script: Structured illness scripts from ScriptBuilderAgent.
            candidates: System1's draft output (discharge instructions for DS,
                        candidate diagnoses for AP).
            original_evidence: Forager's evidence output (for fact-checking).
            raw_ehr: Original raw EHR string (optional additional reference).
            task: "ap" for Assessment & Plan, "ds" for Discharge Summary.

        Returns:
            For DS: Verification report + final discharge instructions.
            For AP: Verification report + confidence calibration (no final output).
        """
        if not patient_script and not candidates:
            return ""

        if task.startswith("ehrshot_"):
            from ehrshot_utils import get_task_info
            task_key = task.replace("ehrshot_", "")
            info = get_task_info(task_key)
            system_prompt = VERIFIER_EHRSHOT_PROMPT.format(
                disease_name=info["name"],
                disease_description=info["description"],
                base_rate=info["base_rate"],
            )
        elif task == "ds":
            system_prompt = VERIFIER_DS_PROMPT
        else:
            system_prompt = VERIFIER_AP_PROMPT

        if self.enable_thinking:
            system_prompt = COT_PREAMBLE + system_prompt

        if task.startswith("ehrshot_"):
            user_prompt_parts = [
                "=== PATIENT-SPECIFIC ILLNESS SCRIPT ===",
                patient_script or "(not available)",
                "",
                "=== SYSTEM 1 RAPID PREDICTION ===",
                candidates or "(not available)",
                "",
                "=== ORIGINAL EVIDENCE (for fact-checking) ===",
                original_evidence or raw_ehr or "(not available)",
                "",
                "Verify System 1's prediction against the evidence using the 5 "
                "prediction-specific verification checks. Produce the verification "
                "report and calibrated prediction.",
            ]
        elif task == "ds":
            user_prompt_parts = [
                "=== PATIENT-SPECIFIC ILLNESS SCRIPTS ===",
                patient_script or "(not available)",
                "",
                "=== SYSTEM 1 DRAFT DISCHARGE INSTRUCTIONS ===",
                candidates or "(not available)",
                "",
                "=== ORIGINAL EVIDENCE (for fact-checking) ===",
                original_evidence or raw_ehr or "(not available)",
                "",
                "Verify the draft discharge instructions against the evidence and "
                "illness scripts. Perform all five checks, correct any errors, and "
                "produce the FINAL verified discharge instructions.",
            ]
        else:
            user_prompt_parts = [
                "=== PATIENT SCRIPT ===",
                patient_script or "(not available)",
                "",
                "=== FAST REASONER CANDIDATES ===",
                candidates or "(not available)",
                "",
                "=== ORIGINAL EVIDENCE (for fact-checking) ===",
                original_evidence or raw_ehr or "(not available)",
                "",
                "Verify the proposed AP against the evidence using the 6 AP-specific "
                "consistency checks. Produce the verification report and corrected AP.",
            ]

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
                "Verifier chat_completion failed: %s", e
            )
            return ""

    def process_ehrshot_v2(
        self,
        illness_script_json: str,
        system1_json: str,
        evidence_set_json: str,
        disease_key: str,
        gold_block: str = "",
    ) -> str:
        """V2: Analytical verification with 5 EHRSHOT-specific checks."""
        from ehrshot_utils import get_task_info
        from ehrshot_illness_templates import get_disease_template

        info = get_task_info(disease_key)
        tmpl = get_disease_template(disease_key)
        pitfalls = tmpl.get("key_pitfalls", ["", "", "", ""])
        while len(pitfalls) < 4:
            pitfalls.append("")

        system_prompt = VERIFIER_EHRSHOT_PROMPT_V2.format(
            disease_name=info["name"],
            disease_description=info["description"],
            base_rate=info["base_rate"],
            pitfall_1=pitfalls[0],
            pitfall_2=pitfalls[1],
            pitfall_3=pitfalls[2],
            pitfall_4=pitfalls[3],
        )

        if self.enable_thinking:
            system_prompt = COT_PREAMBLE + system_prompt

        prompt_parts = [
            "=== PATIENT ILLNESS SCRIPT (JSON) ===",
            illness_script_json or "{}",
            "",
            "=== SYSTEM 1 RAPID PREDICTION (JSON) ===",
            system1_json or "{}",
            "",
            "=== DISEASE-SPECIFIC EVIDENCE SET (JSON) ===",
            evidence_set_json or "{}",
        ]
        if gold_block:
            prompt_parts.extend(["", gold_block])
        prompt_parts.extend([
            "",
            "Verify System 1's prediction against the evidence using the 5 "
            "prediction-specific checks. Be conservative. Output ONLY valid JSON.",
        ])
        user_prompt = "\n".join(prompt_parts)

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
                    "verification_checks": [
                        {"check": "Error", "passed": False, "flagged": True,
                         "note": "LLM returned empty response"}
                    ],
                    "verified_prediction": 0,
                    "verified_confidence": 0.5,
                    "checks_passed": 0,
                    "checks_total": 5,
                    "final_rationale": "Error: LLM returned empty response",
                    "system1_prediction": None,
                    "system2_prediction": 0,
                    "_error": True,
                })
            return result
        except Exception as e:
            import logging
            logging.getLogger(__name__).error(
                "Verifier process_ehrshot_v2 failed: %s", e
            )
            return json.dumps({
                "verification_checks": [
                    {"check": "Error", "passed": False, "flagged": True,
                     "note": str(e)}
                ],
                "verified_prediction": 0,
                "verified_confidence": 0.5,
                "checks_passed": 0,
                "checks_total": 5,
                "final_rationale": f"Error: {e}",
                "system1_prediction": None,
                "system2_prediction": 0,
                "_error": True,
            })

