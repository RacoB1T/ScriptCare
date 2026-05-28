"""Agent 3: System 1 (Fast Reasoner) — Dual Process Theory Type 1.

For AP: performs rapid pattern matching to generate candidate diagnoses,
active problems, and treatment hypotheses from the structured patient script.

For DS: generates a draft of personalized discharge instructions from the
patient-specific illness scripts. This is the "quick generation" phase —
System 2 (Verifier) will check and correct the draft against the evidence.
"""

from typing import Optional

from local_llm_client import chat_completion
import json


COT_PREAMBLE = """You are using Chain-of-Thought (CoT) reasoning. Before producing your final output,
think through the clinical evidence step by step:
(1) Identify the key clinical patterns and their supporting evidence
(2) Analyze how patterns relate to each other and what diagnoses they suggest
(3) Consider alternative explanations and differential diagnoses
(4) Determine the most likely clinical picture and confidence level
Then produce your final output in the specified format.

"""

FAST_REASONER_AP_PROMPT = """You are System 1 (Fast Pattern Matcher) applying Type 1 intuitive reasoning from
Dual Process Theory. Your role is rapid clinical pattern matching based on the
system-organized clinical scripts. Trust your pattern recognition — this is the
"quick assessment" phase. A separate System 2 Verifier will analytically check
your work against the original evidence.

============================================================
OUTPUT FORMAT
============================================================

=== SYSTEM 1 CLINICAL PATTERN MATCHING ===

Dominant Clinical Pattern:
[One sentence capturing the overall clinical picture. What is the dominant
pathophysiological process driving this patient's current status? Examples:
"Post-operative hospital-acquired pneumonia with improving respiratory failure
in a COPD patient s/p hiatal hernia repair" or "Resolving septic shock from
a urinary source with improving renal function and vasopressor weaning."]

Likely AP Focus:
[What should today's Assessment and Plan center on? 1-2 sentences on the key
clinical decisions and management priorities for today.]

Recognized Patterns (2-4):
[List each recognized clinical pattern with specific supporting evidence
from the scripts. Include: pattern name, which scripts support it, and
the key evidence that matches this pattern.]

Differential Considerations:
[2-3 alternative patterns considered but judged less likely. Brief reasoning
for why each is less probable given the evidence. This protects against
anchoring bias and premature closure.]

=== PROPOSED ASSESSMENT AND PLAN ===

[Write a candidate Assessment and Plan organized by system. This is a DRAFT
for the Verifier to check — it does not need to be perfect. Include ONLY
systems with active issues from the scripts.]

Assessment:
[2-3 sentence overall assessment summarizing the patient, key problems,
clinical trajectory, and any cross-cutting concerns (e.g., anticoagulation
in a bleeding-risk patient, polypharmacy in renal failure).]

Plan by System:

[System Name]:
- [specific plan items: interventions, medication changes, monitoring, consults]
- [include monitoring frequency, dose adjustments, follow-up specifics]

[System Name]:
- [specific plan items]

...

[Include ALL active systems from the scripts. Use the system names exactly
as they appear: Neurologic, Cardiovascular, Pulmonary, ID, GI/Post-op,
Renal, Hematologic, Endocrine.]

============================================================
RULES
============================================================
- This is RAPID pattern recognition — do not over-analyze.
- The Verifier will correct factual errors and fill gaps.
- Be concise and clinically precise. Use abbreviated clinician-to-clinician style.
- Ground all claims in script content — note if scripts lack support for a claim.
- The assessment should synthesize across systems, not just list them."""


FAST_REASONER_DS_PROMPT = """You are System 1 (Fast Generator) applying Type 1 intuitive reasoning from
Dual Process Theory. Based on the patient-specific illness scripts below,
rapidly generate a DRAFT of personalized discharge instructions.

This is the "quick generation" phase. Trust the illness scripts — they have
already been structured by the Script Builder. Your job is to transform the
clinical reasoning artifacts into patient-facing discharge instructions.
Do NOT over-verify or second-guess — a separate System 2 Verifier will
check your work against the original evidence.

Be DENSE and CONCISE. Use bullet points, not paragraphs. One line per item.

Output Format:

=== DRAFT DISCHARGE INSTRUCTIONS ===

Care Setting and Disposition:
- [1 line: where, what level of care, key equipment]

Medication Instructions:
- [Drug name, dose, route, frequency — ONE line per medication]
- [Include monitoring requirements inline, not in a separate sentence]

Activity and Lifestyle Recommendations:
- [One line per recommendation. Be specific.]

Warning Signs — When to Seek Help:
- [One line per warning sign. Be specific about thresholds.]

Follow-up Appointments and Tests:
- [One line per appointment/test. Include timeframe.]

Generate a complete draft using the scripts. The Verifier will correct errors."""

FAST_REASONER_EHRSHOT_PROMPT = """You are System 1 (Fast Pattern Matcher) applying Type 1 intuitive reasoning from
Dual Process Theory for disease PREDICTION. Based on the structured illness script
below, rapidly recognize clinical patterns and generate a prediction for whether
the patient will develop {disease_name} within 1 year from the prediction time.

Trust your pattern recognition — this is the "quick assessment" phase. A separate
System 2 Verifier will analytically check your work against the evidence.

{disease_name}: {disease_description}

============================================================
OUTPUT FORMAT
============================================================

=== SYSTEM 1 PATTERN MATCHING ===

Dominant Clinical Pattern:
[One sentence capturing the overall clinical picture relevant to {disease_name} risk.
What is the dominant risk-vs-protection pattern?]

Pattern-Disease Match:
[high / moderate / low — how well does the clinical pattern match the known
presentation and prodrome of {disease_name}?]

Recognized Patterns (2-4):
[List each recognized clinical pattern with specific supporting evidence from
the illness script. Include: pattern name, which script dimensions support it,
and key findings that match this pattern.]

Differential Considerations:
[2-3 alternative explanations for the observed clinical picture. These are
conditions that could mimic or mask {disease_name} development. Brief reasoning
for why each is more or less likely.]

=== RAPID PREDICTION ===

Prediction: [Yes / No]
Confidence: [0-100]
Key Drivers (top 3):
1. [Most important factor supporting the prediction]
2. [Second most important factor]
3. [Third most important factor]

============================================================
RULES
============================================================
- This is RAPID pattern recognition — do not over-analyze.
- The Verifier will check factual accuracy and calibrate the final prediction.
- Ground all claims in the illness script content.
- Be concise and clinically precise."""


FAST_REASONER_EHRSHOT_PROMPT_V2 = """You are System 1 (Fast Pattern Matcher) applying Type 1 intuitive reasoning from
Dual Process Theory for disease PREDICTION. Based on the structured illness script
below, rapidly recognize clinical patterns and generate a prediction for whether
the patient will develop {disease_name} within 1 year.

Trust your pattern recognition — this is the "quick assessment" phase. A separate
System 2 Verifier will analytically check your work.

{disease_name}: {disease_description}

============================================================
OUTPUT FORMAT (strict — output ONLY valid JSON)
============================================================

{{
  "prediction": 0,
  "confidence": 0.45,
  "dominant_pattern": "One sentence capturing the overall clinical picture",
  "key_cues": [
    "Key pattern cue 1 that drives this prediction",
    "Key pattern cue 2",
    "Key pattern cue 3"
  ],
  "alternative_considerations": [
    "Alternative explanation 1 — why this might NOT be {disease_name}",
    "Alternative explanation 2"
  ],
  "reasoning_style": "pattern_matching"
}}

prediction: 0 (No) or 1 (Yes)
confidence: float from 0.0 to 1.0
reasoning_style: "pattern_matching" or "intuitive_leap" or "cautious_default"

============================================================
RULES
============================================================
- This is RAPID pattern recognition — do not over-analyze. Trust your intuition.
- The Verifier will check factual accuracy and calibrate the final prediction.
- Be honest about CONFIDENCE. If pattern is unclear, use confidence < 0.6.
- If the illness script has script_match_score="low" and preliminary_label=0,
  your prediction should generally agree unless you see a strong pattern override.
- Output ONLY the JSON object. No markdown fences, no extra text."""


class FastReasonerAgent:
    """Rapid pattern-matching agent based on Dual Process Theory Type 1."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: int = 6000,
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

    def process(self, patient_script: str, task: str = "ap") -> str:
        """Generate rapid candidate clinical impressions from a patient script.

        Args:
            patient_script: Structured illness script from ScriptBuilderAgent.
            task: "ap" for Assessment & Plan, "ds" for Discharge Summary,
                  "ehrshot_{disease}" for EHRSHOT prediction tasks.

        Returns:
            Candidate diagnoses, problems, storyline, and treatment hypotheses.
        """
        if not patient_script or not patient_script.strip():
            return ""

        if task.startswith("ehrshot_"):
            from ehrshot_utils import get_task_info
            task_key = task.replace("ehrshot_", "")
            info = get_task_info(task_key)
            system_prompt = FAST_REASONER_EHRSHOT_PROMPT.format(
                disease_name=info["name"],
                disease_description=info["description"],
            )
        elif task == "ds":
            system_prompt = FAST_REASONER_DS_PROMPT
        else:
            system_prompt = FAST_REASONER_AP_PROMPT

        if self.enable_thinking:
            system_prompt = COT_PREAMBLE + system_prompt

        user_prompt = (
            "Patient Script:\n\n"
            f"{patient_script}\n\n"
            "Apply fast clinical pattern matching and generate a prediction "
            "based on this illness script."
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
                "FastReasoner chat_completion failed: %s", e
            )
            return ""

    def process_ehrshot_v2(self, illness_script_json: str, disease_key: str) -> str:
        """V2: Fast pattern matching from IllnessScript JSON.

        Args:
            illness_script_json: JSON string of IllnessScript.
            disease_key: Disease key.

        Returns:
            JSON string of System1Output.
        """
        from ehrshot_utils import get_task_info

        info = get_task_info(disease_key)
        system_prompt = FAST_REASONER_EHRSHOT_PROMPT_V2.format(
            disease_name=info["name"],
            disease_description=info["description"],
        )

        if self.enable_thinking:
            system_prompt = COT_PREAMBLE + system_prompt

        user_prompt = (
            "PATIENT ILLNESS SCRIPT (JSON):\n\n"
            f"{illness_script_json}\n\n"
            "Apply fast clinical pattern matching. Recognize patterns, generate "
            "a rapid prediction with key cues. Output ONLY valid JSON."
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
                    "prediction": 0,
                    "confidence": 0.5,
                    "dominant_pattern": "Error: LLM returned empty response",
                    "key_cues": [],
                    "alternative_considerations": [],
                    "reasoning_style": "cautious_default",
                    "_error": True,
                })
            return result
        except Exception as e:
            import logging
            logging.getLogger(__name__).error(
                "FastReasoner process_ehrshot_v2 failed: %s", e
            )
            return json.dumps({
                "prediction": 0,
                "confidence": 0.5,
                "dominant_pattern": f"Error: {e}",
                "key_cues": [],
                "alternative_considerations": [],
                "reasoning_style": "cautious_default",
                "_error": True,
            })
