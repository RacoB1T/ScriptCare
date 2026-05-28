#!/usr/bin/env python3
"""JSON schema definitions and validation for EHRSHOT inter-agent data structures.

Defines the expected structure of every JSON object passed between agents.
Each schema is accompanied by a validate_*() function that checks required keys,
types, and enum constraints at runtime.

Usage:
    from ehrshot_schemas import validate_patient_timeline, validate_evidence_set

    ok, err = validate_evidence_set(some_dict)
    if not ok:
        print(f"Schema violation: {err}")
"""

from typing import Any, Dict, List, Tuple, Optional
import json


# --- JSON extraction helper ---

def extract_json(text: str) -> Optional[str]:
    """Robustly extract a JSON object string from LLM output.

    Handles markdown fences (```json ... ```), leading/trailing text,
    and code blocks.
    """
    if not text:
        return None
    t = text.strip()

    # Try to extract from ```json ... ``` fence
    if "```json" in t:
        start = t.index("```json") + 7
        end = t.find("```", start)
        if end != -1:
            t = t[start:end].strip()
    elif t.startswith("```"):
        lines = t.split("\n")
        if len(lines) > 2:
            t = "\n".join(lines[1:-1]).strip()

    # Find the outermost { ... }
    first_brace = t.find("{")
    last_brace = t.rfind("}")
    if first_brace == -1 or last_brace == -1 or last_brace <= first_brace:
        return None
    return t[first_brace:last_brace + 1]


def parse_json_safe(text: str) -> Tuple[Optional[dict], Optional[str]]:
    """Parse JSON safely, returning (dict_or_None, error_or_None)."""
    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        extracted = extract_json(text)
        if extracted:
            try:
                return json.loads(extracted), None
            except json.JSONDecodeError as e:
                return None, str(e)
        return None, "Could not extract JSON from text"


# --- Validation helpers ---

def _check_keys(d: dict, required: List[str], label: str) -> Optional[str]:
    """Check all required keys are present. Returns error message or None."""
    missing = [k for k in required if k not in d]
    if missing:
        return f"{label}: missing required keys {missing}"
    return None


def _check_type(value: Any, expected: type, label: str) -> Optional[str]:
    """Check value is of expected type. Returns error message or None."""
    if not isinstance(value, expected):
        return f"{label}: expected {expected.__name__}, got {type(value).__name__}"
    return None


def _check_enum(value: Any, allowed: List[Any], label: str) -> Optional[str]:
    """Check value is in allowed set. Returns error message or None."""
    if value not in allowed:
        return f"{label}: expected one of {allowed}, got {value!r}"
    return None


# --- Schema definitions and validators ---

# ---- PatientTimeline ----

PATIENT_TIMELINE_REQUIRED = [
    "patient_id", "prediction_time", "demographics",
    "event_summary", "chronological_events", "grouped_events",
]

GROUPED_EVENTS_KEYS = [
    "labs", "medications", "diagnoses", "procedures",
    "vitals", "visits", "demographics",
]


def validate_patient_timeline(d: dict) -> Tuple[bool, str]:
    """Validate a PatientTimeline dict."""
    err = _check_keys(d, PATIENT_TIMELINE_REQUIRED, "PatientTimeline")
    if err:
        return False, err

    # demographics
    dem = d["demographics"]
    if not isinstance(dem, dict):
        return False, "PatientTimeline.demographics: expected dict"
    for key in ["gender", "race", "ethnicity"]:
        if key in dem and not isinstance(dem[key], str):
            return False, f"PatientTimeline.demographics.{key}: expected str"

    # event_summary
    es = d["event_summary"]
    if not isinstance(es, dict):
        return False, "PatientTimeline.event_summary: expected dict"
    for key in ["total_events", "timeline_years"]:
        if key in es and not isinstance(es[key], (int, float)):
            return False, f"PatientTimeline.event_summary.{key}: expected numeric"

    # chronological_events
    ce = d["chronological_events"]
    if not isinstance(ce, list):
        return False, "PatientTimeline.chronological_events: expected list"

    # grouped_events
    ge = d["grouped_events"]
    if not isinstance(ge, dict):
        return False, "PatientTimeline.grouped_events: expected dict"
    for key in GROUPED_EVENTS_KEYS:
        if key in ge and not isinstance(ge[key], list):
            return False, f"PatientTimeline.grouped_events.{key}: expected list"

    return True, ""


# ---- EvidenceSet ----

EVIDENCE_SET_REQUIRED = [
    "target_disease", "supporting_evidence", "refuting_evidence",
    "ambiguous_evidence", "missing_evidence",
]

EVIDENCE_ITEM_KEYS = ["evidence", "source_event", "information_scent", "rationale"]
SCENT_VALUES = ["high", "medium", "low"]


def validate_evidence_set(d: dict) -> Tuple[bool, str]:
    """Validate an EvidenceSet dict."""
    err = _check_keys(d, EVIDENCE_SET_REQUIRED, "EvidenceSet")
    if err:
        return False, err

    for list_key in ["supporting_evidence", "refuting_evidence", "ambiguous_evidence"]:
        items = d.get(list_key, [])
        if not isinstance(items, list):
            return False, f"EvidenceSet.{list_key}: expected list"
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                return False, f"EvidenceSet.{list_key}[{i}]: expected dict"
            for ek in ["evidence", "information_scent"]:
                if ek not in item:
                    return False, f"EvidenceSet.{list_key}[{i}]: missing '{ek}'"
            scent = item.get("information_scent")
            if scent is not None and scent not in SCENT_VALUES:
                return False, f"EvidenceSet.{list_key}[{i}].information_scent: expected high/medium/low, got {scent!r}"

    missing = d.get("missing_evidence", [])
    if not isinstance(missing, list):
        return False, "EvidenceSet.missing_evidence: expected list"

    return True, ""


# ---- IllnessScript ----

ILLNESS_SCRIPT_REQUIRED = [
    "disease", "predisposing_conditions", "clinical_manifestations",
    "diagnostic_evidence", "treatment_evidence", "temporal_pattern",
    "script_match_score", "preliminary_label",
]

MATCH_SCORES = ["high", "moderate", "low_to_moderate", "low"]
MANIFESTATION_STATUSES = ["present", "absent", "uncertain", "absent_or_not_found"]
MANIFESTATION_STRENGTHS = ["classic", "strong", "moderate", "weak", "weak_to_moderate",
                           "uncertain", "none"]


def validate_illness_script(d: dict) -> Tuple[bool, str]:
    """Validate an IllnessScript dict."""
    err = _check_keys(d, ILLNESS_SCRIPT_REQUIRED, "IllnessScript")
    if err:
        return False, err

    score = d.get("script_match_score")
    if score is not None and score not in MATCH_SCORES:
        return False, f"IllnessScript.script_match_score: expected one of {MATCH_SCORES}, got {score!r}"

    label = d.get("preliminary_label")
    if label is not None and label not in (0, 1):
        return False, f"IllnessScript.preliminary_label: expected 0 or 1, got {label!r}"

    for list_key in ["predisposing_conditions", "clinical_manifestations",
                     "diagnostic_evidence", "treatment_evidence"]:
        items = d.get(list_key, [])
        if not isinstance(items, list):
            return False, f"IllnessScript.{list_key}: expected list"

    tp = d.get("temporal_pattern")
    if tp is not None and not isinstance(tp, dict):
        return False, "IllnessScript.temporal_pattern: expected dict"

    return True, ""


# ---- System1Output ----

SYSTEM1_REQUIRED = ["prediction", "confidence"]


def validate_system1_output(d: dict) -> Tuple[bool, str]:
    """Validate a System1Output dict."""
    err = _check_keys(d, SYSTEM1_REQUIRED, "System1Output")
    if err:
        return False, err

    pred = d.get("prediction")
    if pred is not None and pred not in (0, 1):
        return False, f"System1Output.prediction: expected 0 or 1, got {pred!r}"

    conf = d.get("confidence")
    if conf is not None:
        if not isinstance(conf, (int, float)):
            return False, f"System1Output.confidence: expected float, got {type(conf).__name__}"
        if not (0.0 <= float(conf) <= 1.0):
            return False, f"System1Output.confidence: expected 0-1, got {conf}"

    return True, ""


# ---- VerificationOutput ----

VERIFICATION_REQUIRED = ["verification_checks", "verified_prediction",
                          "verified_confidence", "final_rationale"]

VERIFICATION_CHECK_KEYS = ["check", "result", "note"]


def validate_verification_output(d: dict) -> Tuple[bool, str]:
    """Validate a VerificationOutput dict."""
    err = _check_keys(d, VERIFICATION_REQUIRED, "VerificationOutput")
    if err:
        return False, err

    checks = d.get("verification_checks", [])
    if not isinstance(checks, list):
        return False, "VerificationOutput.verification_checks: expected list"
    for i, check in enumerate(checks):
        if not isinstance(check, dict):
            return False, f"VerificationOutput.verification_checks[{i}]: expected dict"
        if "check" not in check:
            return False, f"VerificationOutput.verification_checks[{i}]: missing 'check'"

    pred = d.get("verified_prediction")
    if pred is not None and pred not in (0, 1):
        return False, f"VerificationOutput.verified_prediction: expected 0 or 1, got {pred!r}"

    conf = d.get("verified_confidence")
    if conf is not None:
        if not isinstance(conf, (int, float)):
            return False, f"VerificationOutput.verified_confidence: expected float, got {type(conf).__name__}"
        if not (0.0 <= float(conf) <= 1.0):
            return False, f"VerificationOutput.verified_confidence: expected 0-1, got {conf}"

    return True, ""


# ---- FinalOutput ----

FINAL_REQUIRED = ["prediction", "confidence"]


def validate_final_output(d: dict) -> Tuple[bool, str]:
    """Validate a FinalOutput dict."""
    err = _check_keys(d, FINAL_REQUIRED, "FinalOutput")
    if err:
        return False, err

    pred = d.get("prediction")
    if pred is not None and pred not in (0, 1):
        return False, f"FinalOutput.prediction: expected 0 or 1, got {pred!r}"

    conf = d.get("confidence")
    if conf is not None:
        if not isinstance(conf, (int, float)):
            return False, f"FinalOutput.confidence: expected float, got {type(conf).__name__}"
        if not (0.0 <= float(conf) <= 1.0):
            return False, f"FinalOutput.confidence: expected 0-1, got {conf}"

    return True, ""


# --- Registry of validators per layer ---

LAYER_VALIDATORS = {
    "patient_timeline":     validate_patient_timeline,
    "evidence_set":         validate_evidence_set,
    "illness_script":       validate_illness_script,
    "system1_output":       validate_system1_output,
    "verification_output":  validate_verification_output,
    "final_output":         validate_final_output,
}
