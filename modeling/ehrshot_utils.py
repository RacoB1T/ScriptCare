#!/usr/bin/env python3
"""EHRSHOT prediction task utilities: data loading, patient summary building, task config."""

import os
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

# --- Task definitions ---

TASK_CONFIG = {
    "acute_mi": {
        "name": "Acute Myocardial Infarction",
        "description": "acute myocardial infarction (heart attack) — myocardial ischemia with elevated troponin and/or characteristic ECG changes",
        "key_risk_factors": ["hypertension", "hyperlipidemia", "diabetes", "smoking", "age > 45 (male) / > 55 (female)", "family history of premature CAD"],
        "key_symptoms": ["acute chest pain", "dyspnea", "diaphoresis", "nausea", "radiation to arm/jaw"],
        "key_labs": ["troponin I/T", "CK-MB", "ECG (ST elevation/depression, T inversion, new LBBB)"],
        "key_medications": ["statins", "antiplatelets", "beta-blockers", "nitrates"],
        "base_rate": "~0.5-1% per year in general population, higher with risk factors",
    },
    "celiac": {
        "name": "Celiac Disease",
        "description": "celiac disease — autoimmune enteropathy triggered by dietary gluten, characterized by villous atrophy and positive serology (tTG-IgA, EMA)",
        "key_risk_factors": ["female gender", "family history", "HLA-DQ2/DQ8", "other autoimmune diseases (T1DM, thyroiditis, SLE)"],
        "key_symptoms": ["chronic diarrhea", "abdominal pain", "bloating", "weight loss", "iron deficiency anemia", "fatigue", "dermatitis herpetiformis"],
        "key_labs": ["tissue transglutaminase IgA (tTG-IgA)", "endomysial antibody (EMA)", "total IgA", "small bowel biopsy", "iron studies", "vitamin D, B12"],
        "key_medications": ["gluten-free diet (treatment, not medication per se)", "iron supplements", "vitamin supplements"],
        "base_rate": "~1% in general population, 5-10% in first-degree relatives",
    },
    "hyperlipidemia": {
        "name": "Hyperlipidemia",
        "description": "hyperlipidemia — elevated serum lipids (LDL-C, total cholesterol, triglycerides) requiring lipid-lowering therapy",
        "key_risk_factors": ["obesity", "sedentary lifestyle", "diet high in saturated fats", "family history", "diabetes", "hypothyroidism"],
        "key_symptoms": ["usually asymptomatic", "xanthomas (rare)", "arcus cornealis", "incidental finding on routine labs"],
        "key_labs": ["LDL-C", "HDL-C", "total cholesterol", "triglycerides", "apoB", "Lp(a)"],
        "key_medications": ["statins", "ezetimibe", "PCSK9 inhibitors", "fibrates", "omega-3 fatty acids"],
        "base_rate": "~10-15% of adults have elevated LDL-C requiring treatment",
    },
    "hypertension": {
        "name": "Hypertension",
        "description": "hypertension — persistently elevated blood pressure (≥130/80 mmHg) requiring antihypertensive therapy",
        "key_risk_factors": ["age", "obesity", "high sodium diet", "physical inactivity", "family history", "chronic kidney disease", "sleep apnea"],
        "key_symptoms": ["usually asymptomatic", "headache (severe)", "dizziness", "vision changes (in hypertensive crisis)"],
        "key_labs": ["serial BP readings", "basic metabolic panel", "renal function (creatinine, eGFR)", "urinalysis", "lipid panel", "ECG"],
        "key_medications": ["ACE inhibitors/ARBs", "calcium channel blockers", "thiazide diuretics", "beta-blockers"],
        "base_rate": "~30-45% of adults, increasing with age",
    },
    "pancreatic_cancer": {
        "name": "Pancreatic Cancer",
        "description": "pancreatic cancer — malignant neoplasm of the pancreas, typically pancreatic ductal adenocarcinoma, often presenting late with poor prognosis",
        "key_risk_factors": ["age > 60", "smoking", "chronic pancreatitis", "family history", "BRCA2 mutation", "obesity", "diabetes mellitus (new-onset)"],
        "key_symptoms": ["abdominal pain (epigastric, radiating to back)", "unintentional weight loss", "jaundice (painless)", "new-onset diabetes", "anorexia", "nausea", "fatigue", "pale stools/dark urine (biliary obstruction)"],
        "key_labs": ["CA19-9", "bilirubin (direct/indirect)", "alkaline phosphatase", "amylase/lipase", "CT abdomen with contrast", "MRCP/EUS", "fasting glucose/HbA1c"],
        "key_medications": ["pancreatic enzyme replacement", "chemotherapy agents", "pain management (opioids)"],
        "base_rate": "~0.01-0.02% per year in general population, higher in high-risk groups",
    },
    "lupus": {
        "name": "Systemic Lupus Erythematosus",
        "description": "systemic lupus erythematosus (SLE) — multisystem autoimmune disease with ANA positivity and diverse organ involvement",
        "key_risk_factors": ["female gender (9:1)", "childbearing age", "African/Asian/Hispanic ethnicity", "family history", "UV exposure"],
        "key_symptoms": ["malar rash", "discoid rash", "photosensitivity", "oral ulcers", "arthritis", "pleuritis/pericarditis", "renal involvement", "neurologic symptoms", "fatigue", "fever"],
        "key_labs": ["ANA", "anti-dsDNA", "anti-Smith", "complement C3/C4", "ESR/CRP", "CBC (anemia, leukopenia, thrombocytopenia)", "urinalysis (proteinuria)", "renal biopsy"],
        "key_medications": ["hydroxychloroquine", "corticosteroids", "mycophenolate mofetil", "cyclophosphamide", "belimumab", "NSAIDs"],
        "base_rate": "~0.05% in general population, up to 0.2% in African American women",
    },
}


def get_task_info(task_key: str) -> dict:
    """Return task config for a given disease key."""
    if task_key not in TASK_CONFIG:
        raise KeyError(f"Unknown task: {task_key}. Available: {list(TASK_CONFIG.keys())}")
    return TASK_CONFIG[task_key]


# --- EHR Patient Summary Builder ---

class EHRShotPatientSummaryBuilder:
    """Builds text-based patient summaries from raw EHRSHOT events, filtered to before prediction_time."""

    GENDER_MAP = {"Gender/M": "male", "Gender/F": "female"}
    ETHNICITY_MAP = {"Ethnicity/Hispanic": "hispanic", "Ethnicity/Not Hispanic": "not_hispanic"}
    RACE_MAP = {
        "Race/1": "american_indian", "Race/2": "asian", "Race/3": "black",
        "Race/4": "pacific_islander", "Race/5": "white",
    }

    def __init__(self, input_dir: str, patient_ids: List[int], chunk_size: int = 250000, max_events: int = -1):
        self.input_dir = input_dir
        self.patient_ids = sorted({int(x) for x in patient_ids})
        self.max_events = max_events
        self.summary_cache: Dict[Tuple[int, str], str] = {}
        self.patient_events = self._load_patient_events()

    @staticmethod
    def _is_missing(value) -> bool:
        if pd.isna(value):
            return True
        s = str(value).strip()
        return s == "" or s.lower() == "nan"

    @classmethod
    def _first_mapped_code(cls, codes: List[str], mapping: Dict[str, str], default: str = "unknown") -> str:
        for code in codes:
            if code in mapping:
                return mapping[code]
        return default

    def _load_patient_events(self) -> Dict[int, pd.DataFrame]:
        patient_events: Dict[int, pd.DataFrame] = {}
        empty_df = pd.DataFrame(columns=["start", "code", "value", "unit"])
        n_total = 0

        for pid in self.patient_ids:
            path = os.path.join(self.input_dir, f"{pid}.csv")
            if not os.path.exists(path):
                patient_events[pid] = empty_df.copy()
                continue
            df = pd.read_csv(path)
            df["start"] = pd.to_datetime(df["start"], errors="coerce")
            df = df.dropna(subset=["start", "code"])
            df = df.sort_values("start").reset_index(drop=True)
            # Dedup
            df["_v"] = df["value"].fillna("").astype(str).str.strip().replace("nan", "")
            df["_u"] = df["unit"].fillna("").astype(str).str.strip().replace("nan", "")
            df = df.loc[~df.duplicated(subset=["start", "code", "_v", "_u"], keep="first")].drop(columns=["_v", "_u"]).reset_index(drop=True)
            patient_events[pid] = df
            n_total += len(df)

        print(f"  Loaded {n_total} total events for {len(self.patient_ids)} patients")
        return patient_events

    def _format_event_line(self, row: pd.Series) -> str:
        event_time = row["start"].strftime("%Y-%m-%d %H:%M:%S")
        code = str(row["code"])
        value = row.get("value")
        unit = row.get("unit")
        if self._is_missing(value):
            return f"{event_time} | {code}"
        if self._is_missing(unit):
            return f"{event_time} | {code} | value={value}"
        return f"{event_time} | {code} | value={value} {unit}"

    def build_summary(self, patient_id: int, prediction_time: str) -> str:
        cache_key = (int(patient_id), prediction_time)
        if cache_key in self.summary_cache:
            return self.summary_cache[cache_key]

        pid = int(patient_id)
        if pid not in self.patient_events or self.patient_events[pid].empty:
            empty = "No EHR events available for this patient."
            self.summary_cache[cache_key] = empty
            return empty

        prediction_dt = pd.to_datetime(prediction_time, errors="coerce")
        if pd.isna(prediction_dt):
            empty = "Prediction time is invalid."
            self.summary_cache[cache_key] = empty
            return empty

        all_events = self.patient_events[pid]
        historical = all_events[all_events["start"] < prediction_dt].copy()

        if historical.empty:
            summary = "Demographics: gender=unknown, race=unknown, ethnicity=unknown\nTimeline: 0.00 years\nTotal events: 0\nEvents:\n- none"
            self.summary_cache[cache_key] = summary
            return summary

        code_list = historical["code"].astype(str).tolist()
        gender = self._first_mapped_code(code_list, self.GENDER_MAP)
        race = self._first_mapped_code(code_list, self.RACE_MAP)
        ethnicity = self._first_mapped_code(code_list, self.ETHNICITY_MAP)

        first_event_time = historical.iloc[0]["start"]
        timeline_years = max((prediction_dt - first_event_time).total_seconds(), 0.0) / (365.25 * 24 * 3600)

        if self.max_events > 0:
            events_for_prompt = historical.iloc[-self.max_events:]
        else:
            events_for_prompt = historical

        event_lines = [self._format_event_line(row) for _, row in events_for_prompt.iterrows()]
        event_block = "\n".join([f"- {line}" for line in event_lines]) if event_lines else "- none"

        summary = (
            f"Demographics: gender={gender}, race={race}, ethnicity={ethnicity}\n"
            f"Timeline length before prediction_time (years): {timeline_years:.2f}\n"
            f"Total events before prediction_time: {len(historical)}\n"
            f"Events (chronological):\n{event_block}"
        )
        self.summary_cache[cache_key] = summary
        return summary


# --- Gold label loading ---

def load_gold_labels(gold_dir: str, task_key: str) -> pd.DataFrame:
    """Load gold labels for a specific task."""
    path = os.path.join(gold_dir, f"{task_key}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Gold file not found: {path}")
    df = pd.read_csv(path)
    df["prediction_time"] = df["prediction_time"].astype(str)
    return df


def get_label_for_patient(df: pd.DataFrame, patient_id: int, prediction_time: str) -> Optional[int]:
    """Get the ground truth label for a specific patient at a specific prediction_time."""
    rows = df[(df["patient_id"] == patient_id) & (df["prediction_time"] == prediction_time)]
    if len(rows) == 0:
        return None
    return int(rows.iloc[0]["value"])


def parse_prediction_from_json(output: dict) -> Optional[int]:
    """Extract binary prediction from output JSON dict. Returns 0, 1, or None."""
    pred = output.get("prediction")
    if pred is None:
        # Try text-based extraction
        text = str(output)
        if "yes" in text.lower():
            return 1
        if "no" in text.lower():
            return 0
        return None
    if isinstance(pred, bool):
        return 1 if pred else 0
    if isinstance(pred, (int, float)):
        return int(pred)
    s = str(pred).strip().lower()
    if s in ("yes", "true", "1"):
        return 1
    if s in ("no", "false", "0"):
        return 0
    return None


def ensure_prediction_record(pred_record: dict, fallback_prediction: Optional[int] = None) -> dict:
    """Ensure a prediction record has required fields with defaults.

    Args:
        pred_record: Raw prediction record from pipeline output or JSON parse.
        fallback_prediction: Prediction value to use if not found in record.

    Returns:
        Dict with at least: prediction (int or None), confidence (float), reasoning (str).
    """
    out = {
        "prediction": pred_record.get("prediction", fallback_prediction),
        "confidence": pred_record.get("confidence", 0.5),
        "reasoning": pred_record.get("internal_rationale",
                     pred_record.get("final_rationale",
                     pred_record.get("reasoning", ""))),
    }
    # Normalize prediction
    pred = out["prediction"]
    if isinstance(pred, bool):
        out["prediction"] = 1 if pred else 0
    elif isinstance(pred, (int, float)):
        out["prediction"] = int(pred) if pred is not None else fallback_prediction
    elif isinstance(pred, str):
        s = pred.strip().lower()
        if s in ("yes", "true", "1"):
            out["prediction"] = 1
        elif s in ("no", "false", "0"):
            out["prediction"] = 0
        else:
            out["prediction"] = fallback_prediction

    # Normalize confidence
    conf = out["confidence"]
    if conf is not None:
        try:
            conf_f = float(conf)
            if conf_f > 1.0:
                out["confidence"] = conf_f / 100.0
            else:
                out["confidence"] = conf_f
        except (ValueError, TypeError):
            out["confidence"] = 0.5
    else:
        out["confidence"] = 0.5

    return out
