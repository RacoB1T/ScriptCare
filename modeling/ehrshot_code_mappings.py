#!/usr/bin/env python3
"""Central registry for normalizing raw clinical codes to human-readable names and event types.

Maps LOINC, SNOMED, RxNorm, CPT, and demographic codes to their clinical meanings.
Used by layer1_ehr_encoder.py to build structured PatientTimeline JSONs.
"""

from typing import Dict, Tuple

# --- LOINC lab/vital codes ---

LOINC_MAP: Dict[str, dict] = {
    # Vital signs
    "8480-6":  {"name": "Systolic Blood Pressure",     "category": "vital",     "unit": "mmHg"},
    "8462-4":  {"name": "Diastolic Blood Pressure",    "category": "vital",     "unit": "mmHg"},
    "8478-0":  {"name": "Mean Arterial Pressure",      "category": "vital",     "unit": "mmHg"},
    "8867-4":  {"name": "Heart Rate",                  "category": "vital",     "unit": "bpm"},
    "9279-1":  {"name": "Respiratory Rate",            "category": "vital",     "unit": "/min"},
    "8310-5":  {"name": "Body Temperature",             "category": "vital",     "unit": "F"},
    "3151-8":  {"name": "Oxygen Saturation (SpO2)",    "category": "vital",     "unit": "%"},
    "LP21258-6": {"name": "Oxygen Saturation (SpO2)",  "category": "vital",     "unit": "%"},
    "29463-7": {"name": "Body Weight",                 "category": "vital",     "unit": "kg"},
    "8302-2":  {"name": "Body Height",                 "category": "vital",     "unit": "cm"},
    "39156-5": {"name": "Body Mass Index (BMI)",       "category": "vital",     "unit": "kg/m2"},
    "8277-6":  {"name": "Body Surface Area",           "category": "vital",     "unit": "sq meters"},
    "IO_OUT":  {"name": "Urine Output",                "category": "vital",     "unit": "mL"},
    "LP173418-7": {"name": "Mean Corpuscular Volume (MCV)", "category": "lab", "unit": "fL"},

    # Cardiac labs
    "786-4":   {"name": "Troponin I",                  "category": "lab",       "unit": "ng/mL"},
    "34748-4": {"name": "Troponin",                     "category": "lab",       "unit": "ng/mL"},
    "60804-2": {"name": "Blood Glucose",                "category": "lab",       "unit": "mg/dL"},
    "2345-7":  {"name": "Blood Glucose",                "category": "lab",       "unit": "mg/dL"},
    "2339-0":  {"name": "Blood Glucose",                "category": "lab",       "unit": "mg/dL"},
    "76248-4": {"name": "Lactate Dehydrogenase (LDH)",  "category": "lab",       "unit": "U/L"},

    # Renal labs
    "2160-0":  {"name": "Creatinine",                   "category": "lab",       "unit": "mg/dL"},
    "28570-0": {"name": "Creatinine",                   "category": "lab",       "unit": "mg/dL"},
    "60826-5": {"name": "Blood Urea Nitrogen (BUN)",    "category": "lab",       "unit": "mg/dL"},
    "3094-0":  {"name": "Blood Urea Nitrogen (BUN)",    "category": "lab",       "unit": "mg/dL"},
    "20584-9": {"name": "BUN/Creatinine Ratio",          "category": "lab",       "unit": ""},
    "69742-5": {"name": "Estimated GFR (eGFR)",         "category": "lab",       "unit": "mL/min"},
    "60949-5": {"name": "Glomerular Filtration Rate",    "category": "lab",       "unit": "mL/min"},

    # Electrolytes
    "2951-2":  {"name": "Sodium",                       "category": "lab",       "unit": "mmol/L"},
    "20140-0": {"name": "Sodium",                       "category": "lab",       "unit": "mmol/L"},
    "2823-3":  {"name": "Potassium",                    "category": "lab",       "unit": "mmol/L"},
    "60985-9": {"name": "Potassium",                    "category": "lab",       "unit": "mmol/L"},
    "2075-0":  {"name": "Chloride",                     "category": "lab",       "unit": "mmol/L"},
    "8634-8":  {"name": "Chloride",                     "category": "lab",       "unit": "mmol/L"},
    "2028-9":  {"name": "Carbon Dioxide (CO2)",          "category": "lab",       "unit": "mmol/L"},
    "19931-5": {"name": "Carbon Dioxide (CO2)",          "category": "lab",       "unit": "mmol/L"},
    "2601-3":  {"name": "Magnesium",                    "category": "lab",       "unit": "mg/dL"},
    "60802-6": {"name": "Magnesium",                    "category": "lab",       "unit": "mg/dL"},
    "60782-0": {"name": "Phosphorus",                   "category": "lab",       "unit": "mg/dL"},
    "20112-9": {"name": "Calcium",                      "category": "lab",       "unit": "mg/dL"},
    "17861-6": {"name": "Calcium",                      "category": "lab",       "unit": "mg/dL"},
    "11506-3": {"name": "pH (Blood Gas)",               "category": "lab",       "unit": ""},
    "38214-3": {"name": "PCO2 (Blood Gas)",             "category": "lab",       "unit": "mmHg"},
    "33037-3": {"name": "Anion Gap",                    "category": "lab",       "unit": "mmol/L"},
    "60860-4": {"name": "Anion Gap",                    "category": "lab",       "unit": "mmol/L"},

    # Hematology
    "718-7":   {"name": "Hemoglobin",                   "category": "lab",       "unit": "g/dL"},
    "19994-3": {"name": "Hemoglobin",                   "category": "lab",       "unit": "g/dL"},
    "4544-3":  {"name": "Hematocrit",                   "category": "lab",       "unit": "%"},
    "777-3":   {"name": "Platelet Count",               "category": "lab",       "unit": "x10^9/L"},
    "33425-0": {"name": "Platelet Count",               "category": "lab",       "unit": "x10^9/L"},
    "8636-3":  {"name": "White Blood Cell Count (WBC)",  "category": "lab",       "unit": "x10^9/L"},
    "789-8":   {"name": "Red Blood Cell Count (RBC)",    "category": "lab",       "unit": "x10^12/L"},
    "788-0":   {"name": "Mean Corpuscular Volume (MCV)", "category": "lab",       "unit": "fL"},
    "787-2":   {"name": "Mean Corpuscular Hemoglobin Concentration (MCHC)", "category": "lab", "unit": "g/dL"},
    "785-6":   {"name": "Mean Corpuscular Hemoglobin (MCH)", "category": "lab",  "unit": "pg"},
    "736-9":   {"name": "Lymphocytes (fraction)",        "category": "lab",       "unit": "%"},
    "731-0":   {"name": "Lymphocytes (count)",           "category": "lab",       "unit": "x10^9/L"},
    "751-8":   {"name": "Neutrophils (fraction)",        "category": "lab",       "unit": "%"},
    "770-8":   {"name": "Neutrophils (count)",           "category": "lab",       "unit": "x10^9/L"},
    "11488-4": {"name": "Neutrophils (count)",           "category": "lab",       "unit": "x10^9/L"},
    "5905-5":  {"name": "Monocytes (fraction)",          "category": "lab",       "unit": "%"},
    "742-7":   {"name": "Monocytes (count)",             "category": "lab",       "unit": "x10^9/L"},
    "713-8":   {"name": "Eosinophils (fraction)",        "category": "lab",       "unit": "%"},
    "711-2":   {"name": "Eosinophils (count)",           "category": "lab",       "unit": "x10^9/L"},
    "706-2":   {"name": "Basophils (fraction)",          "category": "lab",       "unit": "%"},
    "704-7":   {"name": "Basophils (count)",             "category": "lab",       "unit": "x10^9/L"},
    "2336-6":  {"name": "Basophils (fraction)",          "category": "lab",       "unit": "%"},

    # Coagulation
    "8327-9":  {"name": "International Normalized Ratio (INR)", "category": "lab", "unit": ""},

    # Liver function
    "1742-6":  {"name": "Alanine Aminotransferase (ALT)","category": "lab",       "unit": "U/L"},
    "1920-8":  {"name": "Aspartate Aminotransferase (AST)", "category": "lab",    "unit": "U/L"},
    "1975-2":  {"name": "Total Bilirubin",               "category": "lab",       "unit": "mg/dL"},
    "6768-6":  {"name": "Alkaline Phosphatase",          "category": "lab",       "unit": "U/L"},
    "1751-7":  {"name": "Albumin",                       "category": "lab",       "unit": "g/dL"},
    "77147-7": {"name": "Albumin",                       "category": "lab",       "unit": "g/dL"},
    "2885-2":  {"name": "Total Protein",                 "category": "lab",       "unit": "g/dL"},

    # Other labs
    "8633-0":  {"name": "Erythrocyte Sedimentation Rate (ESR)", "category": "lab", "unit": "mm/hr"},
}

# --- SNOMED diagnosis / finding codes ---

SNOMED_MAP: Dict[str, dict] = {
    # Cardiovascular
    "271649006": {"name": "Systolic Blood Pressure",         "category": "vital"},
    "271650006": {"name": "Diastolic Blood Pressure",        "category": "vital"},
    "78564009":  {"name": "Pulse Rate",                      "category": "vital"},
    "166900001": {"name": "Heart Rate (measured)",           "category": "vital"},
    "301898006": {"name": "Central Venous Pressure",         "category": "vital"},
    "250564007": {"name": "Cardiovascular Measurement",      "category": "vital"},
    "61928009":  {"name": "Coronary Artery Disease",         "category": "diagnosis"},
    "69480007":  {"name": "Acute Myocardial Infarction",     "category": "diagnosis"},
    "122325001":{"name": "Congestive Heart Failure",         "category": "diagnosis"},
    "364075005":{"name": "Heart Disease",                    "category": "diagnosis"},
    "115267000":{"name": "Stroke / Cerebrovascular Accident","category": "diagnosis"},
    "43789009":  {"name": "Hypertension",                    "category": "diagnosis"},
    "42525009":  {"name": "Hyperlipidemia",                  "category": "diagnosis"},

    # Metabolic / Endocrine
    "410188000":{"name": "Diabetes Mellitus",                "category": "diagnosis"},
    "430925007":{"name": "Diabetes Mellitus Type 2",         "category": "diagnosis"},
    "58000006":  {"name": "Diabetes",                        "category": "diagnosis"},
    "104589004":{"name": "Obesity",                          "category": "diagnosis"},

    # Renal
    "441965001":{"name": "Chronic Kidney Disease",           "category": "diagnosis"},

    # Respiratory
    "19821003":  {"name": "Chronic Obstructive Pulmonary Disease", "category": "diagnosis"},

    # Gastrointestinal / Hepatic
    "36048009":  {"name": "Primary Malignant Neoplasm",      "category": "diagnosis"},
    "312468003":{"name": "Malignant Neoplasm",               "category": "diagnosis"},
    "63061008":  {"name": "Acute Pancreatitis",              "category": "diagnosis"},
    "313656007":{"name": "Lung Cancer",                      "category": "diagnosis"},

    # Hematologic
    "268400002":{"name": "Anemia",                           "category": "diagnosis"},

    # Symptoms / Findings
    "81228005":  {"name": "Chest Pain",                      "category": "symptom"},

    # Assessment / scales
    "230056004":{"name": "Glasgow Coma Scale (total)",       "category": "assessment"},
    "230058003":{"name": "GCS Eye Opening",                  "category": "assessment"},
    "230057008":{"name": "GCS Verbal Response",              "category": "assessment"},
    "228510007":{"name": "GCS Motor Response",               "category": "assessment"},
    "228490006":{"name": "Eye Opening Assessment",           "category": "assessment"},
    "713914004":{"name": "Pain Score",                       "category": "assessment"},
    "110483000":{"name": "Pain Severity",                    "category": "assessment"},
    "737296002":{"name": "Assessment Scale",                 "category": "assessment"},
    "737297006":{"name": "Assessment Finding",               "category": "assessment"},

    # Social / History
    "229819007":{"name": "Tobacco Use",                      "category": "social_history"},
    "450819000":{"name": "Smoking Status",                   "category": "social_history"},
    "417662000":{"name": "History of Clinical Finding",      "category": "history"},
    "105331000":{"name": "Ethnicity",                        "category": "demographic"},

    # Procedures / transfers
    "308335008":{"name": "Transfer of Care",                 "category": "procedure"},
    "271026005":{"name": "Body Weight (measured)",           "category": "vital"},
}

# --- RxNorm medication codes ---

RXNORM_MAP: Dict[str, dict] = {
    # Antihypertensives
    "313782":   {"name": "Metoprolol",                   "category": "medication"},
    "242120":   {"name": "Metoprolol Tartrate",          "category": "medication"},
    "1735004":  {"name": "Lisinopril",                   "category": "medication"},
    "312935":   {"name": "Lisinopril",                   "category": "medication"},
    "1245468":  {"name": "Losartan",                     "category": "medication"},
    "1658634":  {"name": "Losartan",                     "category": "medication"},
    "310273":   {"name": "Amlodipine",                   "category": "medication"},
    "312055":   {"name": "Amlodipine",                   "category": "medication"},
    "1807627":  {"name": "Furosemide",                   "category": "medication"},
    "1807628":  {"name": "Furosemide",                   "category": "medication"},
    "152997":   {"name": "Furosemide",                   "category": "medication"},

    # Lipid-lowering
    "309778":   {"name": "Atorvastatin",                 "category": "medication"},
    "1191222":  {"name": "Atorvastatin",                 "category": "medication"},
    "1115005":  {"name": "Simvastatin",                  "category": "medication"},

    # Antidiabetic
    "1049621":  {"name": "Metformin",                    "category": "medication"},
    "311670":   {"name": "Metformin",                    "category": "medication"},
    "1049633":  {"name": "Metformin",                    "category": "medication"},
    "311700":   {"name": "Metformin",                    "category": "medication"},
    "1740467":  {"name": "Insulin Lispro",               "category": "medication"},
    "1010033":  {"name": "Insulin Glargine",             "category": "medication"},
    "1719286":  {"name": "Insulin Glargine",             "category": "medication"},
    "198440":   {"name": "Insulin",                      "category": "medication"},
    "198377":   {"name": "Insulin",                      "category": "medication"},
    "1362058":  {"name": "Insulin Detemir",              "category": "medication"},
    "1724276":  {"name": "Insulin Aspart",               "category": "medication"},

    # Anticoagulants / Antiplatelets
    "314200":   {"name": "Aspirin",                      "category": "medication"},
    "283669":   {"name": "Warfarin",                     "category": "medication"},

    # Other common
    "876193":   {"name": "Omeprazole",                   "category": "medication"},
    "313190":   {"name": "Omeprazole",                   "category": "medication"},
    "858747":   {"name": "Acetaminophen",                "category": "medication"},
    "1049909":  {"name": "Levothyroxine",                "category": "medication"},
    "104894":   {"name": "Gabapentin",                   "category": "medication"},
}

# --- CPT procedure codes ---

CPT_MAP: Dict[str, dict] = {
    "80053":  {"name": "Comprehensive Metabolic Panel",          "category": "procedure"},
    "36415":  {"name": "Venipuncture (Blood Draw)",              "category": "procedure"},
    "85610":  {"name": "Prothrombin Time (PT)",                  "category": "procedure"},
    "85027":  {"name": "Complete Blood Count (CBC)",             "category": "procedure"},
    "86900":  {"name": "Blood Type (ABO)",                       "category": "procedure"},
    "86901":  {"name": "Blood Type (Rh)",                        "category": "procedure"},
    "86850":  {"name": "Antibody Screen (RBC)",                  "category": "procedure"},
    "71010":  {"name": "Chest X-ray (single view)",              "category": "procedure"},
    "71020":  {"name": "Chest X-ray (two views)",                "category": "procedure"},
    "71045":  {"name": "Chest X-ray (three+ views)",             "category": "procedure"},
    "93005":  {"name": "Electrocardiogram (ECG) tracing",        "category": "procedure"},
    "93010":  {"name": "Electrocardiogram (ECG) interpretation", "category": "procedure"},
    "94640":  {"name": "Nebulizer Treatment",                    "category": "procedure"},
    "96365":  {"name": "IV Infusion Therapy",                    "category": "procedure"},
    "88305":  {"name": "Surgical Pathology",                     "category": "procedure"},
    "97530":  {"name": "Therapeutic Activity",                   "category": "procedure"},
    "84443":  {"name": "Thyroid Stimulating Hormone (TSH)",      "category": "procedure"},
    "82728":  {"name": "Ferritin",                               "category": "procedure"},
    "99213":  {"name": "Office Visit (Level 3)",                 "category": "procedure"},
    "99214":  {"name": "Office Visit (Level 4)",                 "category": "procedure"},
    "99215":  {"name": "Office Visit (Level 5)",                 "category": "procedure"},
    "99232":  {"name": "Hospital Follow-up (Level 2)",           "category": "procedure"},
    "99233":  {"name": "Hospital Follow-up (Level 3)",           "category": "procedure"},
}

# --- Demographic code mappings ---

GENDER_MAP = {"Gender/M": "male", "Gender/F": "female"}
ETHNICITY_MAP = {"Ethnicity/Hispanic": "hispanic", "Ethnicity/Not Hispanic": "not_hispanic"}
RACE_MAP = {
    "Race/1": "american_indian",
    "Race/2": "asian",
    "Race/3": "black",
    "Race/4": "pacific_islander",
    "Race/5": "white",
}

VISIT_MAP: Dict[str, str] = {
    "Visit/IP": "Inpatient Visit",
    "Visit/OP": "Outpatient Visit",
    "Visit/ER": "Emergency Room Visit",
    "Visit/OMOP4822458": "Outpatient Visit (OMOP)",
    "Visit/OMOP4822461": "Emergency Room Visit (OMOP)",
}

# --- Event type based on code prefix ---

EVENT_TYPE_PREFIX_MAP: Dict[str, str] = {
    "LOINC":               "lab",
    "SNOMED":              "diagnosis",
    "RxNorm":              "medication",
    "RxNorm Extension":    "medication",
    "CPT4":                "procedure",
    "ICD9Proc":            "procedure",
    "ICD10Proc":           "procedure",
    "Visit":               "visit",
    "Gender":              "demographic",
    "Race":                "demographic",
    "Ethnicity":           "demographic",
    "Domain":              "system",
    "Medicare Specialty":  "system",
    "Marital Status":      "demographic",
    "Insurance":           "system",
}


class CodeLookup:
    """Normalizes raw clinical codes to human-readable names and event types."""

    def __init__(self):
        pass

    @staticmethod
    def _split_code(code: str) -> Tuple[str, str]:
        """Split 'LOINC/8480-6' into ('LOINC', '8480-6')."""
        if "/" in code:
            parts = code.split("/", 1)
            return parts[0], parts[1]
        return code, ""

    def lookup(self, code: str) -> dict:
        """Return {"normalized_name": str, "category": str, "event_type": str} for a code.

        Returns:
            Dict with:
              - normalized_name: human-readable name
              - category: detailed category (vital, lab, diagnosis, medication, etc.)
              - event_type: broad type (lab, medication, diagnosis, procedure, vital,
                           visit, demographic, system, other)
        """
        prefix, suffix = self._split_code(code)

        # Try exact code lookup in appropriate map
        if prefix == "LOINC" and suffix in LOINC_MAP:
            info = LOINC_MAP[suffix]
            return {
                "normalized_name": info["name"],
                "category": info["category"],
                "event_type": "vital" if info["category"] == "vital" else "lab",
            }
        elif prefix == "SNOMED" and suffix in SNOMED_MAP:
            info = SNOMED_MAP[suffix]
            cat = info["category"]
            etype = cat if cat in ("diagnosis", "symptom", "vital", "assessment",
                                   "social_history", "history", "demographic") else "diagnosis"
            return {
                "normalized_name": info["name"],
                "category": cat,
                "event_type": etype,
            }
        elif prefix == "RxNorm" and suffix in RXNORM_MAP:
            info = RXNORM_MAP[suffix]
            return {
                "normalized_name": info["name"],
                "category": info["category"],
                "event_type": "medication",
            }
        elif prefix == "CPT4" and suffix in CPT_MAP:
            info = CPT_MAP[suffix]
            return {
                "normalized_name": info["name"],
                "category": info["category"],
                "event_type": "procedure",
            }

        # Prefix-based fallback
        if prefix in EVENT_TYPE_PREFIX_MAP:
            etype = EVENT_TYPE_PREFIX_MAP[prefix]
            return {
                "normalized_name": f"{prefix}/{suffix}",
                "category": etype,
                "event_type": etype,
            }

        # Demographic fallbacks
        if code in GENDER_MAP:
            return {"normalized_name": GENDER_MAP[code], "category": "demographic", "event_type": "demographic"}
        if code in RACE_MAP:
            return {"normalized_name": RACE_MAP[code], "category": "demographic", "event_type": "demographic"}
        if code in ETHNICITY_MAP:
            return {"normalized_name": ETHNICITY_MAP[code], "category": "demographic", "event_type": "demographic"}
        if code in VISIT_MAP:
            return {"normalized_name": VISIT_MAP[code], "category": "visit", "event_type": "visit"}

        # Fully unknown
        return {"normalized_name": code, "category": "other", "event_type": "other"}
