#!/usr/bin/env python3
"""Disease-specific illness script templates for EHRSHOT prediction tasks.

Each template defines the clinical dimensions (slots) that matter when assessing
whether a patient matches the illness script for a given disease. The Script
Builder agent fills in each slot based on the evidence set.

Templates include:
  - script_slots: organized by clinical dimension
  - script_match_score_guidance: what each match score level means for this disease
  - key_pitfalls: common errors System 2 should catch

Usage:
    from ehrshot_illness_templates import get_disease_template, DISEASE_SCRIPT_TEMPLATES
    tmpl = get_disease_template("hypertension")
"""

import json
from typing import Dict, Any


# ---------------------------------------------------------------------------
# Six disease-specific illness script templates
# ---------------------------------------------------------------------------

DISEASE_SCRIPT_TEMPLATES: Dict[str, Dict[str, Any]] = {

    # --- Acute MI ---
    "acute_mi": {
        "disease_name": "Acute Myocardial Infarction",
        "disease_description": (
            "Acute myocardial infarction (heart attack) — myocardial ischemia "
            "with elevated troponin and/or characteristic ECG changes indicating "
            "myocardial necrosis."
        ),
        "script_slots": {
            "predisposing_conditions": [
                {"name": "hypertension",       "label": "Hypertension history",         "relevance": "major risk factor"},
                {"name": "hyperlipidemia",     "label": "Hyperlipidemia history",       "relevance": "major risk factor"},
                {"name": "diabetes",           "label": "Diabetes mellitus",             "relevance": "major risk factor"},
                {"name": "smoking",            "label": "Tobacco use",                   "relevance": "major risk factor"},
                {"name": "family_history_cad", "label": "Family history of premature CAD","relevance": "risk factor"},
                {"name": "age_risk",           "label": "Age >45(M) / >55(F)",           "relevance": "risk factor"},
                {"name": "obesity",            "label": "Obesity",                       "relevance": "contributing"},
                {"name": "cad_history",        "label": "Known coronary artery disease", "relevance": "strong risk factor"},
                {"name": "ckd",               "label": "Chronic kidney disease",        "relevance": "risk factor"},
            ],
            "clinical_manifestations": [
                {"name": "acute_chest_pain",    "label": "Acute chest pain",              "relevance": "classic"},
                {"name": "dyspnea",             "label": "Dyspnea / shortness of breath",  "relevance": "common"},
                {"name": "diaphoresis",         "label": "Diaphoresis",                   "relevance": "associated"},
                {"name": "nausea_vomiting",     "label": "Nausea or vomiting",            "relevance": "atypical"},
                {"name": "radiation_arm_jaw",   "label": "Pain radiation to arm/jaw",     "relevance": "classic"},
                {"name": "syncope",             "label": "Syncope / near-syncope",        "relevance": "possible"},
            ],
            "diagnostic_evidence": [
                {"name": "troponin_elevation",  "label": "Troponin I/T elevation",       "relevance": "diagnostic"},
                {"name": "ck_mb_elevation",     "label": "CK-MB elevation",               "relevance": "supporting"},
                {"name": "ecg_st_elevation",    "label": "ST-segment elevation on ECG",  "relevance": "diagnostic (STEMI)"},
                {"name": "ecg_st_depression",   "label": "ST-segment depression on ECG",  "relevance": "diagnostic (NSTEMI)"},
                {"name": "ecg_t_inversion",     "label": "T-wave inversion on ECG",      "relevance": "supporting"},
                {"name": "ecg_new_lbbb",       "label": "New left bundle branch block",   "relevance": "diagnostic equivalent"},
                {"name": "wall_motion_abnormality","label": "Wall motion abnormality on echo","relevance": "supporting"},
                {"name": "mi_diagnosis_code",   "label": "Explicit MI diagnosis code",    "relevance": "diagnostic"},
            ],
            "treatment_evidence": [
                {"name": "antiplatelet",        "label": "Antiplatelet therapy (aspirin, clopidogrel)", "relevance": "treatment signal"},
                {"name": "anticoagulant",       "label": "Anticoagulation (heparin, enoxaparin)",       "relevance": "acute treatment signal"},
                {"name": "beta_blocker",        "label": "Beta-blocker therapy",            "relevance": "treatment signal"},
                {"name": "statin_high_intensity","label": "High-intensity statin",          "relevance": "secondary prevention signal"},
                {"name": "nitrate",             "label": "Nitrate use",                     "relevance": "symptom treatment"},
                {"name": "pci",                "label": "Percutaneous coronary intervention (PCI)", "relevance": "definitive procedure"},
                {"name": "cabg",               "label": "Coronary artery bypass grafting (CABG)",    "relevance": "definitive procedure"},
                {"name": "thrombolytic",       "label": "Thrombolytic therapy",             "relevance": "strong treatment signal"},
            ],
            "temporal_pattern": {
                "description": "Acute event occurring over minutes to hours, with possible prodrome of unstable angina days before. Hospitalization typically surrounds the acute event.",
                "typical_duration": "acute (hours to days)",
                "chronicity": "acute event; possible background of chronic CAD",
            },
        },
        "script_match_score_guidance": {
            "high": "Classic presentation with diagnostic evidence (troponin + ECG changes + typical symptoms), with or without definitive procedure (PCI/CABG)",
            "moderate": "Risk factors and some supporting evidence, but diagnostic evidence is equivocal or incomplete",
            "low_to_moderate": "Only risk factors present or one weak signal (isolated ECG change without troponin)",
            "low": "No relevant evidence or evidence actively inconsistent with MI (e.g., normal troponin with chest pain from another identified cause)",
        },
        "key_pitfalls": [
            "Risk factors alone (HTN, HLD, DM) do NOT establish MI diagnosis",
            "Chronic CAD or stable angina is NOT an acute MI",
            "Chest pain from other causes (GERD, musculoskeletal) is common",
            "Minor troponin elevation can occur in CKD, CHF, sepsis — not always MI",
        ],
    },

    # --- Celiac Disease ---
    "celiac": {
        "disease_name": "Celiac Disease",
        "disease_description": (
            "Celiac disease — autoimmune enteropathy triggered by dietary gluten, "
            "characterized by villous atrophy and positive serology (tTG-IgA, EMA)."
        ),
        "script_slots": {
            "predisposing_conditions": [
                {"name": "female_gender",      "label": "Female gender",               "relevance": "risk factor"},
                {"name": "family_history",      "label": "Family history of celiac",    "relevance": "strong risk factor"},
                {"name": "autoimmune_comorbidity","label": "Other autoimmune disease (T1DM, thyroiditis, SLE)", "relevance": "risk factor"},
                {"name": "hla_dq2_dq8",        "label": "HLA-DQ2 or DQ8 positive",     "relevance": "necessary but not sufficient"},
            ],
            "clinical_manifestations": [
                {"name": "chronic_diarrhea",    "label": "Chronic or recurrent diarrhea",       "relevance": "classic"},
                {"name": "abdominal_pain",      "label": "Abdominal pain or bloating",           "relevance": "common"},
                {"name": "weight_loss",         "label": "Unintentional weight loss",            "relevance": "classic"},
                {"name": "iron_deficiency_anemia","label": "Iron deficiency anemia",              "relevance": "common"},
                {"name": "fatigue",             "label": "Chronic fatigue",                      "relevance": "common"},
                {"name": "dermatitis_herpetiformis","label": "Dermatitis herpetiformis (rash)",  "relevance": "specific"},
                {"name": "failure_to_thrive",   "label": "Failure to thrive / growth delay",     "relevance": "classic in children"},
                {"name": "osteoporosis",        "label": "Osteoporosis or osteopenia",           "relevance": "complication"},
            ],
            "diagnostic_evidence": [
                {"name": "ttg_iga_positive",    "label": "Positive tissue transglutaminase IgA (tTG-IgA)", "relevance": "diagnostic"},
                {"name": "ema_positive",        "label": "Positive endomysial antibody (EMA)",  "relevance": "diagnostic"},
                {"name": "duodenal_biopsy",     "label": "Duodenal biopsy showing villous atrophy", "relevance": "gold standard"},
                {"name": "total_iga",           "label": "Total IgA level (rule out deficiency)", "relevance": "supporting"},
                {"name": "celiac_diagnosis_code","label": "Explicit celiac disease diagnosis code", "relevance": "diagnostic"},
            ],
            "treatment_evidence": [
                {"name": "gluten_free_diet",    "label": "Gluten-free diet prescribed",   "relevance": "treatment signal"},
                {"name": "iron_supplements",    "label": "Iron supplementation",           "relevance": "supporting (anemia treatment)"},
                {"name": "vitamin_supplements", "label": "Vitamin D/B12 supplementation",  "relevance": "supporting (deficiency treatment)"},
                {"name": "dietitian_referral",  "label": "Dietitian referral",             "relevance": "supporting"},
            ],
            "temporal_pattern": {
                "description": "Chronic condition with gradual onset. Symptoms may be present for months to years before diagnosis. Can present at any age.",
                "typical_duration": "chronic",
                "chronicity": "lifelong autoimmune condition managed with gluten-free diet",
            },
        },
        "script_match_score_guidance": {
            "high": "Positive serology (tTG-IgA or EMA) with confirmatory biopsy, or explicit celiac diagnosis with gluten-free diet management",
            "moderate": "Suggestive symptoms (chronic diarrhea, anemia) with some supporting labs but no definitive biopsy or serology in available data",
            "low_to_moderate": "Non-specific GI symptoms or isolated iron deficiency without celiac-specific workup",
            "low": "No GI symptoms, no anemia, no celiac-related labs or diagnosis codes",
        },
        "key_pitfalls": [
            "Isolated diarrhea or IBS symptoms do NOT establish celiac disease",
            "Iron deficiency anemia alone has many causes — not specific to celiac",
            "Gluten-free diet may be adopted without formal celiac diagnosis",
            "Negative serology while on gluten-free diet does not rule out celiac",
        ],
    },

    # --- Hyperlipidemia ---
    "hyperlipidemia": {
        "disease_name": "Hyperlipidemia",
        "disease_description": (
            "Hyperlipidemia — elevated serum lipids (LDL-C, total cholesterol, "
            "triglycerides) requiring lipid-lowering therapy."
        ),
        "script_slots": {
            "predisposing_conditions": [
                {"name": "obesity",             "label": "Obesity",                      "relevance": "major risk factor"},
                {"name": "diabetes",            "label": "Diabetes mellitus",            "relevance": "major risk factor"},
                {"name": "hypothyroidism",      "label": "Hypothyroidism",               "relevance": "secondary cause"},
                {"name": "family_history",      "label": "Family history of hyperlipidemia","relevance": "risk factor"},
                {"name": "sedentary_lifestyle", "label": "Sedentary lifestyle",          "relevance": "contributing"},
                {"name": "ckd",                "label": "Chronic kidney disease",       "relevance": "risk factor"},
            ],
            "clinical_manifestations": [
                {"name": "asymptomatic",        "label": "Usually asymptomatic",          "relevance": "typical"},
                {"name": "xanthomas",           "label": "Xanthomas / xanthelasma",      "relevance": "specific but rare"},
                {"name": "arcus_cornealis",     "label": "Arcus cornealis",              "relevance": "suggestive"},
            ],
            "diagnostic_evidence": [
                {"name": "ldl_elevated",        "label": "Elevated LDL cholesterol",     "relevance": "diagnostic"},
                {"name": "total_cholesterol_high","label": "Elevated total cholesterol",  "relevance": "diagnostic"},
                {"name": "triglycerides_high",  "label": "Elevated triglycerides",       "relevance": "diagnostic"},
                {"name": "hdl_low",             "label": "Low HDL cholesterol",          "relevance": "supporting"},
                {"name": "hyperlipidemia_diagnosis_code","label": "Explicit hyperlipidemia diagnosis code","relevance": "diagnostic"},
            ],
            "treatment_evidence": [
                {"name": "statin",              "label": "Statin therapy",               "relevance": "treatment signal"},
                {"name": "ezetimibe",           "label": "Ezetimibe",                    "relevance": "treatment signal"},
                {"name": "fibrate",             "label": "Fibrate",                      "relevance": "treatment signal"},
                {"name": "pcsk9_inhibitor",     "label": "PCSK9 inhibitor",             "relevance": "treatment signal"},
                {"name": "lifestyle_counseling","label": "Diet/exercise counseling",     "relevance": "supporting"},
            ],
            "temporal_pattern": {
                "description": "Chronic condition managed long-term. Lipid levels fluctuate with diet, medication adherence, and acute illness.",
                "typical_duration": "chronic",
                "chronicity": "lifelong metabolic condition managed with medication and lifestyle",
            },
        },
        "script_match_score_guidance": {
            "high": "Multiple elevated lipid measurements + explicit diagnosis code + statin/other lipid-lowering therapy",
            "moderate": "Elevated lipids on labs but no explicit diagnosis code, or statin prescribed for primary prevention without confirmed labs",
            "low_to_moderate": "Only risk factors present (obesity, diabetes) without lipid labs or diagnosis in available data",
            "low": "Normal lipid labs documented, no risk factors, no lipid medications",
        },
        "key_pitfalls": [
            "Statin for primary prevention (e.g., in diabetes) does NOT confirm hyperlipidemia diagnosis",
            "Single borderline lipid elevation may be dietary or lab variation",
            "Acute illness can transiently lower lipids — normal lipids during hospitalization don't rule out chronic hyperlipidemia",
        ],
    },

    # --- Hypertension ---
    "hypertension": {
        "disease_name": "Hypertension",
        "disease_description": (
            "Hypertension — persistently elevated blood pressure (>=130/80 mmHg) "
            "requiring antihypertensive therapy."
        ),
        "script_slots": {
            "predisposing_conditions": [
                {"name": "older_age",          "label": "Older age",                   "relevance": "major risk factor"},
                {"name": "obesity",             "label": "Obesity",                     "relevance": "major risk factor"},
                {"name": "diabetes",            "label": "Diabetes mellitus",           "relevance": "risk factor"},
                {"name": "ckd",                "label": "Chronic kidney disease",      "relevance": "risk factor / secondary cause"},
                {"name": "family_history",      "label": "Family history of hypertension","relevance": "risk factor"},
                {"name": "high_sodium_diet",    "label": "High sodium diet",            "relevance": "contributing"},
            ],
            "clinical_manifestations": [
                {"name": "asymptomatic",        "label": "Usually asymptomatic",         "relevance": "typical"},
                {"name": "headache",            "label": "Headache (severe hypertension)","relevance": "possible in severe cases"},
                {"name": "elevated_bp_readings","label": "Repeated elevated BP readings","relevance": "essential for diagnosis"},
            ],
            "diagnostic_evidence": [
                {"name": "repeated_high_sbp",   "label": "Repeated systolic BP >=130 mmHg",   "relevance": "diagnostic"},
                {"name": "repeated_high_dbp",   "label": "Repeated diastolic BP >=80 mmHg",   "relevance": "diagnostic"},
                {"name": "hypertension_diagnosis_code","label": "Explicit hypertension diagnosis code","relevance": "diagnostic"},
                {"name": "bp_medication_list",  "label": "Antihypertensive medication in active medication list","relevance": "strong supporting"},
            ],
            "treatment_evidence": [
                {"name": "ace_inhibitor",       "label": "ACE inhibitor (lisinopril, enalapril)",  "relevance": "treatment signal"},
                {"name": "arb",                "label": "ARB (losartan, valsartan)",         "relevance": "treatment signal"},
                {"name": "beta_blocker",        "label": "Beta-blocker (metoprolol, carvedilol)","relevance": "treatment signal"},
                {"name": "calcium_channel_blocker","label": "Calcium channel blocker (amlodipine)","relevance": "treatment signal"},
                {"name": "diuretic",            "label": "Thiazide diuretic (HCTZ, chlorthalidone)","relevance": "treatment signal"},
                {"name": "multiple_antihypertensives","label": "Multiple antihypertensive medications","relevance": "strong treatment signal"},
            ],
            "temporal_pattern": {
                "description": "Chronic condition requiring persistent BP elevation over multiple readings, ideally across multiple visits. Single elevated readings in acute settings are not diagnostic.",
                "typical_duration": "chronic",
                "chronicity": "lifelong condition managed with medication and lifestyle modification",
            },
        },
        "script_match_score_guidance": {
            "high": "Repeated elevated BP (>=130/80) + explicit hypertension diagnosis + antihypertensive medications",
            "moderate": "Some elevated BP readings + antihypertensive medication but no explicit diagnosis code, or diagnosis code without clear BP evidence in available data",
            "low_to_moderate": "One or two elevated readings in inpatient setting, possible acute context (pain, stress, surgery), no chronic medication",
            "low": "Consistently normal BP readings, no diagnosis, no antihypertensive medications",
        },
        "key_pitfalls": [
            "ICU/perioperative BP elevation is OFTEN transient — does NOT establish chronic hypertension",
            "Single elevated BP during acute pain/stress does NOT confirm hypertension",
            "Beta-blockers or CCBs may be prescribed for other indications (arrhythmia, angina) — not necessarily for hypertension",
            "BP normally fluctuates — need repeated longitudinal evidence",
        ],
    },

    # --- Lupus ---
    "lupus": {
        "disease_name": "Systemic Lupus Erythematosus (SLE)",
        "disease_description": (
            "Systemic lupus erythematosus (SLE) — multisystem autoimmune disease "
            "with ANA positivity and diverse organ involvement (skin, joints, "
            "kidneys, serosa, blood, nervous system)."
        ),
        "script_slots": {
            "predisposing_conditions": [
                {"name": "female_gender",       "label": "Female gender (9:1 ratio)",   "relevance": "major risk factor"},
                {"name": "childbearing_age",    "label": "Childbearing age (15-45)",    "relevance": "risk factor"},
                {"name": "african_ancestry",    "label": "African/Asian/Hispanic ancestry","relevance": "risk factor"},
                {"name": "family_history",      "label": "Family history of SLE/autoimmune","relevance": "risk factor"},
                {"name": "other_autoimmune",    "label": "Other autoimmune disease",    "relevance": "risk factor"},
            ],
            "clinical_manifestations": [
                {"name": "malar_rash",          "label": "Malar (butterfly) rash",      "relevance": "specific"},
                {"name": "photosensitivity",    "label": "Photosensitivity",            "relevance": "specific"},
                {"name": "oral_ulcers",         "label": "Oral or nasal ulcers",        "relevance": "specific"},
                {"name": "arthritis",           "label": "Non-erosive arthritis",       "relevance": "common"},
                {"name": "pleuritis_pericarditis","label": "Pleuritis or pericarditis", "relevance": "specific"},
                {"name": "renal_involvement",   "label": "Renal involvement (proteinuria, casts)","relevance": "specific / severe"},
                {"name": "neurologic_symptoms", "label": "Seizures or psychosis",       "relevance": "specific / severe"},
                {"name": "fatigue_fever",       "label": "Constitutional symptoms (fatigue, fever)","relevance": "common"},
                {"name": "alopecia",            "label": "Alopecia",                    "relevance": "common"},
                {"name": "raynauds",           "label": "Raynaud phenomenon",          "relevance": "associated"},
            ],
            "diagnostic_evidence": [
                {"name": "ana_positive",        "label": "Positive ANA (antinuclear antibody)", "relevance": "sensitive but not specific"},
                {"name": "anti_dsdna_positive", "label": "Positive anti-dsDNA",        "relevance": "highly specific"},
                {"name": "anti_smith_positive", "label": "Positive anti-Smith (anti-Sm)","relevance": "highly specific"},
                {"name": "low_complement",       "label": "Low C3/C4 complement levels","relevance": "specific (active disease)"},
                {"name": "proteinuria",         "label": "Proteinuria (>0.5g/24h)",    "relevance": "renal involvement"},
                {"name": "cytopenias",          "label": "Cytopenias (anemia, leukopenia, thrombocytopenia)","relevance": "hematologic involvement"},
                {"name": "sle_diagnosis_code",  "label": "Explicit SLE/lupus diagnosis code","relevance": "diagnostic"},
            ],
            "treatment_evidence": [
                {"name": "hydroxychloroquine",  "label": "Hydroxychloroquine (Plaquenil)","relevance": "hallmark SLE treatment"},
                {"name": "corticosteroids",     "label": "Corticosteroids (prednisone)","relevance": "treatment signal"},
                {"name": "mycophenolate",       "label": "Mycophenolate mofetil (CellCept)","relevance": "treatment signal (lupus nephritis)"},
                {"name": "cyclophosphamide",    "label": "Cyclophosphamide",            "relevance": "treatment signal (severe SLE)"},
                {"name": "belimumab",           "label": "Belimumab (Benlysta)",        "relevance": "specific SLE biologic"},
                {"name": "nsaids",             "label": "NSAIDs for arthritis",        "relevance": "supporting"},
            ],
            "temporal_pattern": {
                "description": "Chronic relapsing-remitting autoimmune disease. May present with flares and periods of remission. Organ involvement can accumulate over time.",
                "typical_duration": "chronic, relapsing-remitting",
                "chronicity": "lifelong autoimmune condition",
            },
        },
        "script_match_score_guidance": {
            "high": "Positive ANA + specific antibodies (anti-dsDNA or anti-Sm) + multisystem involvement + SLE-specific treatment (hydroxychloroquine, immunosuppressants)",
            "moderate": "Positive ANA + some clinical features (arthritis, rash) but no specific antibodies or organ involvement documented, or on hydroxychloroquine for unclear indication",
            "low_to_moderate": "Positive ANA alone without clinical correlation, or nonspecific symptoms (fatigue, joint pain) without SLE workup",
            "low": "No autoimmune features, no ANA, no SLE-related medications or diagnosis codes",
        },
        "key_pitfalls": [
            "Positive ANA alone does NOT diagnose SLE — up to 15% of healthy population has positive ANA",
            "Isolated joint pain or rash has many non-SLE causes",
            "Hydroxychloroquine is also used for rheumatoid arthritis, Sjogren's — not specific to SLE",
            "Fatigue and arthralgias are extremely common nonspecific symptoms",
        ],
    },

    # --- Pancreatic Cancer ---
    "pancreatic_cancer": {
        "disease_name": "Pancreatic Cancer",
        "disease_description": (
            "Pancreatic cancer — malignant neoplasm of the pancreas, typically "
            "pancreatic ductal adenocarcinoma. Often presents late with poor prognosis."
        ),
        "script_slots": {
            "predisposing_conditions": [
                {"name": "older_age",           "label": "Age >60",                     "relevance": "major risk factor"},
                {"name": "smoking",             "label": "Tobacco smoking",             "relevance": "major risk factor"},
                {"name": "chronic_pancreatitis","label": "Chronic pancreatitis",        "relevance": "strong risk factor"},
                {"name": "family_history",      "label": "Family history of pancreatic cancer","relevance": "risk factor"},
                {"name": "brca2_mutation",      "label": "BRCA2 mutation",              "relevance": "genetic risk"},
                {"name": "obesity",             "label": "Obesity",                     "relevance": "risk factor"},
                {"name": "new_onset_diabetes",  "label": "New-onset diabetes (possible paraneoplastic)","relevance": "red flag in older adults"},
            ],
            "clinical_manifestations": [
                {"name": "abdominal_pain",      "label": "Epigastric pain radiating to back","relevance": "common"},
                {"name": "weight_loss",         "label": "Unintentional weight loss",   "relevance": "classic"},
                {"name": "jaundice",            "label": "Painless jaundice",           "relevance": "classic (head of pancreas)"},
                {"name": "anorexia",            "label": "Anorexia / early satiety",    "relevance": "common"},
                {"name": "nausea_vomiting",     "label": "Nausea and vomiting",         "relevance": "common"},
                {"name": "fatigue",             "label": "Fatigue",                     "relevance": "common"},
                {"name": "pale_stools_dark_urine","label": "Pale stools / dark urine (biliary obstruction)","relevance": "specific"},
                {"name": "new_onset_diabetes_2","label": "New-onset diabetes (age >50)", "relevance": "red flag"},
            ],
            "diagnostic_evidence": [
                {"name": "pancreatic_mass_ct",  "label": "Pancreatic mass on CT/MRI",  "relevance": "diagnostic"},
                {"name": "ca19_9_elevated",     "label": "Elevated CA19-9",             "relevance": "supporting (tumor marker)"},
                {"name": "bilirubin_elevated",  "label": "Elevated bilirubin (obstructive pattern)","relevance": "supporting"},
                {"name": "alkaline_phosphatase_high","label": "Elevated alkaline phosphatase","relevance": "supporting (biliary obstruction)"},
                {"name": "biopsy_positive",     "label": "Positive biopsy/cytology",    "relevance": "gold standard"},
                {"name": "pancreatic_cancer_diagnosis_code","label": "Explicit pancreatic cancer diagnosis code","relevance": "diagnostic"},
                {"name": "metastasis_on_imaging","label": "Metastatic disease on imaging","relevance": "diagnostic (advanced)"},
            ],
            "treatment_evidence": [
                {"name": "whipple_procedure",   "label": "Whipple procedure (pancreaticoduodenectomy)","relevance": "definitive surgical treatment"},
                {"name": "chemotherapy",        "label": "Chemotherapy (gemcitabine, FOLFIRINOX)","relevance": "treatment signal"},
                {"name": "radiation",           "label": "Radiation therapy",           "relevance": "treatment signal"},
                {"name": "palliative_care",     "label": "Palliative care / hospice referral","relevance": "treatment signal (advanced disease)"},
                {"name": "biliary_stent",       "label": "Biliary stent placement",     "relevance": "supporting (obstruction management)"},
                {"name": "pain_management_opioids","label": "Opioid pain management",   "relevance": "supporting (cancer pain)"},
            ],
            "temporal_pattern": {
                "description": "Progressive malignant disease. Often presents at advanced stage due to late symptom onset. Rapid clinical deterioration is common after diagnosis.",
                "typical_duration": "progressive, months",
                "chronicity": "aggressive malignant disease with poor prognosis",
            },
        },
        "script_match_score_guidance": {
            "high": "Pancreatic mass on imaging + biopsy proven OR explicit pancreatic cancer diagnosis + cancer-directed treatment (Whipple, chemotherapy)",
            "moderate": "Suggestive symptoms + elevated CA19-9 or obstructive labs, but no mass on available imaging or no biopsy confirmation in data",
            "low_to_moderate": "Risk factors (age, smoking) + nonspecific symptoms (weight loss, abdominal pain) without pancreatic-specific workup",
            "low": "No risk factors, no pancreatic symptoms, no pancreatic labs/imaging, no cancer diagnosis",
        },
        "key_pitfalls": [
            "Pancreatitis (acute or chronic) is NOT pancreatic cancer — though it is a risk factor",
            "Biliary obstruction can be caused by gallstones, not just pancreatic mass",
            "CA19-9 can be elevated in benign pancreaticobiliary disease — not specific to cancer",
            "Weight loss + abdominal pain has many non-malignant causes",
        ],
    },
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def get_disease_template(disease_key: str) -> Dict[str, Any]:
    """Return the illness script template for a given disease key.

    Args:
        disease_key: One of: acute_mi, celiac, hyperlipidemia, hypertension,
                     lupus, pancreatic_cancer.

    Returns:
        Dict with disease_name, disease_description, script_slots,
        script_match_score_guidance, and key_pitfalls.

    Raises:
        KeyError: if disease_key is not recognized.
    """
    if disease_key not in DISEASE_SCRIPT_TEMPLATES:
        raise KeyError(
            f"Unknown disease key: {disease_key}. "
            f"Available: {list(DISEASE_SCRIPT_TEMPLATES.keys())}"
        )
    return DISEASE_SCRIPT_TEMPLATES[disease_key]


def get_template_for_prompt(disease_key: str) -> str:
    """Return the illness script template as a formatted JSON string for use in prompts.

    Includes the script_slots (without guidance/pitfalls to save tokens).
    """
    tmpl = get_disease_template(disease_key)
    prompt_data = {
        "disease_name": tmpl["disease_name"],
        "disease_description": tmpl["disease_description"],
        "script_slots": tmpl["script_slots"],
        "script_match_score_guidance": tmpl["script_match_score_guidance"],
    }
    return json.dumps(prompt_data, indent=2, ensure_ascii=False)


def get_pitfalls_for_prompt(disease_key: str) -> str:
    """Return the key pitfalls as a formatted string for the Verifier prompt."""
    tmpl = get_disease_template(disease_key)
    return "\n".join(f"- {p}" for p in tmpl.get("key_pitfalls", []))


def list_disease_keys() -> list:
    """Return list of all available disease keys."""
    return sorted(DISEASE_SCRIPT_TEMPLATES.keys())
